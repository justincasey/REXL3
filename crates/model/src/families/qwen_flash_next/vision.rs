//! The vision tower of a Flash-Next pack (`model.visual.*`), the image side of `families::qwen_flash_next`: the Qwen3.8 tower's
//! architecture (the same kernels, `crate::vision`'s math) over the storage these packs carry.
//!
//! **What is different from `crate::vision`.** A Flash-Next pack stores the tower dense: plain bf16 tensors, the attention projection
//! fused (`attn.qkv.weight` `[3h, h]`), a bias on every linear, and the MLP at the config's own `intermediate_size` (4,304 at hidden
//! 1,152; the EXL3 tower's pack pads it to 4,352). So the weights are narrowed to fp16 at load (bf16 -> fp16 is exact for every value
//! an fp16 GEMM can hold: bf16's 8-bit significand fits fp16's 11) and run by the dense cuBLAS GEMM with the bias added after it, as
//! the GLM tower's bf16 storage is. The residual stream stays fp32, the activations fp16, the merger's output rounded once to bf16:
//! the arithmetic the EXL3 tower documents in `docs/VISION.md`, with the fused qkv's three row ranges read as q, k and v.
//!
//! **What comes out** ([`FlashNextFeatures`]): bf16 `[tokens, hidden_size]` rows on the device, one per merged 2x2 block of patches,
//! in the preprocessor's block-major order -- the rows that replace an image's `<|image_pad|>` tokens in the prompt.

use super::config::FlashNextVision;
use crate::error::ModelError;
use crate::loadctx::LoadCtx;
use crate::pack::Pack;
use crate::serve::{EncodedImage, FeatureBudget, ImageEncoder, LeasedFeatures};
use gb_cuda::glm_vision as gv;
use gb_cuda::{vision as vis, DevBuf, Stream};
use gb_vision::{tables, Preprocessed};
use std::sync::Arc;

pub use crate::vision::{HEAD_DIM, HEADS, HIDDEN, LN_EPS, POS_TABLE, ROPE_THETA};

/// The attention projection is stored fused: q, k and v back to back, each `hidden x hidden`.
const QKV: usize = 3;

/// cuBLAS workspace the tower hands the library (its own, so its bytes are counted in the scratch).
pub const GEMM_WORKSPACE: usize = 32 << 20;

/// The tower's geometry, every width taken from the pack's `vision_config` (never a module constant).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TowerGeom {
    pub depth: usize,
    pub hidden: usize,
    pub heads: usize,
    /// MLP width as the pack stores it.
    pub mlp: usize,
    /// The merger's output width: the trunk's hidden size.
    pub out_hidden: usize,
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    /// `3 * temporal * patch * patch`: one patch's values, the patch embedding's inner width.
    pub patch_in: usize,
    /// `hidden * merge * merge`: one merged token's values, the merger's first inner width.
    pub merge_in: usize,
}

impl TowerGeom {
    pub fn of(v: &FlashNextVision) -> Self {
        Self {
            depth: v.depth,
            hidden: v.hidden,
            heads: v.heads,
            mlp: v.intermediate,
            out_hidden: v.out_hidden,
            patch_size: v.patch_size,
            temporal_patch_size: v.temporal_patch_size,
            patch_in: 3 * v.temporal_patch_size * v.patch_size * v.patch_size,
            merge_in: v.hidden * v.merge_size * v.merge_size,
        }
    }

    /// Patches per merged token (4 for a 2x2 merge).
    pub fn patches_per_token(&self) -> usize {
        self.merge_in / self.hidden
    }

    /// Device bytes of one image's embeddings (`tokens` merged rows).
    pub fn feature_bytes(&self, tokens: usize) -> usize {
        tokens * self.out_hidden * 2
    }
}

/// One image's encoder output on the device: bf16 `[tokens, out_hidden]` and the merged patch grid the rows lay out on. Written once
/// by the encoder and only read afterwards (by the engine thread's prefill), so sharing it is sound.
pub struct FlashNextFeatures {
    pub buf: DevBuf,
    pub tokens: usize,
    /// The merged patch grid `(rows, columns)`; `tokens == rows * columns`.
    pub merged: (usize, usize),
}

// SAFETY: the buffer is immutable after encoding and device memory is not tied to a host thread.
unsafe impl Send for FlashNextFeatures {}
unsafe impl Sync for FlashNextFeatures {}

/// A linear of the tower on the device: the pack's `[n, k]` weight narrowed to fp16 and its `[n]` bias.
struct Lin {
    w: DevBuf,
    b: DevBuf,
}

impl Lin {
    fn bytes(&self) -> usize {
        self.w.bytes() + self.b.bytes()
    }
}

struct Block {
    norm1_w: DevBuf,
    norm1_b: DevBuf,
    /// Fused `[3h, h]` (q, k, v back to back) and `[3h]`.
    qkv: Lin,
    proj: Lin,
    norm2_w: DevBuf,
    norm2_b: DevBuf,
    fc1: Lin,
    fc2: Lin,
}

pub struct VisionTower {
    pub geom: TowerGeom,
    patch_w: DevBuf,
    patch_b: DevBuf,
    pos_table: DevBuf,
    blocks: Vec<Block>,
    merger_norm_w: DevBuf,
    merger_norm_b: DevBuf,
    merger_fc1: Lin,
    merger_fc2: Lin,
    /// Most patches one image may have (the scratch is sized for it).
    pub max_patches: usize,
    // scratch
    xin: DevBuf,
    x: DevBuf,
    h: DevBuf,
    q: DevBuf,
    k: DevBuf,
    v: DevBuf,
    att: DevBuf,
    tmp: DevBuf,
    mlp: DevBuf,
    mout: DevBuf,
    idx: DevBuf,
    wpos: DevBuf,
    cs: DevBuf,
    /// cuBLAS's workspace (the dense GEMMs').
    ws: DevBuf,
    /// Weight bytes on the device.
    pub weight_bytes: usize,
}

fn f16<'p>(ctx: &mut LoadCtx<'p>, pack: &'p Pack, name: &str, shape: &[usize], bytes: &mut usize) -> Result<DevBuf, ModelError> {
    let b = ctx.f16_from_bf16(pack, name, shape)?;
    *bytes += b.bytes();
    Ok(b)
}

/// A dense linear's `[n, k]` weight and its `[n]` bias, both narrowed to fp16.
fn dense<'p>(
    ctx: &mut LoadCtx<'p>,
    pack: &'p Pack,
    prefix: &str,
    n: usize,
    k: usize,
    bytes: &mut usize,
) -> Result<Lin, ModelError> {
    Ok(Lin {
        w: f16(ctx, pack, &format!("{prefix}.weight"), &[n, k], bytes)?,
        b: f16(ctx, pack, &format!("{prefix}.bias"), &[n], bytes)?,
    })
}

impl VisionTower {
    /// Declare the tower's weights against `ctx` and allocate its scratch. The weight buffers hold nothing until `ctx.finish()` has
    /// run.
    pub fn declare<'p>(
        ctx: &mut LoadCtx<'p>,
        pack: &'p Pack,
        v: &FlashNextVision,
        max_patches: usize,
    ) -> Result<Self, ModelError> {
        let geom = TowerGeom::of(v);
        if max_patches == 0 || max_patches % geom.patches_per_token() != 0 {
            return Err(ModelError::Config(format!(
                "max_patches must be a positive multiple of {} (one merged token)",
                geom.patches_per_token()
            )));
        }
        let (h, mlp, out) = (geom.hidden, geom.mlp, geom.out_hidden);
        let mut bytes = 0usize;
        // the pack's patch embedding is [h, 3, temporal, patch, patch]: flattened, one patch's values per column
        let patch_shape = [h, 3, geom.temporal_patch_size, geom.patch_size, geom.patch_size];
        let patch_w = f16(ctx, pack, "model.visual.patch_embed.proj.weight", &patch_shape, &mut bytes)?;
        let patch_b = f16(ctx, pack, "model.visual.patch_embed.proj.bias", &[h], &mut bytes)?;
        let pos_table = ctx.f32_from_bf16(pack, "model.visual.pos_embed.weight", &[POS_TABLE, h], false)?;
        bytes += pos_table.bytes();
        let mut blocks = Vec::with_capacity(geom.depth);
        for i in 0..geom.depth {
            let p = format!("model.visual.blocks.{i}.");
            blocks.push(Block {
                norm1_w: f16(ctx, pack, &format!("{p}norm1.weight"), &[h], &mut bytes)?,
                norm1_b: f16(ctx, pack, &format!("{p}norm1.bias"), &[h], &mut bytes)?,
                qkv: dense(ctx, pack, &format!("{p}attn.qkv"), QKV * h, h, &mut bytes)?,
                proj: dense(ctx, pack, &format!("{p}attn.proj"), h, h, &mut bytes)?,
                norm2_w: f16(ctx, pack, &format!("{p}norm2.weight"), &[h], &mut bytes)?,
                norm2_b: f16(ctx, pack, &format!("{p}norm2.bias"), &[h], &mut bytes)?,
                fc1: dense(ctx, pack, &format!("{p}mlp.linear_fc1"), mlp, h, &mut bytes)?,
                fc2: dense(ctx, pack, &format!("{p}mlp.linear_fc2"), h, mlp, &mut bytes)?,
            });
        }
        let merger_norm_w = f16(ctx, pack, "model.visual.merger.norm.weight", &[h], &mut bytes)?;
        let merger_norm_b = f16(ctx, pack, "model.visual.merger.norm.bias", &[h], &mut bytes)?;
        let merger_fc1 = dense(ctx, pack, "model.visual.merger.linear_fc1", geom.merge_in, geom.merge_in, &mut bytes)?;
        let merger_fc2 = dense(ctx, pack, "model.visual.merger.linear_fc2", out, geom.merge_in, &mut bytes)?;

        let p = max_patches;
        let z = DevBuf::zeroed;
        Ok(Self {
            geom,
            patch_w,
            patch_b,
            pos_table,
            blocks,
            merger_norm_w,
            merger_norm_b,
            merger_fc1,
            merger_fc2,
            max_patches,
            xin: z(p * geom.patch_in * 2)?,
            x: z(p * h * 4)?,
            h: z(p * h * 2)?,
            q: z(p * h * 2)?,
            k: z(p * h * 2)?,
            v: z(p * h * 2)?,
            att: z(p * h * 2)?,
            tmp: z(p * h * 2)?,
            mlp: z(p * mlp * 2)?,
            mout: z(p / geom.patches_per_token() * out * 4)?,
            idx: z(p * 16)?,
            wpos: z(p * 16)?,
            cs: z(p * HEAD_DIM * 4)?,
            ws: z(GEMM_WORKSPACE)?,
            weight_bytes: bytes,
        })
    }

    /// Load the tower from `pack` on a pipeline of its own.
    pub fn load(pack: &Pack, v: &FlashNextVision, max_patches: usize) -> Result<Self, ModelError> {
        let mut ctx = LoadCtx::from_env();
        let t = Self::declare(&mut ctx, pack, v, max_patches)?;
        ctx.finish()?;
        Ok(t)
    }

    /// Every weight buffer, named, in a fixed order (what two loads of one pack are compared by).
    pub fn weight_buffers(&self) -> Vec<(String, &DevBuf)> {
        let mut v: Vec<(String, &DevBuf)> =
            vec![("patch_w".into(), &self.patch_w), ("patch_b".into(), &self.patch_b), ("pos_table".into(), &self.pos_table)];
        for (i, b) in self.blocks.iter().enumerate() {
            let p = format!("blocks.{i}");
            v.extend([
                (format!("{p}.norm1_w"), &b.norm1_w),
                (format!("{p}.norm1_b"), &b.norm1_b),
                (format!("{p}.qkv_w"), &b.qkv.w),
                (format!("{p}.qkv_b"), &b.qkv.b),
                (format!("{p}.proj_w"), &b.proj.w),
                (format!("{p}.proj_b"), &b.proj.b),
                (format!("{p}.norm2_w"), &b.norm2_w),
                (format!("{p}.norm2_b"), &b.norm2_b),
                (format!("{p}.fc1_w"), &b.fc1.w),
                (format!("{p}.fc1_b"), &b.fc1.b),
                (format!("{p}.fc2_w"), &b.fc2.w),
                (format!("{p}.fc2_b"), &b.fc2.b),
            ]);
        }
        v.extend([
            ("merger_norm_w".into(), &self.merger_norm_w),
            ("merger_norm_b".into(), &self.merger_norm_b),
            ("merger_fc1_w".into(), &self.merger_fc1.w),
            ("merger_fc1_b".into(), &self.merger_fc1.b),
            ("merger_fc2_w".into(), &self.merger_fc2.w),
            ("merger_fc2_b".into(), &self.merger_fc2.b),
        ]);
        v
    }

    /// Device bytes of scratch beyond the weights (what admission must reserve while an image is encoded).
    pub fn scratch_bytes(&self) -> usize {
        [
            &self.xin, &self.x, &self.h, &self.q, &self.k, &self.v, &self.att, &self.tmp, &self.mlp, &self.mout,
            &self.idx, &self.wpos, &self.cs, &self.ws,
        ]
        .iter()
        .map(|b| b.bytes())
        .sum()
    }

    /// The weight and scratch bytes together (what the memory plan prices).
    pub fn bytes(&self) -> (u64, u64) {
        (self.weight_bytes as u64, self.scratch_bytes() as u64)
    }

    /// Encode one image into `out`: bf16 `[n_tokens, out_hidden]`, one row per merged 2x2 block of patches. Runs on `st` without
    /// synchronising.
    pub fn encode(&mut self, pre: &Preprocessed, out: &mut DevBuf, st: &Stream) -> Result<(), ModelError> {
        let g = self.geom;
        let p = pre.n_patches();
        let per = g.patches_per_token();
        let (gh, gw) = (pre.grid.1, pre.grid.2);
        if pre.grid.0 != 1 {
            return Err(ModelError::Request(format!("an image is one frame; got a grid of {} frames", pre.grid.0)));
        }
        if p == 0 || p > self.max_patches || gh % 2 != 0 || gw % 2 != 0 || pre.patch_dim != g.patch_in {
            return Err(ModelError::Request(format!(
                "image of {p} patches of {} values ({gh}x{gw}); the encoder takes up to {} patches of {} values",
                pre.patch_dim, self.max_patches, g.patch_in
            )));
        }
        let tokens = p / per;
        if out.bytes() < g.feature_bytes(tokens) {
            return Err(ModelError::Request("output buffer too small for the image's embeddings".into()));
        }
        let (idx, wpos) = tables::pos_embed_plan(gh, gw);
        self.idx.upload(&idx)?;
        self.wpos.upload(&wpos)?;
        self.cs.upload(&tables::rope_cos_sin(gh, gw, ROPE_THETA))?;
        self.xin.upload(&pre.patches)?;

        let Self {
            patch_w,
            patch_b,
            pos_table,
            blocks,
            merger_norm_w,
            merger_norm_b,
            merger_fc1,
            merger_fc2,
            xin,
            x,
            h,
            q,
            k,
            v,
            att,
            tmp,
            mlp,
            mout,
            idx,
            wpos,
            cs,
            ws,
            ..
        } = self;
        let (hh, mlp_w, out_w) = (g.hidden, g.mlp, g.out_hidden);
        // patch embedding (`x` fp32: the residual stream) and the bilinear position embedding
        gv::gemm(xin, g.patch_in, patch_w, x, hh, p, g.patch_in, hh, true, ws, st)?;
        gv::bias_add_f32(x, patch_b, hh, p, st)?;
        vis::pos_add(x, None, pos_table, idx, wpos, p, hh, st)?;
        // a fused [3h, h] weight read as q, k and v: one row range each, with its slice of the [3h] bias
        let part = |l: &Lin, i: usize| {
            let (off_w, n_w) = (i * hh * hh * 2, hh * hh * 2);
            (l.w.subview(off_w, n_w), l.b.subview(i * hh * 2, hh * 2))
        };
        for b in blocks.iter() {
            vis::layernorm(x, true, &b.norm1_w, &b.norm1_b, h, p, hh, LN_EPS, st)?;
            for (i, dst) in [&mut *q, &mut *k, &mut *v].into_iter().enumerate() {
                let (wt, bs) = part(&b.qkv, i);
                gv::gemm(h, hh, &wt, dst, hh, p, hh, hh, false, ws, st)?;
                gv::bias_add_f16(dst, &bs, hh, p, st)?;
            }
            vis::rope2d(q, k, cs, p, g.heads, st)?;
            vis::attention(q, k, v, att, p, g.heads, st)?;
            gv::gemm(att, hh, &b.proj.w, tmp, hh, p, hh, hh, false, ws, st)?;
            gv::bias_add_f16(tmp, &b.proj.b, hh, p, st)?;
            vis::add_f16(x, tmp, p * hh, st)?;
            vis::layernorm(x, true, &b.norm2_w, &b.norm2_b, h, p, hh, LN_EPS, st)?;
            gv::gemm(h, hh, &b.fc1.w, mlp, mlp_w, p, hh, mlp_w, false, ws, st)?;
            gv::bias_add_f16(mlp, &b.fc1.b, mlp_w, p, st)?;
            vis::gelu_tanh(mlp, p * mlp_w, st)?;
            gv::gemm(mlp, mlp_w, &b.fc2.w, tmp, hh, p, mlp_w, hh, false, ws, st)?;
            gv::bias_add_f16(tmp, &b.fc2.b, hh, p, st)?;
            vis::add_f16(x, tmp, p * hh, st)?;
        }
        // merger: LayerNorm per patch, then 4 consecutive patches (one 2x2 block) are one merge_in-wide row
        vis::layernorm(x, true, merger_norm_w, merger_norm_b, h, p, hh, LN_EPS, st)?;
        gv::gemm(h, g.merge_in, &merger_fc1.w, mlp, g.merge_in, tokens, g.merge_in, g.merge_in, false, ws, st)?;
        gv::bias_add_f16(mlp, &merger_fc1.b, g.merge_in, tokens, st)?;
        vis::gelu_tanh(mlp, tokens * g.merge_in, st)?;
        gv::gemm(mlp, g.merge_in, &merger_fc2.w, mout, out_w, tokens, g.merge_in, out_w, true, ws, st)?;
        gv::bias_add_f32(mout, &merger_fc2.b, out_w, tokens, st)?;
        vis::f32_to_bf16(mout, out, tokens * out_w, st)?;
        Ok(())
    }
}

/// The tower as the server's [`ImageEncoder`]: one image at a time, on a stream of its own, under the plan's feature budget.
pub struct TowerEncoder {
    tower: VisionTower,
    st: Stream,
    budget: Arc<FeatureBudget>,
}

impl TowerEncoder {
    pub fn new(tower: VisionTower, budget: Arc<FeatureBudget>) -> Result<Self, ModelError> {
        Ok(Self { tower, st: Stream::new()?, budget })
    }

    pub fn tower(&self) -> &VisionTower {
        &self.tower
    }
}

impl ImageEncoder for TowerEncoder {
    fn encode(&mut self, pre: &Preprocessed) -> Result<EncodedImage, ModelError> {
        let g = self.tower.geom;
        let tokens = pre.n_patches() / g.patches_per_token();
        let merged = (pre.grid.1 / 2, pre.grid.2 / 2);
        let bytes = g.feature_bytes(tokens);
        let permit = self.budget.acquire(bytes as u64).ok_or_else(|| ModelError::Busy("image feature budget is exhausted".into()))?;
        let mut out = DevBuf::zeroed(bytes)?;
        self.tower.encode(pre, &mut out, &self.st)?;
        self.st.sync()?;
        Ok(EncodedImage {
            tokens,
            merged,
            features: Arc::new(LeasedFeatures::new(FlashNextFeatures { buf: out, tokens, merged }, permit)),
        })
    }
}

/// The tower's weight bytes from the pack's numbers alone (what the memory plan prices): every dense linear at fp16 with its bias, the
/// bf16 position table widened to fp32, and the merger's two linears. The load refuses a pack whose real weights differ.
pub fn weight_bytes(v: &FlashNextVision) -> u64 {
    let g = TowerGeom::of(v);
    let (h, mlp, out, merge) = (g.hidden as u64, g.mlp as u64, g.out_hidden as u64, g.merge_in as u64);
    let patch = (h * g.patch_in as u64 + h) * 2;
    let pos = POS_TABLE as u64 * h * 4;
    let block = 4 * h * 2 // two LayerNorms with their biases
        + (3 * h * h + 3 * h) * 2 // the fused qkv projection and its bias
        + (h * h + h) * 2 // the output projection
        + (mlp * h + mlp) * 2 // the MLP's first projection and its bias
        + (h * mlp + h) * 2; // the MLP's second projection and its bias
    let merger = 2 * h * 2 + (merge * merge + merge) * 2 + (out * merge + out) * 2;
    patch + pos + v.depth as u64 * block + merger
}

/// One encode's working set at `max_patches` (the fp32 residual, the fp16 activations, the position and rope tables, the workspace).
pub fn scratch_bytes(v: &FlashNextVision, max_patches: usize) -> u64 {
    let g = TowerGeom::of(v);
    let p = max_patches as u64;
    let (h, mlp, out) = (g.hidden as u64, g.mlp as u64, g.out_hidden as u64);
    p * g.patch_in as u64 * 2 // the preprocessed patches
        + p * h * 4 // the fp32 residual
        + p * h * 2 // the normed rows
        + 4 * p * h * 2 // q, k, v and the attention output
        + p * h * 2 // the projection's output
        + p * mlp * 2 // the MLP's activations
        + p / g.patches_per_token() as u64 * out * 4 // the merger's fp32 rows
        + p * 16 + p * 16 // the position indices and bilinear weights
        + p * HEAD_DIM as u64 * 4 // the axial rope table
        + GEMM_WORKSPACE as u64
}

/// One image's embeddings at `tokens` merged rows (bf16).
pub fn feature_bytes(v: &FlashNextVision, tokens: usize) -> u64 {
    tokens as u64 * v.out_hidden as u64 * 2
}

/// The patches the tower's workspace is sized for: the image token cap times four.
pub fn max_patches_for(max_image_tokens: usize) -> usize {
    max_image_tokens * 4
}

/// A pack-backed tower's directory (a test helper like `crate::vision`'s): `REXL3_CYBERFROST_DIR`.
pub fn pack_dir() -> Option<std::path::PathBuf> {
    std::env::var_os("REXL3_CYBERFROST_DIR").map(std::path::PathBuf::from).filter(|p| p.join("config.json").exists())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::families::qwen_flash_next::config::FlashNextConfig;
    use gb_exl3::checkpoint::{Checkpoint, Group};

    /// The geometry is the pack's, not a module constant: the qwen4_moe tower at hidden 2,048 and the qwen4_exp one at 2,560 merge
    /// into their trunk's hidden size, and a token is four patches.
    #[test]
    fn the_geometry_is_the_packs_vision_config() {
        for (hidden, out) in [(2048usize, 2048usize), (2560, 2560)] {
            let v = FlashNextVision {
                depth: 27,
                hidden: 1152,
                heads: 16,
                intermediate: 4304,
                pos_embeddings: 2304,
                out_hidden: out,
                patch_size: 16,
                temporal_patch_size: 2,
                merge_size: 2,
                deepstack: vec![],
                image_token_id: 248_056,
                video_token_id: 248_057,
                vision_start_token_id: 248_053,
                vision_end_token_id: 248_054,
            };
            let g = TowerGeom::of(&v);
            assert_eq!((g.patch_in, g.merge_in, g.patches_per_token()), (1536, 4608, 4));
            assert_eq!((g.patch_size, g.temporal_patch_size), (16, 2));
            assert_eq!(g.feature_bytes(4096), 4096 * hidden * 2);
            assert_eq!(g.out_hidden, hidden);
        }
    }

    /// The pack's tower is dense bf16 with a fused qkv and biases: the EXL3 tower's loader (which wants `attn.q_proj` groups) is the
    /// wrong shape for it, and this one declares the tensors the pack has.
    #[test]
    fn the_tower_declares_the_fused_dense_tensors_the_pack_holds() {
        let name = "model.visual.blocks.0.attn.q_proj";
        let mut ck = Checkpoint::default();
        ck.groups.insert(
            name.into(),
            Group {
                prefix: name.into(),
                bits: gb_exl3::Bits::from_twice(5).unwrap(),
                codebook: gb_exl3::Codebook::Mul1,
                k: 1152,
                n: 1152,
                in_scales: "suh",
                out_scales: "svh",
                bias: false,
                files: vec!["model.safetensors".into()],
                bytes: 0,
            },
        );
        // the dense declaration asks for the pack's own names: a pack holding only the split quantized projection is refused by name
        let pack = Pack { ck };
        let mut ctx = LoadCtx::new(crate::loadctx::LoadMode::Serial);
        let v = FlashNextVision {
            depth: 27,
            hidden: 1152,
            heads: 16,
            intermediate: 4304,
            pos_embeddings: 2304,
            out_hidden: 2048,
            patch_size: 16,
            temporal_patch_size: 2,
            merge_size: 2,
            deepstack: vec![],
            image_token_id: 248_056,
            video_token_id: 248_057,
            vision_start_token_id: 248_053,
            vision_end_token_id: 248_054,
        };
        let e = VisionTower::declare(&mut ctx, &pack, &v, 16).err().expect("a split-quantized tower is not this loader's").to_string();
        assert!(e.contains("model.visual.patch_embed.proj.weight"), "{e}");
    }
}
