//! `vision_inkling2` (`csrc/inkling2_vision.cu` + the bf16 linears of [`super::linear`]): Inkling 2's PE-style vision tower and its 2x2
//! merge projector (the port spec §5), on one device, for one or more images at once.
//!
//! An image of `rows x cols` language-model tokens (40-pixel cells, `gb_vision::inkling2`) is `2 rows x 2 cols` native 20-pixel patches.
//! Its token rows in the tower are a CLS row, then its native patches in **merge order**: LM token `t` (raster over the cells), then the
//! cell's patches `(my, mx)` in raster order — the order the preprocessor writes them and HF transformers' `Inkling2VisionEmbeddings`
//! reads `pixel_values` in, so the merge is a reshape (four consecutive rows are one token's 4,096-wide projector input) and no gather.
//! Attention is non-causal within an image, so the row order changes nothing but the summation order.
//!
//! Numerics (vLLM PR #67325 `ops/vision.py` rounding points, our own fixed orders):
//!
//! * every projection is [`super::linear::linear`] (bf16 x bf16, fp32 accumulate in the K order fixed by `k`, row-invariant); a bias is
//!   added to the fp32 sum before the one rounding to bf16 (`nn.Linear`); the patch embedding's K = 1,200 is zero-padded to 1,216 (exact);
//! * position embedding: the 32 x 32 grid bilinearly resized (align_corners=False, clamped, V's `_lerp` FMA order) to the native grid;
//!   `hidden = bf16(patch + bf16(lerp))`, CLS `bf16(class + cls_position)`, then `ln_pre` (the residual, bf16);
//! * LayerNorm eps 1e-5 with bias, fp32 statistics, `fma(w, (x - mean) * rstd, b)`, bf16 out;
//! * 2D axial interleaved RoPE on q and k: pair `p < 16` of a head turns by `(x + 1) * inv_freq[p]`, pair `p >= 16` by
//!   `(y + 1) * inv_freq[p - 16]`, `inv_freq[i] = f32(10000^(-4i/64))` from f64, CLS by 0; `(e, o) -> (fma(e, c, -o s), fma(o, c, e s))`;
//! * attention scale 1/8, fp32 online softmax over the image's rows in row order, bf16 out;
//! * residual `h = bf16(h + bf16(u * gamma))` with `u` the bf16 projection; MLP `c_proj(bf16(gelu_erf(c_fc)))`;
//! * projector `proj_out(bf16(gelu_erf(proj_in(four rows))))`, no bias, bf16 `[tokens, 4608]` out.
//!
//! A row's bits are a function of its image alone: an image encodes to the same bits alone or in any batch (tested).
#![allow(clippy::too_many_arguments)]

use super::check;
use super::linear::{linear, LinOut};
use crate::rt::{CudaError, DevBuf, Stream};

mod ffi {
    use core::ffi::c_void;
    crate::launchers! {
        pub fn gb_inkling2_vis_embed(
            pe: *const c_void,
            meta: *const c_void,
            prow: *const c_void,
            grid: *const c_void,
            cls: *const c_void,
            cls_pos: *const c_void,
            pre_w: *const c_void,
            pre_b: *const c_void,
            ln_w: *const c_void,
            ln_b: *const c_void,
            hidden: *mut c_void,
            normed: *mut c_void,
            rows: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_inkling2_vis_qkv_post(
            acc: *const c_void,
            bias: *const c_void,
            meta: *const c_void,
            inv_freq: *const c_void,
            qkv: *mut c_void,
            row0: i32,
            rows: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_inkling2_vis_attention(
            qkv: *const c_void,
            cu: *const c_void,
            out: *mut c_void,
            images: i32,
            max_len: i32,
            scale: f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_inkling2_vis_resid(
            acc: *const c_void,
            bias: *const c_void,
            gamma: *const c_void,
            hidden: *mut c_void,
            ln_w: *const c_void,
            ln_b: *const c_void,
            normed: *mut c_void,
            row0: i32,
            rows: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_inkling2_vis_bias_gelu(acc: *const c_void, bias: *const c_void, out: *mut c_void, rows: i32, n: i32, stream: *mut c_void) -> i32;
    }
}

/// Tower width.
pub const WIDTH: usize = 1024;
pub const HEADS: usize = 16;
pub const HEAD_DIM: usize = 64;
/// MLP width (`mlp_ratio` 4).
pub const MLP: usize = 4096;
/// Encoder layers of the pack.
pub const LAYERS: usize = 23;
/// Native patch side in pixels, and native patches per side of one LM token.
pub const PATCH: usize = 20;
pub const MERGE: usize = 2;
/// A native patch's features `(py, px, c)`, and the same zero-padded to the linear's 32-multiple.
pub const PATCH_K: usize = 3 * PATCH * PATCH;
pub const PATCH_K_PAD: usize = 1216;
/// The projector's input (four native rows) and hidden width.
pub const MERGED: usize = MERGE * MERGE * WIDTH;
pub const PROJ_HIDDEN: usize = 4096;
/// The language model's width: one feature row per image token.
pub const OUT_HIDDEN: usize = 4608;
/// Side of the learned position grid.
pub const POS_GRID: usize = 32;
pub const LN_EPS: f32 = 1e-5;
pub const ROPE_THETA: f64 = 10_000.0;
/// Checkpoint prefix of every tower tensor.
pub const PREFIX: &str = "model.visual.";

/// `inv_freq[i] = 10000^(-4i / 64)` for `i < 16`, computed in f64 and rounded to f32 (V's `_rope_inv_freq`).
pub fn inv_freq() -> [f32; HEAD_DIM / 4] {
    std::array::from_fn(|i| ROPE_THETA.powf(-((4 * i) as f64) / HEAD_DIM as f64) as f32)
}

/// One image to encode: its native patches (bf16 bits `[4 * rows * cols, PATCH_K]`, merge order) and its LM grid.
#[derive(Clone, Copy, Debug)]
pub struct TowerImage<'a> {
    pub patches: &'a [u16],
    pub rows: usize,
    pub cols: usize,
}

impl TowerImage<'_> {
    pub fn tokens(&self) -> usize {
        self.rows * self.cols
    }
    /// Tower rows: the CLS row and the native patches.
    pub fn tower_rows(&self) -> usize {
        MERGE * MERGE * self.tokens() + 1
    }
}

/// The per-row tables of a batch: `meta` (native y, x, grid h, grid w; CLS y = x = -1), the patch row of every tower row, and the
/// image row offsets.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BatchPlan {
    pub meta: Vec<[i32; 4]>,
    pub prow: Vec<i32>,
    pub cu: Vec<i32>,
    pub max_len: usize,
}

impl BatchPlan {
    pub fn new(grids: &[(usize, usize)]) -> Self {
        let (mut meta, mut prow, mut cu) = (Vec::new(), Vec::new(), vec![0i32]);
        let (mut patch0, mut max_len) = (0usize, 0usize);
        for &(rows, cols) in grids {
            let (h, w) = ((MERGE * rows) as i32, (MERGE * cols) as i32);
            meta.push([-1, -1, h, w]);
            prow.push(0);
            for t in 0..rows * cols {
                let (ty, tx) = (t / cols, t % cols);
                for s in 0..MERGE * MERGE {
                    let (y, x) = (ty * MERGE + s / MERGE, tx * MERGE + s % MERGE);
                    meta.push([y as i32, x as i32, h, w]);
                    prow.push((patch0 + t * MERGE * MERGE + s) as i32);
                }
            }
            patch0 += MERGE * MERGE * rows * cols;
            max_len = max_len.max(MERGE * MERGE * rows * cols + 1);
            cu.push(meta.len() as i32);
        }
        Self { meta, prow, cu, max_len }
    }
}

struct Layer {
    ln1: (DevBuf, DevBuf),
    ln2: (DevBuf, DevBuf),
    wqkv: DevBuf,
    bqkv: DevBuf,
    wo: DevBuf,
    bo: DevBuf,
    ls1: DevBuf,
    ls2: DevBuf,
    wfc: DevBuf,
    bfc: DevBuf,
    wproj: DevBuf,
    bproj: DevBuf,
}

/// The tower's weights on the device and the scratch of its largest batch.
pub struct Inkling2VisionTower {
    patch_w: DevBuf,
    pos_grid: DevBuf,
    cls: DevBuf,
    cls_pos: DevBuf,
    ln_pre: (DevBuf, DevBuf),
    layers: Vec<Layer>,
    proj_in: DevBuf,
    proj_out: DevBuf,
    inv_freq: DevBuf,
    /// Tower rows the scratch holds (CLS rows included).
    max_rows: usize,
    s: Scratch,
}

struct Scratch {
    patches: DevBuf,
    meta: DevBuf,
    prow: DevBuf,
    cu: DevBuf,
    hidden: DevBuf,
    normed: DevBuf,
    qkv: DevBuf,
    attn: DevBuf,
    mlp: DevBuf,
    acc: DevBuf,
    feats: DevBuf,
}

/// A weight reader: the checkpoint tensor `name` of `shape` as bf16 bits (`Pack::bf16`, or a test's synthetic table).
pub type Load<'a> = dyn FnMut(&str, &[usize]) -> Result<Vec<u16>, String> + 'a;

fn up(v: &[u16]) -> Result<DevBuf, String> {
    DevBuf::from_slice(v).map_err(|e| format!("vision weight upload: {e:?}"))
}

fn view(bytes: usize) -> Result<DevBuf, String> {
    DevBuf::zeroed_view(bytes.max(16)).map_err(|e| format!("vision scratch of {bytes} B: {e:?}"))
}

impl Inkling2VisionTower {
    /// Tower rows a batch of `tokens` LM tokens over `images` images takes.
    pub fn rows_for(tokens: usize, images: usize) -> usize {
        MERGE * MERGE * tokens + images
    }

    /// Scratch bytes for `max_rows` tower rows: patches (padded), the residual, the norm, q/k/v, attention, the MLP, one fp32 projection
    /// chunk of `max_rows x 1024` and the feature rows.
    pub fn scratch_bytes(max_rows: usize) -> usize {
        let tokens = max_rows / (MERGE * MERGE);
        max_rows * (PATCH_K_PAD * 2 + 16 + 4 + 4 + (WIDTH * 3 + 3 * WIDTH + MLP) * 2 + WIDTH * 4) + 4 + tokens * OUT_HIDDEN * 2
    }

    /// Load the tower's `layers` layers through `load` (checkpoint names under [`PREFIX`]) and allocate the scratch of a batch of up to
    /// `max_rows` tower rows ([`Self::rows_for`]).
    pub fn load(load: &mut Load<'_>, layers: usize, max_rows: usize) -> Result<Self, String> {
        let p = format!("{PREFIX}backbone.");
        let w = WIDTH;
        let mut get = |name: &str, shape: &[usize]| -> Result<Vec<u16>, String> {
            let v = load(name, shape)?;
            let n: usize = shape.iter().product();
            if v.len() != n {
                return Err(format!("`{name}`: {} values for shape {shape:?}", v.len()));
            }
            Ok(v)
        };
        // the patch embedding [1024, 1200], each row zero-padded to 1216 columns
        let pw = get(&format!("{p}embeddings.patch_embedding.weight"), &[w, PATCH_K])?;
        let mut padded = vec![0u16; w * PATCH_K_PAD];
        for (dst, src) in padded.chunks_exact_mut(PATCH_K_PAD).zip(pw.chunks_exact(PATCH_K)) {
            dst[..PATCH_K].copy_from_slice(src);
        }
        let patch_w = up(&padded)?;
        let pos_grid = up(&get(&format!("{p}embeddings.position_embedding"), &[POS_GRID * POS_GRID, w])?)?;
        let cls = up(&get(&format!("{p}embeddings.class_embedding"), &[w])?)?;
        let cls_pos = up(&get(&format!("{p}embeddings.cls_position_embedding"), &[w])?)?;
        let pair = |get: &mut Load<'_>, name: &str| -> Result<(DevBuf, DevBuf), String> {
            Ok((up(&get(&format!("{name}.weight"), &[w])?)?, up(&get(&format!("{name}.bias"), &[w])?)?))
        };
        let ln_pre = pair(&mut get, &format!("{p}ln_pre"))?;
        let mut ls = Vec::with_capacity(layers);
        for l in 0..layers {
            let q = format!("{p}layers.{l}.");
            let ln1 = pair(&mut get, &format!("{q}ln_1"))?;
            let ln2 = pair(&mut get, &format!("{q}ln_2"))?;
            let (mut wqkv, mut bqkv) = (Vec::with_capacity(3 * w * w), Vec::with_capacity(3 * w));
            for proj in ["q_proj", "k_proj", "v_proj"] {
                wqkv.extend(get(&format!("{q}self_attn.{proj}.weight"), &[w, w])?);
                bqkv.extend(get(&format!("{q}self_attn.{proj}.bias"), &[w])?);
            }
            ls.push(Layer {
                ln1,
                ln2,
                wqkv: up(&wqkv)?,
                bqkv: up(&bqkv)?,
                wo: up(&get(&format!("{q}self_attn.out_proj.weight"), &[w, w])?)?,
                bo: up(&get(&format!("{q}self_attn.out_proj.bias"), &[w])?)?,
                ls1: up(&get(&format!("{q}ls_1.gamma"), &[w])?)?,
                ls2: up(&get(&format!("{q}ls_2.gamma"), &[w])?)?,
                wfc: up(&get(&format!("{q}mlp.c_fc.weight"), &[MLP, w])?)?,
                bfc: up(&get(&format!("{q}mlp.c_fc.bias"), &[MLP])?)?,
                wproj: up(&get(&format!("{q}mlp.c_proj.weight"), &[w, MLP])?)?,
                bproj: up(&get(&format!("{q}mlp.c_proj.bias"), &[w])?)?,
            });
        }
        let proj_in = up(&get(&format!("{PREFIX}proj_in.weight"), &[PROJ_HIDDEN, MERGED])?)?;
        let proj_out = up(&get(&format!("{PREFIX}proj_out.weight"), &[OUT_HIDDEN, PROJ_HIDDEN])?)?;
        let inv_freq = DevBuf::from_slice(&inv_freq()).map_err(|e| format!("{e:?}"))?;
        let r = max_rows.max(MERGE * MERGE + 1);
        let s = Scratch {
            patches: view(r * PATCH_K_PAD * 2)?,
            meta: view(r * 16)?,
            prow: view(r * 4)?,
            cu: view((r + 1) * 4)?,
            hidden: view(r * w * 2)?,
            normed: view(r * w * 2)?,
            qkv: view(r * 3 * w * 2)?,
            attn: view(r * w * 2)?,
            mlp: view(r * MLP * 2)?,
            acc: view(r * w * 4)?,
            feats: view(r / (MERGE * MERGE) * OUT_HIDDEN * 2)?,
        };
        Ok(Self { patch_w, pos_grid, cls, cls_pos, ln_pre, layers: ls, proj_in, proj_out, inv_freq, max_rows: r, s })
    }

    /// Tower rows the scratch holds.
    pub fn max_rows(&self) -> usize {
        self.max_rows
    }

    /// The feature rows of the last [`Self::encode`]: bf16 `[tokens, OUT_HIDDEN]`, the images' tokens in order.
    pub fn features(&self) -> &DevBuf {
        &self.s.feats
    }

    /// Encode `images` (asynchronous on `st`); returns the total tokens, whose rows are [`Self::features`]. Refused (`CudaError(1)`,
    /// nothing launched) when the batch exceeds the scratch or an image's patches do not match its grid.
    pub fn encode(&mut self, images: &[TowerImage<'_>], st: &Stream) -> Result<usize, CudaError> {
        let rows: usize = images.iter().map(TowerImage::tower_rows).sum();
        let tokens: usize = images.iter().map(TowerImage::tokens).sum();
        if images.is_empty()
            || rows > self.max_rows
            || images.iter().any(|im| im.tokens() == 0 || im.patches.len() != MERGE * MERGE * im.tokens() * PATCH_K)
        {
            return Err(super::INVALID);
        }
        let plan = BatchPlan::new(&images.iter().map(|im| (im.rows, im.cols)).collect::<Vec<_>>());
        let patches = MERGE * MERGE * tokens;
        let mut padded = vec![0u16; patches * PATCH_K_PAD];
        let mut at = 0;
        for im in images {
            for src in im.patches.chunks_exact(PATCH_K) {
                padded[at * PATCH_K_PAD..at * PATCH_K_PAD + PATCH_K].copy_from_slice(src);
                at += 1;
            }
        }
        st.sync()?; // the synchronous uploads below must not overtake work still queued on the scratch
        let s = &mut self.s;
        s.patches.upload(&padded)?;
        s.meta.upload(&plan.meta)?;
        s.prow.upload(&plan.prow)?;
        s.cu.upload(&plan.cu)?;
        let w = WIDTH;
        let rv = |b: &DevBuf, row: usize, width: usize, elem: usize, n: usize| b.subview(row * width * elem, n * width * elem);
        // patch embeddings (into `attn`, free until the first attention), then the embedding, ln_pre and layer 0's ln_1
        linear(&s.patches, PATCH_K_PAD, &self.patch_w, &mut s.attn, w, patches, PATCH_K_PAD, w, LinOut::Bf16, st)?;
        let ln0 = self.layers.first().map(|l| &l.ln1).unwrap_or(&self.ln_pre);
        unsafe {
            check(ffi::gb_inkling2_vis_embed(
                s.attn.ptr(),
                s.meta.ptr(),
                s.prow.ptr(),
                self.pos_grid.ptr(),
                self.cls.ptr(),
                self.cls_pos.ptr(),
                self.ln_pre.0.ptr(),
                self.ln_pre.1.ptr(),
                ln0.0.ptr(),
                ln0.1.ptr(),
                s.hidden.ptr(),
                s.normed.ptr(),
                rows as i32,
                LN_EPS,
                st.raw(),
            ))?;
        }
        // the fp32 chunk holds `max_rows x 1024`: a projection of width n runs over `max_rows * 1024 / n` rows at a time
        let max_rows = self.max_rows;
        let chunk = |n: usize| (max_rows * w / n).max(1);
        for (i, l) in self.layers.iter().enumerate() {
            let c = chunk(3 * w);
            for r0 in (0..rows).step_by(c) {
                let n = c.min(rows - r0);
                linear(&rv(&s.normed, r0, w, 2, n), w, &l.wqkv, &mut s.acc, 3 * w, n, w, 3 * w, LinOut::F32, st)?;
                unsafe {
                    check(ffi::gb_inkling2_vis_qkv_post(
                        s.acc.ptr(),
                        l.bqkv.ptr(),
                        s.meta.ptr(),
                        self.inv_freq.ptr(),
                        s.qkv.ptr(),
                        r0 as i32,
                        n as i32,
                        st.raw(),
                    ))?;
                }
            }
            unsafe {
                check(ffi::gb_inkling2_vis_attention(
                    s.qkv.ptr(),
                    s.cu.ptr(),
                    s.attn.ptr(),
                    images.len() as i32,
                    plan.max_len as i32,
                    0.125,
                    st.raw(),
                ))?;
            }
            let c = chunk(w);
            for r0 in (0..rows).step_by(c) {
                let n = c.min(rows - r0);
                linear(&rv(&s.attn, r0, w, 2, n), w, &l.wo, &mut s.acc, w, n, w, w, LinOut::F32, st)?;
                resid(s, &l.bo, &l.ls1, Some(&l.ln2), r0, n, st)?;
            }
            let c = chunk(MLP);
            for r0 in (0..rows).step_by(c) {
                let n = c.min(rows - r0);
                linear(&rv(&s.normed, r0, w, 2, n), w, &l.wfc, &mut s.acc, MLP, n, w, MLP, LinOut::F32, st)?;
                bias_gelu(&s.acc, Some(&l.bfc), &s.mlp, r0, n, MLP, st)?;
            }
            let next = self.layers.get(i + 1).map(|n| &n.ln1);
            let c = chunk(w);
            for r0 in (0..rows).step_by(c) {
                let n = c.min(rows - r0);
                linear(&rv(&s.mlp, r0, MLP, 2, n), MLP, &l.wproj, &mut s.acc, w, n, MLP, w, LinOut::F32, st)?;
                resid(s, &l.bproj, &l.ls2, next, r0, n, st)?;
            }
        }
        // the projector, image by image: its patch rows (after the CLS row) are [tokens, 4096] as they lie
        let c = chunk(PROJ_HIDDEN);
        let mut tok0 = 0;
        for (im, &row0) in images.iter().zip(&plan.cu) {
            let x = rv(&s.hidden, row0 as usize + 1, w, 2, MERGE * MERGE * im.tokens());
            for t0 in (0..im.tokens()).step_by(c) {
                let n = c.min(im.tokens() - t0);
                let xin = rv(&x, t0 * MERGE * MERGE, w, 2, n * MERGE * MERGE);
                linear(&xin, MERGED, &self.proj_in, &mut s.acc, PROJ_HIDDEN, n, MERGED, PROJ_HIDDEN, LinOut::F32, st)?;
                bias_gelu(&s.acc, None, &s.mlp, t0, n, PROJ_HIDDEN, st)?;
            }
            let mut out = rv(&s.feats, tok0, OUT_HIDDEN, 2, im.tokens());
            linear(
                &s.mlp,
                PROJ_HIDDEN,
                &self.proj_out,
                &mut out,
                OUT_HIDDEN,
                im.tokens(),
                PROJ_HIDDEN,
                OUT_HIDDEN,
                LinOut::Bf16,
                st,
            )?;
            tok0 += im.tokens();
        }
        Ok(tokens)
    }

    /// [`Self::encode`] and the feature rows on the host (bf16 bits `[tokens, OUT_HIDDEN]`); synchronises `st`.
    pub fn encode_host(&mut self, images: &[TowerImage<'_>], st: &Stream) -> Result<Vec<u16>, CudaError> {
        let tokens = self.encode(images, st)?;
        st.sync()?;
        let mut out = vec![0u16; tokens * OUT_HIDDEN];
        self.s.feats.download(&mut out)?;
        Ok(out)
    }
}

/// `hidden[r0 .. r0 + n] = bf16(hidden + bf16(bf16(acc + bias) * gamma))`, then `normed = LN(hidden)` when `ln` is given.
fn resid(
    s: &Scratch,
    bias: &DevBuf,
    gamma: &DevBuf,
    ln: Option<&(DevBuf, DevBuf)>,
    r0: usize,
    n: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    let null = core::ptr::null();
    unsafe {
        check(ffi::gb_inkling2_vis_resid(
            s.acc.ptr(),
            bias.ptr(),
            gamma.ptr(),
            s.hidden.ptr(),
            ln.map_or(null, |l| l.0.ptr() as *const _),
            ln.map_or(null, |l| l.1.ptr() as *const _),
            s.normed.ptr(),
            r0 as i32,
            n as i32,
            LN_EPS,
            st.raw(),
        ))
    }
}

/// `out[r0 .. r0 + n] = bf16(gelu_erf(bf16(acc + bias)))`, rows of `width`.
fn bias_gelu(
    acc: &DevBuf,
    bias: Option<&DevBuf>,
    out: &DevBuf,
    r0: usize,
    n: usize,
    width: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    unsafe {
        check(ffi::gb_inkling2_vis_bias_gelu(
            acc.ptr(),
            bias.map_or(core::ptr::null(), |b| b.ptr() as *const _),
            out.ptr_at(r0 * width * 2),
            n as i32,
            width as i32,
            st.raw(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_rope_frequencies_are_v_s_constants() {
        let f = inv_freq();
        assert_eq!(f[0], 1.0);
        assert_eq!(f[1], 10_000f64.powf(-4.0 / 64.0) as f32);
        assert!((f[15] as f64 - 10_000f64.powf(-60.0 / 64.0)).abs() < 1e-9);
    }

    #[test]
    fn a_batch_plan_is_cls_then_patches_in_merge_order() {
        let p = BatchPlan::new(&[(1, 2), (2, 1)]);
        assert_eq!(p.cu, vec![0, 9, 18]);
        assert_eq!(p.max_len, 9);
        // image 0: 1 x 2 tokens = 2 x 4 native patches; token 1's patches are (0, 2), (0, 3), (1, 2), (1, 3)
        assert_eq!(p.meta[0], [-1, -1, 2, 4]);
        assert_eq!(&p.meta[5..9], &[[0, 2, 2, 4], [0, 3, 2, 4], [1, 2, 2, 4], [1, 3, 2, 4]]);
        assert_eq!(&p.prow[..9], &[0, 0, 1, 2, 3, 4, 5, 6, 7]);
        // image 1 continues the patch rows after image 0's eight
        assert_eq!(p.meta[9], [-1, -1, 4, 2]);
        assert_eq!(&p.meta[14..18], &[[2, 0, 4, 2], [2, 1, 4, 2], [3, 0, 4, 2], [3, 1, 4, 2]]);
        assert_eq!(p.prow[10], 8);
    }
}
