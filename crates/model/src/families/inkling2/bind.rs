//! Mapping a pack's inventory onto one tensor-parallel rank's typed weights: [`bind`].
//!
//! One pure function, `(config, inventory, rank) -> Result<Inkling2Weights, BindError>`, that walks the config's recipe and claims,
//! for every slot, the one tensor that may fill it, with the dtype and shape the config implies and the slice of it this rank
//! loads. Every tensor of the pack is claimed exactly once — target, drafter and vision — on every rank, whether or not this
//! rank loads it, so a successful bind proves the pack holds exactly what the config describes.
//!
//! The contract is **first mismatch, named, no partial result** (as `deepseek_v41::bind`):
//!
//! * a tensor the config implies that the pack lacks is [`BindError::Missing`], with the role it plays;
//! * a wrong header dtype or shape is [`BindError::Dtype`] / [`BindError::Shape`];
//! * an EXL3 expert group whose `(k, n)`, width or codebook is not the implied one is [`BindError::Trellis`] (or
//!   [`BindError::Codebook`]); a group the scanner refused is [`BindError::Refused`] with the scanner's reason;
//! * a tensor in the pack that no slot claimed is [`BindError::Unexpected`] — including, under [`ExpertStaging::Owned`], an
//!   expert the rank does not own;
//! * a config or rank layout that cannot be split is [`BindError::Config`].
//!
//! **The TP layout** (rank `r` of `R`; the port spec 2 and 3.3, `config/pack-ranks.tsv` in the lab notes):
//!
//! | what | slice |
//! |---|---|
//! | `wq_du`, `gate_attn` `[H·D, hidden]` | rows of heads `[H/R·r, +H/R)` |
//! | `wr_du` `[H·d_rel, hidden]` | rows of the same heads (d_rel each) |
//! | `attn_sink_proj`, `q_l2_clip.scale`, `rel_l2_clip.scale` | rows of the same heads |
//! | `wk_dv`, `wv_dv` `[Hkv·D, hidden]`, local `k/v_sconv.weight` `[Hkv·D, 1, W]` | rows of KV heads `[Hkv/R·r, +Hkv/R)` |
//! | dynamic `k/v_sconv.static_w` `[W, Hkv·D]` | columns of the same KV heads |
//! | dynamic `k/v_sconv.weight_proj` `[Hkv·W, hidden]` | rows of the same KV heads (W lags each) |
//! | `wo_ud` `[hidden, H·D]` | columns of the rank's heads |
//! | routed experts | `E` with `E mod R == r` ([`ExpertOwnership::from_table`]) |
//! | `unembed` `[V, hidden]` | rows `[V/R·r, +V/R)` |
//! | `embed`, norms, AttnRes queries, convs on the hidden stream, router, `rel_logits_proj` | whole on every rank |
//! | drafter `q/k/v(_ctx)_proj`, `o_proj`, `gate/up_proj`, `down_proj` | heads / KV heads / MLP columns as above |
//! | drafter norms, `fuse_weight`, `mask_embed`, Markov head | whole on every rank |
//! | vision tower | rank 0 only |

use super::config::Inkling2Config;
use super::inventory::{ExpertStaging, GroupInfo, PackInventory};
use gb_cuda::moe_owned::ExpertOwnership;
use gb_exl3::Codebook;
use std::collections::BTreeSet;
use std::ops::Range;

/// A safetensors dtype this family's plain tensors use, spelled as the headers spell it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dtype {
    Bf16,
    F32,
}

impl Dtype {
    pub fn name(self) -> &'static str {
        match self {
            Dtype::Bf16 => "BF16",
            Dtype::F32 => "F32",
        }
    }
    pub fn bytes(self) -> u64 {
        match self {
            Dtype::Bf16 => 2,
            Dtype::F32 => 4,
        }
    }
}

impl std::fmt::Display for Dtype {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// Which part of a stored tensor a rank loads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Cut {
    Whole,
    /// A range of the first dimension.
    Rows(Range<usize>),
    /// A range of the last dimension (a strided read: every row contributes `len` elements).
    Cols(Range<usize>),
}

/// One plain tensor as stored, and the slice of it this rank loads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tensor {
    pub path: String,
    pub dtype: Dtype,
    /// The stored shape.
    pub shape: Vec<usize>,
    pub cut: Cut,
}

impl Tensor {
    /// The shape this rank holds.
    pub fn local_shape(&self) -> Vec<usize> {
        let mut s = self.shape.clone();
        match &self.cut {
            Cut::Whole => {}
            Cut::Rows(r) => s[0] = r.len(),
            Cut::Cols(c) => *s.last_mut().expect("a column cut of a scalar") = c.len(),
        }
        s
    }
    pub fn local_bytes(&self) -> u64 {
        self.local_shape().iter().product::<usize>() as u64 * self.dtype.bytes()
    }
}

/// One EXL3 linear `k -> n` (an expert projection): the group's prefix and what the scanner read from it.
#[derive(Clone, Debug, PartialEq)]
pub struct Exl3 {
    pub prefix: String,
    pub info: GroupInfo,
}

impl Exl3 {
    /// The group's bytes (trellis, both scales and the marker).
    pub fn bytes(&self) -> u64 {
        let g = &self.info;
        g.trellis.bytes + g.in_scale.bytes + g.out_scale.bytes + g.marker.as_ref().map_or(0, |m| m.bytes)
    }
}

/// One routed expert this rank holds.
#[derive(Clone, Debug, PartialEq)]
pub struct Expert {
    /// The global expert id.
    pub id: u32,
    pub gate: Exl3,
    pub up: Exl3,
    pub down: Exl3,
}

/// The norms in front of a layer's attention: one input on a sliding layer, one per projection input on a global layer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AttnNorms {
    Local { attn_norm: Tensor },
    Global { q: Tensor, k: Tensor, v: Tensor },
}

/// A K or V short convolution: static on a sliding layer, dynamic (input-conditioned taps) on a global layer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum KvConv {
    Static { weight: Tensor },
    Dynamic { static_w: Tensor, weight_proj: Tensor },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Attention {
    pub wq: Tensor,
    pub wr: Tensor,
    pub gate: Tensor,
    pub sink: Tensor,
    pub wk: Tensor,
    pub wv: Tensor,
    pub wo: Tensor,
    pub q_scale: Tensor,
    pub r_scale: Tensor,
    pub rel_proj: Tensor,
    pub k_conv: KvConv,
    pub v_conv: KvConv,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Layer {
    pub index: usize,
    pub norms: AttnNorms,
    pub attn: Attention,
    pub attn_sconv: Tensor,
    pub mlp_norm: Tensor,
    pub mlp_sconv: Tensor,
    pub router: Tensor,
    pub router_bias: Tensor,
    /// The rank's experts, ascending by global id (the ownership's local order).
    pub experts: Vec<Expert>,
}

/// The block attention residual's learned queries.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AttnRes {
    /// `attn_queries.N` feeds layer `N + 1` (layer 0 has none): `[3, hidden]` in front of a global layer, `[hidden]` otherwise.
    pub attn_queries: Vec<Tensor>,
    pub mlp_queries: Vec<Tensor>,
    pub output_query: Tensor,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DraftLayer {
    pub index: usize,
    pub dflare_norm: Tensor,
    pub input_norm: Tensor,
    pub post_attention_norm: Tensor,
    pub q_proj: Tensor,
    pub k_proj: Tensor,
    pub v_proj: Tensor,
    pub o_proj: Tensor,
    pub q_norm: Tensor,
    pub k_norm: Tensor,
    pub k_proj_ctx: Tensor,
    pub v_proj_ctx: Tensor,
    pub k_norm_ctx: Tensor,
    pub gate_proj: Tensor,
    pub up_proj: Tensor,
    pub down_proj: Tensor,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MarkovHead {
    pub dflare_norm: Tensor,
    pub rnn_proj: Tensor,
    pub rnn_bias: Tensor,
    pub markov_w1: Tensor,
    pub hidden_out: Tensor,
    pub hidden_out_bias: Tensor,
}

/// The DSpark drafter (`mtp.safetensors`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Drafter {
    pub fuse_weight: Tensor,
    pub mask_embed: Tensor,
    pub norm: Tensor,
    pub layers: Vec<DraftLayer>,
    pub markov: MarkovHead,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VisionLayer {
    pub ln_1: (Tensor, Tensor),
    pub ln_2: (Tensor, Tensor),
    pub ls_1: Tensor,
    pub ls_2: Tensor,
    pub q: (Tensor, Tensor),
    pub k: (Tensor, Tensor),
    pub v: (Tensor, Tensor),
    pub out: (Tensor, Tensor),
    pub c_fc: (Tensor, Tensor),
    pub c_proj: (Tensor, Tensor),
}

/// The vision tower and its 2x2 merge projector (rank 0 only).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Vision {
    pub class_embedding: Tensor,
    pub cls_position_embedding: Tensor,
    pub patch_embedding: Tensor,
    pub position_embedding: Tensor,
    pub ln_pre: (Tensor, Tensor),
    pub layers: Vec<VisionLayer>,
    pub proj_in: Tensor,
    pub proj_out: Tensor,
}

/// One rank's weights.
#[derive(Clone, Debug, PartialEq)]
pub struct Inkling2Weights {
    pub rank: usize,
    pub ranks: usize,
    pub ownership: ExpertOwnership,
    pub embed: Tensor,
    pub embed_norm: Tensor,
    pub attn_res: AttnRes,
    pub layers: Vec<Layer>,
    pub norm: Tensor,
    pub unembed: Tensor,
    pub drafter: Drafter,
    /// `Some` on rank 0 only.
    pub vision: Option<Vision>,
}

impl Inkling2Weights {
    /// Every plain tensor this rank loads.
    pub fn tensors(&self) -> Vec<&Tensor> {
        let mut v = vec![&self.embed, &self.embed_norm, &self.norm, &self.unembed, &self.attn_res.output_query];
        v.extend(self.attn_res.attn_queries.iter().chain(&self.attn_res.mlp_queries));
        for l in &self.layers {
            match &l.norms {
                AttnNorms::Local { attn_norm } => v.push(attn_norm),
                AttnNorms::Global { q, k, v: vn } => v.extend([q, k, vn]),
            }
            let a = &l.attn;
            v.extend([&a.wq, &a.wr, &a.gate, &a.sink, &a.wk, &a.wv, &a.wo, &a.q_scale, &a.r_scale, &a.rel_proj]);
            for c in [&a.k_conv, &a.v_conv] {
                match c {
                    KvConv::Static { weight } => v.push(weight),
                    KvConv::Dynamic { static_w, weight_proj } => v.extend([static_w, weight_proj]),
                }
            }
            v.extend([&l.attn_sconv, &l.mlp_norm, &l.mlp_sconv, &l.router, &l.router_bias]);
        }
        let d = &self.drafter;
        v.extend([&d.fuse_weight, &d.mask_embed, &d.norm]);
        for l in &d.layers {
            v.extend([
                &l.dflare_norm,
                &l.input_norm,
                &l.post_attention_norm,
                &l.q_proj,
                &l.k_proj,
                &l.v_proj,
                &l.o_proj,
                &l.q_norm,
                &l.k_norm,
                &l.k_proj_ctx,
                &l.v_proj_ctx,
                &l.k_norm_ctx,
                &l.gate_proj,
                &l.up_proj,
                &l.down_proj,
            ]);
        }
        let m = &d.markov;
        v.extend([&m.dflare_norm, &m.rnn_proj, &m.rnn_bias, &m.markov_w1, &m.hidden_out, &m.hidden_out_bias]);
        if let Some(t) = &self.vision {
            v.extend([&t.class_embedding, &t.cls_position_embedding, &t.patch_embedding, &t.position_embedding]);
            v.extend([&t.ln_pre.0, &t.ln_pre.1, &t.proj_in, &t.proj_out]);
            for l in &t.layers {
                for (a, b) in [&l.ln_1, &l.ln_2, &l.q, &l.k, &l.v, &l.out, &l.c_fc, &l.c_proj] {
                    v.extend([a, b]);
                }
                v.extend([&l.ls_1, &l.ls_2]);
            }
        }
        v
    }

    /// Bytes this rank loads: its plain slices plus its experts' groups.
    pub fn local_bytes(&self) -> u64 {
        let plain: u64 = self.tensors().iter().map(|t| t.local_bytes()).sum();
        let experts: u64 =
            self.layers.iter().flat_map(|l| &l.experts).map(|e| e.gate.bytes() + e.up.bytes() + e.down.bytes()).sum();
        plain + experts
    }
}

/// Why a pack does not bind onto this family's weights. Every variant names the tensor it is about.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BindError {
    Missing {
        path: String,
        role: &'static str,
    },
    Dtype {
        path: String,
        want: Dtype,
        got: String,
    },
    Shape {
        path: String,
        want: Vec<usize>,
        got: Vec<usize>,
    },
    /// An EXL3 group whose `(k, n)` or width is not the implied one (`got`: k, n, bits twice).
    Trellis {
        path: String,
        want: (usize, usize, u8),
        got: (usize, usize, u8),
    },
    /// An EXL3 group whose codebook marker is not the one `quantization_config.codebook` names, or whose scales are not `suh`/`svh`.
    Codebook {
        path: String,
        want: Codebook,
        got: Codebook,
    },
    /// A group the checkpoint scanner refused.
    Refused {
        path: String,
        why: String,
    },
    Unexpected {
        path: String,
    },
    Config(String),
}

impl std::fmt::Display for BindError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BindError::Missing { path, role } => write!(f, "inkling2: `{path}` is not in the pack ({role})"),
            BindError::Dtype { path, want, got } => write!(f, "inkling2: `{path}`: expected {want}, found {got}"),
            BindError::Shape { path, want, got } => write!(f, "inkling2: `{path}`: expected shape {want:?}, found {got:?}"),
            BindError::Trellis { path, want, got } => write!(
                f,
                "inkling2: `{path}`: expected an EXL3 group {}x{} at {} bpw, found {}x{} at {} bpw",
                want.0,
                want.1,
                want.2 as f32 / 2.0,
                got.0,
                got.1,
                got.2 as f32 / 2.0
            ),
            BindError::Codebook { path, want, got } => {
                write!(f, "inkling2: `{path}`: expected the {} codebook, found {}", want.name(), got.name())
            }
            BindError::Refused { path, why } => write!(f, "inkling2: `{path}`: the scanner refused the group: {why}"),
            BindError::Unexpected { path } => write!(f, "inkling2: `{path}` is in the pack and no slot of this rank takes it"),
            BindError::Config(m) => write!(f, "inkling2: {m}"),
        }
    }
}

impl std::error::Error for BindError {}

/// The binding rank.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RankSel {
    pub rank: usize,
    pub ranks: usize,
    pub staging: ExpertStaging,
}

/// `table[e]` = the rank that owns expert `e`: `e mod ranks` (the pack's expert shards are cut this way).
pub fn expert_table(experts: usize, ranks: usize) -> Vec<u32> {
    (0..experts).map(|e| (e % ranks) as u32).collect()
}

struct Binder<'a> {
    inv: &'a PackInventory,
    claimed_plain: BTreeSet<&'a str>,
    claimed_groups: BTreeSet<&'a str>,
}

/// The slices a rank takes of each split dimension.
struct Split {
    heads: Range<usize>,
    kv_heads: Range<usize>,
    vocab: Range<usize>,
    draft_heads: Range<usize>,
    draft_kv_heads: Range<usize>,
    draft_mlp: Range<usize>,
}

fn part(n: usize, rank: usize, ranks: usize) -> Range<usize> {
    let w = n / ranks;
    w * rank..w * (rank + 1)
}

fn scale(r: &Range<usize>, by: usize) -> Range<usize> {
    r.start * by..r.end * by
}

impl<'a> Binder<'a> {
    fn tensor(&mut self, path: &str, dtype: Dtype, shape: &[usize], cut: Cut, role: &'static str) -> Result<Tensor, BindError> {
        let Some((key, t)) = self.inv.plain.get_key_value(path) else {
            return Err(BindError::Missing { path: path.to_string(), role });
        };
        self.claimed_plain.insert(key.as_str());
        if t.dtype != dtype.name() {
            return Err(BindError::Dtype { path: path.to_string(), want: dtype, got: t.dtype.clone() });
        }
        if t.shape != shape {
            return Err(BindError::Shape { path: path.to_string(), want: shape.to_vec(), got: t.shape.clone() });
        }
        Ok(Tensor { path: path.to_string(), dtype, shape: shape.to_vec(), cut })
    }

    fn bf16(&mut self, path: &str, shape: &[usize], cut: Cut, role: &'static str) -> Result<Tensor, BindError> {
        self.tensor(path, Dtype::Bf16, shape, cut, role)
    }

    fn whole(&mut self, path: &str, shape: &[usize], role: &'static str) -> Result<Tensor, BindError> {
        self.bf16(path, shape, Cut::Whole, role)
    }

    /// An EXL3 group `k -> n` at the config's width and codebook, fp16 `suh`/`svh` scales, no bias.
    fn exl3(&mut self, prefix: &str, k: usize, n: usize, cfg: &Inkling2Config) -> Result<Exl3, BindError> {
        if let Some(why) = self.inv.refused.get(prefix) {
            return Err(BindError::Refused { path: prefix.to_string(), why: why.clone() });
        }
        let Some((key, g)) = self.inv.groups.get_key_value(prefix) else {
            let path = format!("{prefix}.trellis");
            return Err(BindError::Missing { path, role: "an EXL3 routed expert projection" });
        };
        self.claimed_groups.insert(key.as_str());
        let path = format!("{prefix}.trellis");
        let want = (k, n, cfg.quant.bits_twice);
        let got = (g.k, g.n, g.bits.twice());
        if got != want {
            return Err(BindError::Trellis { path, want, got });
        }
        if g.codebook != cfg.quant.codebook {
            return Err(BindError::Codebook { path, want: cfg.quant.codebook, got: g.codebook });
        }
        if (g.in_scales, g.out_scales) != ("suh", "svh") {
            return Err(BindError::Missing { path: format!("{prefix}.svh"), role: "the fp16 scales (`out_scales: always`)" });
        }
        if g.bias.is_some() {
            return Err(BindError::Unexpected { path: format!("{prefix}.bias") });
        }
        Ok(Exl3 { prefix: prefix.to_string(), info: g.clone() })
    }

    fn attention(&mut self, cfg: &Inkling2Config, l: usize, s: &Split) -> Result<Attention, BindError> {
        let p = format!("model.llm.layers.{l}.attn.");
        let (h, d, hq, hkv, w) = (cfg.hidden, cfg.head_dim, cfg.heads, cfg.kv_heads, cfg.sconv_kernel);
        let q_rows = Cut::Rows(scale(&s.heads, d));
        let kv_rows = Cut::Rows(scale(&s.kv_heads, d));
        let conv = |b: &mut Self, which: &str| -> Result<KvConv, BindError> {
            if cfg.is_global(l) {
                Ok(KvConv::Dynamic {
                    static_w: b.bf16(
                        &format!("{p}{which}_sconv.static_w"),
                        &[w, hkv * d],
                        Cut::Cols(scale(&s.kv_heads, d)),
                        "a dynamic conv's static taps",
                    )?,
                    weight_proj: b.bf16(
                        &format!("{p}{which}_sconv.weight_proj"),
                        &[hkv * w, h],
                        Cut::Rows(scale(&s.kv_heads, w)),
                        "a dynamic conv's tap projection",
                    )?,
                })
            } else {
                Ok(KvConv::Static {
                    weight: b.bf16(
                        &format!("{p}{which}_sconv.weight"),
                        &[hkv * d, 1, w],
                        Cut::Rows(scale(&s.kv_heads, d)),
                        "a static K/V conv",
                    )?,
                })
            }
        };
        Ok(Attention {
            wq: self.bf16(&format!("{p}wq_du.weight"), &[hq * d, h], q_rows.clone(), "the query projection")?,
            wr: self.bf16(
                &format!("{p}wr_du.weight"),
                &[hq * cfg.d_rel, h],
                Cut::Rows(scale(&s.heads, cfg.d_rel)),
                "the relative-position query projection",
            )?,
            gate: self.bf16(&format!("{p}gate_attn.weight"), &[hq * d, h], q_rows, "the attention output gate")?,
            sink: self.bf16(
                &format!("{p}attn_sink_proj.weight"),
                &[hq, h],
                Cut::Rows(s.heads.clone()),
                "the input-conditioned sink",
            )?,
            wk: self.bf16(&format!("{p}wk_dv.weight"), &[hkv * d, h], kv_rows.clone(), "the key projection")?,
            wv: self.bf16(&format!("{p}wv_dv.weight"), &[hkv * d, h], kv_rows, "the value projection")?,
            wo: self.bf16(&format!("{p}wo_ud.weight"), &[h, hq * d], Cut::Cols(scale(&s.heads, d)), "the output projection")?,
            q_scale: self.bf16(&format!("{p}q_l2_clip.scale"), &[hq, d], Cut::Rows(s.heads.clone()), "the q clip scale")?,
            r_scale: self.bf16(
                &format!("{p}rel_l2_clip.scale"),
                &[hq, cfg.d_rel],
                Cut::Rows(s.heads.clone()),
                "the r clip scale",
            )?,
            rel_proj: self.whole(
                &format!("{p}rel_logits_proj.proj"),
                &[cfg.d_rel, cfg.rel_extent],
                "the relative-logit table",
            )?,
            k_conv: conv(self, "k")?,
            v_conv: conv(self, "v")?,
        })
    }

    fn layer(
        &mut self,
        cfg: &Inkling2Config,
        l: usize,
        s: &Split,
        own: &ExpertOwnership,
        staging: ExpertStaging,
    ) -> Result<Layer, BindError> {
        let p = format!("model.llm.layers.{l}.");
        let h = cfg.hidden;
        let norms = if cfg.is_global(l) {
            AttnNorms::Global {
                q: self.whole(&format!("{p}q_input_norm.weight"), &[h], "the query input norm")?,
                k: self.whole(&format!("{p}k_input_norm.weight"), &[h], "the key input norm")?,
                v: self.whole(&format!("{p}v_input_norm.weight"), &[h], "the value input norm")?,
            }
        } else {
            AttnNorms::Local { attn_norm: self.whole(&format!("{p}attn_norm.weight"), &[h], "the attention input norm")? }
        };
        let attn = self.attention(cfg, l, s)?;
        let w = cfg.sconv_kernel;
        let attn_sconv = self.whole(&format!("{p}attn_sconv.weight"), &[h, 1, w], "the attention output conv")?;
        let mlp_norm = self.whole(&format!("{p}mlp_norm.weight"), &[h], "the MoE input norm")?;
        let mlp_sconv = self.whole(&format!("{p}mlp_sconv.weight"), &[h, 1, w], "the MoE output conv")?;
        let router = self.whole(&format!("{p}mlp.gate.weight"), &[cfg.experts, h], "the router")?;
        let router_bias =
            self.tensor(&format!("{p}mlp.gate.bias"), Dtype::F32, &[cfg.experts], Cut::Whole, "the router's selection bias")?;
        let i = cfg.moe_intermediate;
        let mut experts = Vec::with_capacity(own.local());
        for e in 0..cfg.experts {
            let x = format!("{p}mlp.experts.{e}.");
            let owned = own.owns(e);
            if !owned && staging == ExpertStaging::Owned {
                // a rank's folder holds only its own experts' shards; another rank's expert here is a staging error
                for proj in ["gate_proj", "up_proj", "down_proj"] {
                    let g = format!("{x}{proj}");
                    if self.inv.groups.contains_key(&g) || self.inv.refused.contains_key(&g) {
                        return Err(BindError::Unexpected { path: format!("{g}.trellis") });
                    }
                }
                continue;
            }
            let gate = self.exl3(&format!("{x}gate_proj"), h, i, cfg)?;
            let up = self.exl3(&format!("{x}up_proj"), h, i, cfg)?;
            let down = self.exl3(&format!("{x}down_proj"), i, h, cfg)?;
            if owned {
                experts.push(Expert { id: e as u32, gate, up, down });
            }
        }
        Ok(Layer { index: l, norms, attn, attn_sconv, mlp_norm, mlp_sconv, router, router_bias, experts })
    }

    fn drafter(&mut self, cfg: &Inkling2Config, s: &Split) -> Result<Drafter, BindError> {
        let m = &cfg.mtp;
        let (h, d) = (m.hidden, m.head_dim);
        let taps = m.target_layer_ids.len();
        let q_rows = Cut::Rows(scale(&s.draft_heads, d));
        let kv_rows = Cut::Rows(scale(&s.draft_kv_heads, d));
        let mut layers = Vec::with_capacity(m.layers);
        for l in 0..m.layers {
            let p = format!("layers.{l}.");
            let a = format!("{p}self_attn.");
            layers.push(DraftLayer {
                index: l,
                dflare_norm: self.whole(&format!("{p}dflare_norm.weight"), &[h], "a draft layer's feature norm")?,
                input_norm: self.whole(&format!("{p}input_layernorm.weight"), &[h], "a draft layer's input norm")?,
                post_attention_norm: self.whole(&format!("{p}post_attention_layernorm.weight"), &[h], "a draft MLP norm")?,
                q_proj: self.bf16(&format!("{a}q_proj.weight"), &[m.heads * d, h], q_rows.clone(), "a draft query projection")?,
                k_proj: self.bf16(
                    &format!("{a}k_proj.weight"),
                    &[m.kv_heads * d, h],
                    kv_rows.clone(),
                    "a draft key projection",
                )?,
                v_proj: self.bf16(
                    &format!("{a}v_proj.weight"),
                    &[m.kv_heads * d, h],
                    kv_rows.clone(),
                    "a draft value projection",
                )?,
                o_proj: self.bf16(
                    &format!("{a}o_proj.weight"),
                    &[h, m.heads * d],
                    Cut::Cols(scale(&s.draft_heads, d)),
                    "a draft output projection",
                )?,
                q_norm: self.whole(&format!("{a}q_norm.weight"), &[d], "a draft per-head query norm")?,
                k_norm: self.whole(&format!("{a}k_norm.weight"), &[d], "a draft per-head key norm")?,
                k_proj_ctx: self.bf16(
                    &format!("{a}k_proj_ctx.weight"),
                    &[m.kv_heads * d, h],
                    kv_rows.clone(),
                    "a draft context key projection",
                )?,
                v_proj_ctx: self.bf16(
                    &format!("{a}v_proj_ctx.weight"),
                    &[m.kv_heads * d, h],
                    kv_rows.clone(),
                    "a draft context value projection",
                )?,
                k_norm_ctx: self.whole(&format!("{a}k_norm_ctx.weight"), &[d], "a draft context key norm")?,
                gate_proj: self.bf16(
                    &format!("{p}mlp.gate_proj.weight"),
                    &[m.intermediate, h],
                    Cut::Rows(s.draft_mlp.clone()),
                    "a draft MLP gate",
                )?,
                up_proj: self.bf16(
                    &format!("{p}mlp.up_proj.weight"),
                    &[m.intermediate, h],
                    Cut::Rows(s.draft_mlp.clone()),
                    "a draft MLP up projection",
                )?,
                down_proj: self.bf16(
                    &format!("{p}mlp.down_proj.weight"),
                    &[h, m.intermediate],
                    Cut::Cols(s.draft_mlp.clone()),
                    "a draft MLP down projection",
                )?,
            });
        }
        let r = m.markov_rank;
        // the GRU-like cell: [state r | markov_w1(prev) r | hidden | f_rnn hidden] -> [gate r | candidate r | out r]
        let rnn_in = 2 * r + 2 * h;
        Ok(Drafter {
            fuse_weight: self.whole("fuse_weight", &[m.layers + 1, taps], "the per-layer target-feature mix")?,
            mask_embed: self.whole("mask_embed", &[h], "the block's mask row")?,
            norm: self.whole("norm.weight", &[h], "the drafter's final norm")?,
            layers,
            markov: MarkovHead {
                dflare_norm: self.whole("markov_head.dflare_norm.weight", &[h], "the Markov head's feature norm")?,
                rnn_proj: self.whole("markov_head.rnn_proj.weight", &[3 * r, rnn_in], "the Markov cell")?,
                rnn_bias: self.whole("markov_head.rnn_proj.bias", &[3 * r], "the Markov cell's bias")?,
                markov_w1: self.whole("markov_head.markov_w1.weight", &[cfg.vocab, r], "the previous-token table")?,
                hidden_out: self.whole("markov_head.hidden_out.weight", &[h, r], "the latent's hidden projection")?,
                hidden_out_bias: self.whole("markov_head.hidden_out.bias", &[h], "the latent projection's bias")?,
            },
        })
    }

    fn vision(&mut self, cfg: &Inkling2Config) -> Result<Vision, BindError> {
        let v = &cfg.vision;
        let (w, p) = (v.hidden, "model.visual.backbone.");
        let pair = |b: &mut Self, name: &str, out: usize, inp: Option<usize>| -> Result<(Tensor, Tensor), BindError> {
            let weight = match inp {
                Some(k) => b.whole(&format!("{name}.weight"), &[out, k], "a vision linear")?,
                None => b.whole(&format!("{name}.weight"), &[out], "a vision LayerNorm")?,
            };
            Ok((weight, b.whole(&format!("{name}.bias"), &[out], "a vision bias")?))
        };
        let class_embedding = self.whole(&format!("{p}embeddings.class_embedding"), &[w], "the CLS token")?;
        let cls_position_embedding = self.whole(&format!("{p}embeddings.cls_position_embedding"), &[w], "the CLS position")?;
        let patch_embedding =
            self.whole(&format!("{p}embeddings.patch_embedding.weight"), &[w, v.patch_features()], "the patch embedding")?;
        let position_embedding =
            self.whole(&format!("{p}embeddings.position_embedding"), &[v.posemb_grid * v.posemb_grid, w], "the position grid")?;
        let ln_pre = pair(self, &format!("{p}ln_pre"), w, None)?;
        let mut layers = Vec::with_capacity(v.layers);
        for l in 0..v.layers {
            let q = format!("{p}layers.{l}.");
            layers.push(VisionLayer {
                ln_1: pair(self, &format!("{q}ln_1"), w, None)?,
                ln_2: pair(self, &format!("{q}ln_2"), w, None)?,
                ls_1: self.whole(&format!("{q}ls_1.gamma"), &[w], "a layer scale")?,
                ls_2: self.whole(&format!("{q}ls_2.gamma"), &[w], "a layer scale")?,
                q: pair(self, &format!("{q}self_attn.q_proj"), w, Some(w))?,
                k: pair(self, &format!("{q}self_attn.k_proj"), w, Some(w))?,
                v: pair(self, &format!("{q}self_attn.v_proj"), w, Some(w))?,
                out: pair(self, &format!("{q}self_attn.out_proj"), w, Some(w))?,
                c_fc: pair(self, &format!("{q}mlp.c_fc"), v.mlp, Some(w))?,
                c_proj: pair(self, &format!("{q}mlp.c_proj"), w, Some(v.mlp))?,
            });
        }
        Ok(Vision {
            class_embedding,
            cls_position_embedding,
            patch_embedding,
            position_embedding,
            ln_pre,
            layers,
            proj_in: self.whole(
                "model.visual.proj_in.weight",
                &[v.projection_hidden, v.merged_width()],
                "the merge projector",
            )?,
            proj_out: self.whole(
                "model.visual.proj_out.weight",
                &[cfg.hidden, v.projection_hidden],
                "the projector's output to the LM width",
            )?,
        })
    }
}

/// Bind rank `sel.rank` of `sel.ranks` onto the pack inventory `inv`.
pub fn bind(cfg: &Inkling2Config, inv: &PackInventory, sel: RankSel) -> Result<Inkling2Weights, BindError> {
    let RankSel { rank, ranks, staging } = sel;
    cfg.check_ranks(ranks).map_err(BindError::Config)?;
    if rank >= ranks {
        return Err(BindError::Config(format!("rank {rank} of a {ranks}-rank group")));
    }
    let ownership = ExpertOwnership::from_table(&expert_table(cfg.experts, ranks), rank, ranks)
        .map_err(|e| BindError::Config(format!("expert ownership of rank {rank} of {ranks}: {e}")))?;
    let split = Split {
        heads: part(cfg.heads, rank, ranks),
        kv_heads: part(cfg.kv_heads, rank, ranks),
        vocab: part(cfg.vocab, rank, ranks),
        draft_heads: part(cfg.mtp.heads, rank, ranks),
        draft_kv_heads: part(cfg.mtp.kv_heads, rank, ranks),
        draft_mlp: part(cfg.mtp.intermediate, rank, ranks),
    };
    let mut b = Binder { inv, claimed_plain: BTreeSet::new(), claimed_groups: BTreeSet::new() };
    let h = cfg.hidden;
    let embed = b.whole("model.llm.embed.weight", &[cfg.vocab, h], "the token embedding")?;
    let embed_norm = b.whole("model.llm.embed_norm.weight", &[h], "the embedding norm")?;
    let mut attn_queries = Vec::with_capacity(cfg.layers - 1);
    for n in 0..cfg.layers - 1 {
        let shape: &[usize] = if cfg.attn_query_rows(n + 1) == 3 { &[3, h] } else { &[h] };
        let path = format!("model.llm.attn_res.attn_queries.{n}");
        attn_queries.push(b.tensor(&path, Dtype::F32, shape, Cut::Whole, "an attention-input residual query")?);
    }
    let mut mlp_queries = Vec::with_capacity(cfg.layers);
    for n in 0..cfg.layers {
        let path = format!("model.llm.attn_res.mlp_queries.{n}");
        mlp_queries.push(b.tensor(&path, Dtype::F32, &[h], Cut::Whole, "an MoE-input residual query")?);
    }
    let output_query = b.tensor("model.llm.attn_res.output_query", Dtype::F32, &[h], Cut::Whole, "the final residual query")?;
    let mut layers = Vec::with_capacity(cfg.layers);
    for l in 0..cfg.layers {
        layers.push(b.layer(cfg, l, &split, &ownership, staging)?);
    }
    let norm = b.whole("model.llm.norm.weight", &[h], "the final norm")?;
    let unembed = b.bf16("model.llm.unembed.weight", &[cfg.vocab, h], Cut::Rows(split.vocab.clone()), "the unembedding")?;
    let drafter = b.drafter(cfg, &split)?;
    let vision = b.vision(cfg)?;
    // closed world: nothing of the pack is left unclaimed
    if let Some(n) = inv.plain.keys().find(|n| !b.claimed_plain.contains(n.as_str())) {
        return Err(BindError::Unexpected { path: n.clone() });
    }
    if let Some(g) = inv.groups.keys().find(|g| !b.claimed_groups.contains(g.as_str())) {
        return Err(BindError::Unexpected { path: format!("{g}.trellis") });
    }
    if let Some(g) = inv.refused.keys().next() {
        return Err(BindError::Unexpected { path: format!("{g}.trellis") });
    }
    Ok(Inkling2Weights {
        rank,
        ranks,
        ownership,
        embed,
        embed_norm,
        attn_res: AttnRes { attn_queries, mlp_queries, output_query },
        layers,
        norm,
        unembed,
        drafter,
        vision: (rank == 0).then_some(vision),
    })
}

#[cfg(test)]
mod tests {
    use super::super::config::tests::cfg;
    use super::super::inventory::{from_table, tests::TABLE};
    use super::*;
    use std::sync::LazyLock;

    static INV: LazyLock<PackInventory> = LazyLock::new(|| from_table(TABLE).unwrap());

    fn inv() -> &'static PackInventory {
        &INV
    }

    fn full(rank: usize, ranks: usize) -> RankSel {
        RankSel { rank, ranks, staging: ExpertStaging::Full }
    }

    const GIB: f64 = (1u64 << 30) as f64;

    #[test]
    fn every_rank_binds_the_whole_pack_and_takes_its_share() {
        let c = cfg();
        let all: Vec<Inkling2Weights> = (0..4).map(|r| bind(&c, inv(), full(r, 4)).unwrap_or_else(|e| panic!("{e}"))).collect();
        // experts: E mod 4 == r, 96 each, the union is 0..384 and disjoint, identically on every layer
        let mut seen = vec![0u32; c.experts];
        for (r, w) in all.iter().enumerate() {
            assert_eq!(w.ownership.local(), 96);
            assert!(w.ownership.owned().iter().all(|&e| e as usize % 4 == r));
            for l in &w.layers {
                let ids: Vec<u32> = l.experts.iter().map(|e| e.id).collect();
                assert_eq!(ids, w.ownership.owned(), "layer {}", l.index);
            }
            for &e in w.ownership.owned() {
                seen[e as usize] += 1;
            }
        }
        assert!(seen.iter().all(|&n| n == 1), "every expert on exactly one rank");
        // attention: the rank slices tile every split tensor exactly, in rank order
        let tiles = |pick: &dyn Fn(&Inkling2Weights) -> &Tensor| {
            let mut next = 0;
            for w in &all {
                let t = pick(w);
                let r = match &t.cut {
                    Cut::Rows(r) | Cut::Cols(r) => r.clone(),
                    Cut::Whole => panic!("{} is not split", t.path),
                };
                assert_eq!(r.start, next, "{}", t.path);
                next = r.end;
            }
            let t = pick(&all[0]);
            let axis = if matches!(t.cut, Cut::Rows(_)) { 0 } else { t.shape.len() - 1 };
            assert_eq!(next, t.shape[axis], "{} tiles its dimension", t.path);
        };
        for l in [0usize, 5, 46, 47] {
            tiles(&|w| &w.layers[l].attn.wq);
            tiles(&|w| &w.layers[l].attn.wr);
            tiles(&|w| &w.layers[l].attn.gate);
            tiles(&|w| &w.layers[l].attn.sink);
            tiles(&|w| &w.layers[l].attn.wk);
            tiles(&|w| &w.layers[l].attn.wv);
            tiles(&|w| &w.layers[l].attn.wo);
            tiles(&|w| &w.layers[l].attn.q_scale);
            tiles(&|w| &w.layers[l].attn.r_scale);
        }
        tiles(&|w| &w.unembed);
        tiles(&|w| &w.drafter.layers[2].q_proj);
        tiles(&|w| &w.drafter.layers[2].k_proj_ctx);
        tiles(&|w| &w.drafter.layers[2].o_proj);
        tiles(&|w| &w.drafter.layers[2].gate_proj);
        tiles(&|w| &w.drafter.layers[2].down_proj);
        for which in [0, 1] {
            let conv = move |w: &Inkling2Weights, part: usize| -> Tensor {
                let a = &w.layers[11].attn;
                match (if which == 0 { &a.k_conv } else { &a.v_conv }, part) {
                    (KvConv::Dynamic { static_w, .. }, 0) => static_w.clone(),
                    (KvConv::Dynamic { weight_proj, .. }, _) => weight_proj.clone(),
                    _ => panic!("layer 11 is global"),
                }
            };
            let s: Vec<Tensor> = all.iter().map(|w| conv(w, 0)).collect();
            let p: Vec<Tensor> = all.iter().map(|w| conv(w, 1)).collect();
            for (r, (s, p)) in s.iter().zip(&p).enumerate() {
                assert_eq!(s.cut, Cut::Cols(256 * r..256 * (r + 1)));
                assert_eq!(p.cut, Cut::Rows(8 * r..8 * (r + 1)));
            }
        }
        // the spec's TP4 shapes on rank 2
        let w = &all[2];
        let a = &w.layers[5].attn;
        assert_eq!((a.wq.cut.clone(), a.wq.local_shape()), (Cut::Rows(3072..4608), vec![1536, 4608]));
        assert_eq!((a.wr.cut.clone(), a.sink.cut.clone()), (Cut::Rows(384..576), Cut::Rows(24..36)));
        assert_eq!((a.wk.cut.clone(), a.wk.local_shape()), (Cut::Rows(512..768), vec![256, 4608]));
        assert_eq!((a.wo.cut.clone(), a.wo.local_shape()), (Cut::Cols(3072..4608), vec![4608, 1536]));
        assert_eq!(w.unembed.local_shape(), vec![50_256, 4608]);
        assert_eq!((w.embed.cut.clone(), a.rel_proj.cut.clone()), (Cut::Whole, Cut::Whole));
        match &w.layers[4].attn.k_conv {
            KvConv::Static { weight } => assert_eq!(weight.local_shape(), vec![256, 1, 4]),
            other => panic!("layer 4 is local: {other:?}"),
        }
        assert!(matches!(w.layers[5].norms, AttnNorms::Global { .. }) && matches!(w.layers[4].norms, AttnNorms::Local { .. }));
        assert_eq!(w.attn_res.attn_queries[4].shape, vec![3, 4608]);
        assert_eq!(w.attn_res.attn_queries[5].shape, vec![4608]);
        // vision on rank 0 only
        assert!(all[0].vision.is_some() && all[1..].iter().all(|w| w.vision.is_none()));
    }

    #[test]
    fn per_rank_bytes_match_the_fit() {
        let c = cfg();
        let w0 = bind(&c, inv(), full(0, 4)).unwrap();
        let w1 = bind(&c, inv(), full(1, 4)).unwrap();
        let experts: u64 =
            w0.layers.iter().flat_map(|l| &l.experts).map(|e| e.gate.bytes() + e.up.bytes() + e.down.bytes()).sum();
        // the memory-fit notes: routed experts 274.09 GiB / 4 = 68.52 GiB a rank
        assert_eq!(format!("{:.2}", experts as f64 / GIB), "68.52");
        let vision: u64 = w0.vision.as_ref().map(|_| w0.local_bytes() - w1.local_bytes()).unwrap();
        // the tower is the only difference between rank 0 and rank 1 (0.61 GiB)
        assert_eq!(format!("{:.2}", vision as f64 / GIB), "0.61");
        // rank 0 holds 74.53 GiB. FIT's 74.45 divides the whole drafter by four; the Markov head (the previous-token table and the
        // cell, 0.11 GiB) is whole on every rank here, since every rank runs the walk: three quarters of it is the difference.
        let m = &w0.drafter.markov;
        let markov: u64 = [&m.dflare_norm, &m.rnn_proj, &m.rnn_bias, &m.markov_w1, &m.hidden_out, &m.hidden_out_bias]
            .iter()
            .map(|t| t.local_bytes())
            .sum();
        assert_eq!(format!("{:.2}", w0.local_bytes() as f64 / GIB), "74.53");
        assert_eq!(format!("{:.2}", (w0.local_bytes() - markov * 3 / 4) as f64 / GIB), "74.45");
    }

    #[test]
    fn a_rank_staged_folder_binds_only_with_exactly_its_own_experts() {
        let c = cfg();
        let mut staged = inv().clone();
        staged.groups.retain(|g, _| {
            let e: usize = g.split(".experts.").nth(1).and_then(|r| r.split('.').next()).map_or(1, |e| e.parse().unwrap());
            e % 4 == 1
        });
        let w = bind(&c, &staged, RankSel { rank: 1, ranks: 4, staging: ExpertStaging::Owned }).unwrap();
        assert_eq!(w.layers[0].experts.len(), 96);
        // the same folder is not a full pack, nor rank 2's
        let e = bind(&c, &staged, full(1, 4)).unwrap_err();
        assert_eq!(
            e,
            BindError::Missing {
                path: "model.llm.layers.0.mlp.experts.0.gate_proj.trellis".into(),
                role: "an EXL3 routed expert projection"
            }
        );
        let e = bind(&c, &staged, RankSel { rank: 2, ranks: 4, staging: ExpertStaging::Owned }).unwrap_err();
        assert_eq!(e, BindError::Unexpected { path: "model.llm.layers.0.mlp.experts.1.gate_proj.trellis".into() });
        // and the full pack is refused under rank staging: other ranks' experts are present
        let e = bind(&c, inv(), RankSel { rank: 0, ranks: 4, staging: ExpertStaging::Owned }).unwrap_err();
        assert!(matches!(e, BindError::Unexpected { .. }), "{e}");
    }

    #[test]
    fn the_first_mismatch_is_named() {
        let c = cfg();
        let sel = full(0, 4);
        let mut t = inv().clone();
        t.plain.remove("model.llm.layers.17.attn.k_sconv.weight_proj");
        let e = bind(&c, &t, sel).unwrap_err();
        assert!(e.to_string().contains("`model.llm.layers.17.attn.k_sconv.weight_proj` is not in the pack"), "{e}");

        let mut t = inv().clone();
        t.plain.get_mut("model.llm.attn_res.output_query").unwrap().dtype = "BF16".into();
        assert_eq!(
            bind(&c, &t, sel).unwrap_err(),
            BindError::Dtype { path: "model.llm.attn_res.output_query".into(), want: Dtype::F32, got: "BF16".into() }
        );

        let mut t = inv().clone();
        t.plain.get_mut("model.llm.layers.3.attn.wr_du.weight").unwrap().shape = vec![1024, 4608];
        assert!(
            matches!(bind(&c, &t, sel).unwrap_err(), BindError::Shape { path, .. } if path == "model.llm.layers.3.attn.wr_du.weight")
        );

        let mut t = inv().clone();
        t.groups.get_mut("model.llm.layers.9.mlp.experts.200.up_proj").unwrap().bits = gb_exl3::Bits::from_twice(6).unwrap();
        assert_eq!(
            bind(&c, &t, sel).unwrap_err(),
            BindError::Trellis {
                path: "model.llm.layers.9.mlp.experts.200.up_proj.trellis".into(),
                want: (4608, 2304, 8),
                got: (4608, 2304, 6)
            }
        );

        let mut t = inv().clone();
        t.groups.get_mut("model.llm.layers.9.mlp.experts.201.down_proj").unwrap().codebook = Codebook::Mul1;
        assert!(matches!(bind(&c, &t, sel).unwrap_err(), BindError::Codebook { want: Codebook::Mcg, got: Codebook::Mul1, .. }));

        let mut t = inv().clone();
        t.groups.remove("model.llm.layers.2.mlp.experts.7.gate_proj").unwrap();
        t.refused.insert("model.llm.layers.2.mlp.experts.7.gate_proj".into(), "trellis shape".into());
        assert!(matches!(bind(&c, &t, sel).unwrap_err(), BindError::Refused { .. }));

        let mut t = inv().clone();
        let extra = t.plain["mask_embed"].clone();
        t.plain.insert("layers.5.input_layernorm.weight".into(), extra);
        assert_eq!(bind(&c, &t, sel).unwrap_err(), BindError::Unexpected { path: "layers.5.input_layernorm.weight".into() });

        // vision is claimed (and checked) on every rank, though only rank 0 loads it
        let mut t = inv().clone();
        t.plain.remove("model.visual.proj_out.weight");
        assert!(
            matches!(bind(&c, &t, full(3, 4)).unwrap_err(), BindError::Missing { path, .. } if path == "model.visual.proj_out.weight")
        );
    }

    #[test]
    fn layouts_that_do_not_split_are_refused() {
        let c = cfg();
        assert!(matches!(bind(&c, inv(), full(0, 3)).unwrap_err(), BindError::Config(m) if m.contains("over 3 ranks")));
        assert!(matches!(bind(&c, inv(), full(4, 4)).unwrap_err(), BindError::Config(m) if m.contains("rank 4 of a 4-rank")));
        // a single rank holds everything
        let w = bind(&c, inv(), full(0, 1)).unwrap();
        assert_eq!((w.layers[0].experts.len(), w.unembed.local_shape()), (384, vec![201_024, 4608]));
    }
}
