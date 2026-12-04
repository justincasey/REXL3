//! Mapping a pack's inventory onto the Mini's typed weights: [`bind`].
//!
//! One pure function, `(config, inventory) -> Result<Inkling2LoopWeights, BindError>`, that walks the config's recipe and claims, for
//! every slot, the one tensor (or EXL3 group) that may fill it, with the dtype and shape the config implies. Every tensor of the pack
//! is claimed exactly once — target, drafter and vision — so a successful bind proves the pack holds exactly what the config
//! describes. TP1: one device takes everything, so there are no slices.
//!
//! The contract is **first mismatch, named, no partial result** (as `deepseek_v41::bind` and the Small's bind):
//!
//! * a tensor the config implies that the pack lacks is [`BindError::Missing`], with the role it plays;
//! * a wrong header dtype or shape is [`BindError::Dtype`] / [`BindError::Shape`];
//! * an EXL3 group whose `(k, n)` is not the implied one is [`BindError::Trellis`]; one whose width is not a whole number of bits or
//!   whose codebook is `3inst` is [`BindError::Bits`] / [`BindError::Codebook`]; a group the scanner refused is
//!   [`BindError::Refused`] with the scanner's reason;
//! * a tensor in the pack that no slot claimed is [`BindError::Unexpected`].
//!
//! **Mixed K.** The pack's EXL3 widths are not in the config (`quantization_config` names only the method): each group's width and
//! codebook are the ones its own trellis and marker say. The bind accepts any whole width per group, so one MoE layer holds 4-bit and
//! 5-bit experts side by side, and one expert holds a 5-bit `down_proj` beside 4-bit `gate_proj` and `up_proj`. What it found is
//! reported as a [`KCensus`] (per group kind, per layer, and per expert class), and the weight model's widths come from
//! [`Inkling2LoopWeights::pack_bits`], per group, so a pack whose groups mix widths plans at those widths. Whether a kernel serves a given width or a given mix is the kernels' to say, not the bind's.
//!
//! | what | form |
//! |---|---|
//! | routed experts `gate_proj`, `up_proj` `[hidden -> inter]`, `down_proj` `[inter -> hidden]` | EXL3, any whole K per projection |
//! | attention `wq_du`, `gate_attn` `[hidden -> H.D]`, `wk_dv`, `wv_dv` `[hidden -> Hkv.D]`, `wr_du` `[hidden -> H.d_rel]`, `wo_ud` `[H.D -> hidden]` | EXL3 |
//! | `unembed` `[hidden -> vocab padded to 128]` | EXL3 |
//! | vision block linears (with a bf16 bias) and the two projector linears | EXL3 |
//! | drafter `q/k/v(_ctx)_proj`, `o_proj`, `gate/up/down_proj`, Markov `rnn_proj` and `hidden_out` (the last two with a bias) | EXL3 |
//! | embedding, norms, AttnRes queries, router, convs, sinks, clip scales, the loop controllers, the vision patch embedding | plain |

use super::config::Inkling2LoopConfig;
use super::inventory::{GroupInfo, PackInventory};
use super::weights::{AttnWidths, DrafterWidths, PackBits, VisionWidths};
use gb_exl3::Codebook;
use std::collections::{BTreeMap, BTreeSet};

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

/// One plain tensor as stored.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tensor {
    pub path: String,
    pub dtype: Dtype,
    pub shape: Vec<usize>,
}

impl Tensor {
    pub fn bytes(&self) -> u64 {
        self.shape.iter().product::<usize>() as u64 * self.dtype.bytes()
    }
}

/// One EXL3 linear `k -> n`: the group's prefix and what the scanner read from it (its width and codebook included).
#[derive(Clone, Debug, PartialEq)]
pub struct Linear {
    pub prefix: String,
    pub info: GroupInfo,
}

impl Linear {
    /// Bits per weight, a whole number (the trellis' last dimension over 16).
    pub fn bits(&self) -> u8 {
        self.info.bits.twice() / 2
    }
    /// The group's bytes (trellis, both scales, the marker and the bias when it has one).
    pub fn bytes(&self) -> u64 {
        let g = &self.info;
        g.trellis.bytes
            + g.in_scale.bytes
            + g.out_scale.bytes
            + g.marker.as_ref().map_or(0, |m| m.bytes)
            + g.bias.as_ref().map_or(0, |b| b.bytes)
    }
}

/// One routed expert: three projections, each with its own width.
#[derive(Clone, Debug, PartialEq)]
pub struct Expert {
    pub id: u32,
    pub gate: Linear,
    pub up: Linear,
    pub down: Linear,
}

impl Expert {
    /// The widths of `(gate_proj, up_proj, down_proj)`: the expert's class.
    pub fn class(&self) -> (u8, u8, u8) {
        (self.gate.bits(), self.up.bits(), self.down.bits())
    }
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

#[derive(Clone, Debug, PartialEq)]
pub struct Attention {
    pub wq: Linear,
    pub wr: Linear,
    pub gate: Linear,
    pub wk: Linear,
    pub wv: Linear,
    pub wo: Linear,
    pub sink: Tensor,
    pub q_scale: Tensor,
    pub r_scale: Tensor,
    pub rel_proj: Tensor,
    pub k_conv: KvConv,
    pub v_conv: KvConv,
}

/// One loop controller (a low-rank gated blend of the previous pass's message into one stream).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Controller {
    pub down: Tensor,
    pub gain: Tensor,
    pub forget: Tensor,
}

/// The four controllers of a looped layer, one per stream (`attn` is the query stream).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Controllers {
    pub attn: Controller,
    pub k: Controller,
    pub v: Controller,
    pub mlp: Controller,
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
    /// Every routed expert, ascending by id.
    pub experts: Vec<Expert>,
    /// `Some` on the looped core's layers only.
    pub controllers: Option<Controllers>,
}

/// The block attention residual's learned queries and the loop's cross-pass queries.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AttnRes {
    /// `attn_queries.N` feeds layer `N + 1` (layer 0 has none): `[3, hidden]` in front of a global layer, `[hidden]` otherwise.
    pub attn_queries: Vec<Tensor>,
    pub mlp_queries: Vec<Tensor>,
    pub output_query: Tensor,
    /// `[core layers x 2, hidden]`: the q and mlp streams of each looped layer.
    pub cross_pass_queries: Tensor,
    /// `[core layers x 2, hidden]`: the k and v streams.
    pub cross_pass_kv_queries: Tensor,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DraftLayer {
    pub index: usize,
    pub dflare_norm: Tensor,
    pub input_norm: Tensor,
    pub post_attention_norm: Tensor,
    pub q_proj: Linear,
    pub k_proj: Linear,
    pub v_proj: Linear,
    pub o_proj: Linear,
    pub q_norm: Tensor,
    pub k_norm: Tensor,
    pub k_proj_ctx: Linear,
    pub v_proj_ctx: Linear,
    pub k_norm_ctx: Tensor,
    pub gate_proj: Linear,
    pub up_proj: Linear,
    pub down_proj: Linear,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MarkovHead {
    pub dflare_norm: Tensor,
    /// The Markov cell `[state | previous token | hidden | f_rnn] -> [gate | candidate | out]`, with a bias.
    pub rnn_proj: Linear,
    pub markov_w1: Tensor,
    /// The latent's projection to the hidden width, with a bias.
    pub hidden_out: Linear,
}

/// The block drafter (`mtp.safetensors`).
#[derive(Clone, Debug, PartialEq)]
pub struct Drafter {
    pub fuse_weight: Tensor,
    pub mask_embed: Tensor,
    pub norm: Tensor,
    pub layers: Vec<DraftLayer>,
    pub markov: MarkovHead,
}

#[derive(Clone, Debug, PartialEq)]
pub struct VisionLayer {
    pub ln_1: (Tensor, Tensor),
    pub ln_2: (Tensor, Tensor),
    pub ls_1: Tensor,
    pub ls_2: Tensor,
    pub q: Linear,
    pub k: Linear,
    pub v: Linear,
    pub out: Linear,
    pub c_fc: Linear,
    pub c_proj: Linear,
}

/// The vision tower and its 2x2 merge projector.
#[derive(Clone, Debug, PartialEq)]
pub struct Vision {
    pub class_embedding: Tensor,
    pub cls_position_embedding: Tensor,
    pub patch_embedding: Tensor,
    pub position_embedding: Tensor,
    pub ln_pre: (Tensor, Tensor),
    pub layers: Vec<VisionLayer>,
    pub proj_in: Linear,
    pub proj_out: Linear,
}

/// The whole pack, bound.
#[derive(Clone, Debug, PartialEq)]
pub struct Inkling2LoopWeights {
    pub embed: Tensor,
    pub embed_norm: Tensor,
    pub attn_res: AttnRes,
    pub layers: Vec<Layer>,
    pub norm: Tensor,
    pub unembed: Linear,
    pub drafter: Drafter,
    pub vision: Vision,
}

/// Which EXL3 widths the pack carries, by group kind (width -> groups), and how its experts mix them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KCensus {
    /// Routed expert projections (gate, up and down counted alike).
    pub routed: BTreeMap<u8, u64>,
    pub attention: BTreeMap<u8, u64>,
    pub unembed: BTreeMap<u8, u64>,
    pub vision: BTreeMap<u8, u64>,
    pub drafter: BTreeMap<u8, u64>,
    /// Experts by `(gate, up, down)` widths.
    pub expert_classes: BTreeMap<(u8, u8, u8), u64>,
    /// Routed projections per layer by width: `routed_by_layer[l][k]`.
    pub routed_by_layer: Vec<BTreeMap<u8, u64>>,
    /// EXL3 groups by codebook marker name (`mul1`, `mcg`).
    pub codebooks: BTreeMap<&'static str, u64>,
}

impl KCensus {
    fn of(w: &Inkling2LoopWeights) -> Self {
        fn bump(m: &mut BTreeMap<u8, u64>, l: &Linear) {
            *m.entry(l.bits()).or_default() += 1;
        }
        let mut c = KCensus {
            routed: BTreeMap::new(),
            attention: BTreeMap::new(),
            unembed: BTreeMap::new(),
            vision: BTreeMap::new(),
            drafter: BTreeMap::new(),
            expert_classes: BTreeMap::new(),
            routed_by_layer: Vec::with_capacity(w.layers.len()),
            codebooks: BTreeMap::new(),
        };
        for layer in &w.layers {
            let mut here = BTreeMap::new();
            for e in &layer.experts {
                for l in [&e.gate, &e.up, &e.down] {
                    bump(&mut c.routed, l);
                    bump(&mut here, l);
                }
                *c.expert_classes.entry(e.class()).or_default() += 1;
            }
            c.routed_by_layer.push(here);
            let a = &layer.attn;
            for l in [&a.wq, &a.wr, &a.gate, &a.wk, &a.wv, &a.wo] {
                bump(&mut c.attention, l);
            }
        }
        bump(&mut c.unembed, &w.unembed);
        let v = &w.vision;
        for l in [&v.proj_in, &v.proj_out] {
            bump(&mut c.vision, l);
        }
        for l in &v.layers {
            for x in [&l.q, &l.k, &l.v, &l.out, &l.c_fc, &l.c_proj] {
                bump(&mut c.vision, x);
            }
        }
        let d = &w.drafter;
        for l in &d.layers {
            for x in
                [&l.q_proj, &l.k_proj, &l.v_proj, &l.o_proj, &l.k_proj_ctx, &l.v_proj_ctx, &l.gate_proj, &l.up_proj, &l.down_proj]
            {
                bump(&mut c.drafter, x);
            }
        }
        for x in [&d.markov.rnn_proj, &d.markov.hidden_out] {
            bump(&mut c.drafter, x);
        }
        for l in w.linears() {
            let name = l.info.codebook.name();
            *c.codebooks.entry(if name == Codebook::Mcg.name() { "mcg" } else { "mul1" }).or_default() += 1;
        }
        c
    }

    /// Mean bits per routed expert weight (every projection has the same element count).
    pub fn routed_mean_bits(&self) -> f64 {
        let n: u64 = self.routed.values().sum();
        if n == 0 {
            return 0.0;
        }
        self.routed.iter().map(|(&k, &c)| k as f64 * c as f64).sum::<f64>() / n as f64
    }
}

impl Inkling2LoopWeights {
    /// Every EXL3 linear of the pack.
    pub fn linears(&self) -> Vec<&Linear> {
        let mut v: Vec<&Linear> = vec![&self.unembed];
        for l in &self.layers {
            let a = &l.attn;
            v.extend([&a.wq, &a.wr, &a.gate, &a.wk, &a.wv, &a.wo]);
            for e in &l.experts {
                v.extend([&e.gate, &e.up, &e.down]);
            }
        }
        for l in &self.drafter.layers {
            v.extend([
                &l.q_proj,
                &l.k_proj,
                &l.v_proj,
                &l.o_proj,
                &l.k_proj_ctx,
                &l.v_proj_ctx,
                &l.gate_proj,
                &l.up_proj,
                &l.down_proj,
            ]);
        }
        v.extend([&self.drafter.markov.rnn_proj, &self.drafter.markov.hidden_out]);
        v.extend([&self.vision.proj_in, &self.vision.proj_out]);
        for l in &self.vision.layers {
            v.extend([&l.q, &l.k, &l.v, &l.out, &l.c_fc, &l.c_proj]);
        }
        v
    }

    /// Every plain tensor of the pack.
    pub fn tensors(&self) -> Vec<&Tensor> {
        let mut v = vec![&self.embed, &self.embed_norm, &self.norm, &self.attn_res.output_query];
        v.extend([&self.attn_res.cross_pass_queries, &self.attn_res.cross_pass_kv_queries]);
        v.extend(self.attn_res.attn_queries.iter().chain(&self.attn_res.mlp_queries));
        for l in &self.layers {
            match &l.norms {
                AttnNorms::Local { attn_norm } => v.push(attn_norm),
                AttnNorms::Global { q, k, v: vn } => v.extend([q, k, vn]),
            }
            let a = &l.attn;
            v.extend([&a.sink, &a.q_scale, &a.r_scale, &a.rel_proj]);
            for c in [&a.k_conv, &a.v_conv] {
                match c {
                    KvConv::Static { weight } => v.push(weight),
                    KvConv::Dynamic { static_w, weight_proj } => v.extend([static_w, weight_proj]),
                }
            }
            v.extend([&l.attn_sconv, &l.mlp_norm, &l.mlp_sconv, &l.router, &l.router_bias]);
            if let Some(c) = &l.controllers {
                for x in [&c.attn, &c.k, &c.v, &c.mlp] {
                    v.extend([&x.down, &x.gain, &x.forget]);
                }
            }
        }
        let d = &self.drafter;
        v.extend([&d.fuse_weight, &d.mask_embed, &d.norm]);
        for l in &d.layers {
            v.extend([&l.dflare_norm, &l.input_norm, &l.post_attention_norm, &l.q_norm, &l.k_norm, &l.k_norm_ctx]);
        }
        v.extend([&d.markov.dflare_norm, &d.markov.markov_w1]);
        let t = &self.vision;
        v.extend([&t.class_embedding, &t.cls_position_embedding, &t.patch_embedding, &t.position_embedding]);
        v.extend([&t.ln_pre.0, &t.ln_pre.1]);
        for l in &t.layers {
            for (a, b) in [&l.ln_1, &l.ln_2] {
                v.extend([a, b]);
            }
            v.extend([&l.ls_1, &l.ls_2]);
        }
        v
    }

    /// Bytes of the whole pack as bound: every plain tensor and every EXL3 group.
    pub fn bytes(&self) -> u64 {
        self.tensors().iter().map(|t| t.bytes()).sum::<u64>() + self.linears().iter().map(|l| l.bytes()).sum::<u64>()
    }

    /// The widths and codebooks this pack carries.
    pub fn census(&self) -> KCensus {
        KCensus::of(self)
    }

    /// The widths the weight model prices, per group: attention and the drafter layer by layer, the tower block by block, so a pack
    /// whose groups mix widths binds and plans at those widths.
    pub fn pack_bits(&self) -> PackBits {
        let mut routed = BTreeMap::new();
        for layer in &self.layers {
            for e in &layer.experts {
                for l in [&e.gate, &e.up, &e.down] {
                    *routed.entry(l.bits()).or_default() += 1;
                }
            }
        }
        let attention = self
            .layers
            .iter()
            .map(|l| {
                let a = &l.attn;
                AttnWidths { wq: a.wq.bits(), wr: a.wr.bits(), gate: a.gate.bits(), wk: a.wk.bits(), wv: a.wv.bits(), wo: a.wo.bits() }
            })
            .collect();
        let vision = VisionWidths {
            blocks: self
                .vision
                .layers
                .iter()
                .map(|l| [l.q.bits(), l.k.bits(), l.v.bits(), l.out.bits(), l.c_fc.bits(), l.c_proj.bits()])
                .collect(),
            proj_in: self.vision.proj_in.bits(),
            proj_out: self.vision.proj_out.bits(),
        };
        let drafter = DrafterWidths {
            layers: self
                .drafter
                .layers
                .iter()
                .map(|l| {
                    [
                        l.q_proj.bits(),
                        l.k_proj.bits(),
                        l.v_proj.bits(),
                        l.o_proj.bits(),
                        l.k_proj_ctx.bits(),
                        l.v_proj_ctx.bits(),
                        l.gate_proj.bits(),
                        l.up_proj.bits(),
                        l.down_proj.bits(),
                    ]
                })
                .collect(),
            rnn_proj: self.drafter.markov.rnn_proj.bits(),
            hidden_out: self.drafter.markov.hidden_out.bits(),
        };
        PackBits { routed, attention, unembed: self.unembed.bits(), vision, drafter }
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
    /// An EXL3 group whose `(k, n)` is not the implied one.
    Trellis {
        path: String,
        want: (usize, usize),
        got: (usize, usize),
    },
    /// An EXL3 group whose width is not a whole number of bits (`got`: bits doubled).
    Bits {
        path: String,
        got: u8,
    },
    /// An EXL3 group whose codebook the family does not run (`3inst`: no marker) or whose scales are not `suh`/`svh`.
    Codebook {
        path: String,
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
            BindError::Missing { path, role } => write!(f, "inkling2_loop: `{path}` is not in the pack ({role})"),
            BindError::Dtype { path, want, got } => write!(f, "inkling2_loop: `{path}`: expected {want}, found {got}"),
            BindError::Shape { path, want, got } => {
                write!(f, "inkling2_loop: `{path}`: expected shape {want:?}, found {got:?}")
            }
            BindError::Trellis { path, want, got } => {
                write!(f, "inkling2_loop: `{path}`: expected an EXL3 group {}x{}, found {}x{}", want.0, want.1, got.0, got.1)
            }
            BindError::Bits { path, got } => {
                write!(f, "inkling2_loop: `{path}`: a {} bpw EXL3 group is not a whole number of bits", *got as f32 / 2.0)
            }
            BindError::Codebook { path, got } => {
                write!(f, "inkling2_loop: `{path}`: the {} codebook (or a non-fp16 scale) is not run by this family", got.name())
            }
            BindError::Refused { path, why } => write!(f, "inkling2_loop: `{path}`: the scanner refused the group: {why}"),
            BindError::Unexpected { path } => write!(f, "inkling2_loop: `{path}` is in the pack and no slot takes it"),
            BindError::Config(m) => write!(f, "inkling2_loop: {m}"),
        }
    }
}

impl std::error::Error for BindError {}

struct Binder<'a> {
    inv: &'a PackInventory,
    claimed_plain: BTreeSet<&'a str>,
    claimed_groups: BTreeSet<&'a str>,
}

impl<'a> Binder<'a> {
    fn tensor(&mut self, path: &str, dtype: Dtype, shape: &[usize], role: &'static str) -> Result<Tensor, BindError> {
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
        Ok(Tensor { path: path.to_string(), dtype, shape: shape.to_vec() })
    }

    fn whole(&mut self, path: &str, shape: &[usize], role: &'static str) -> Result<Tensor, BindError> {
        self.tensor(path, Dtype::Bf16, shape, role)
    }

    /// An EXL3 group `k -> n` at whatever whole width its trellis says, fp16 `suh`/`svh` scales, a bf16 `[n]` bias exactly when
    /// `bias`.
    fn exl3(&mut self, prefix: &str, k: usize, n: usize, bias: bool, role: &'static str) -> Result<Linear, BindError> {
        if let Some(why) = self.inv.refused.get(prefix) {
            return Err(BindError::Refused { path: prefix.to_string(), why: why.clone() });
        }
        let path = format!("{prefix}.trellis");
        let Some((key, g)) = self.inv.groups.get_key_value(prefix) else {
            return Err(BindError::Missing { path, role });
        };
        self.claimed_groups.insert(key.as_str());
        if (g.k, g.n) != (k, n) {
            return Err(BindError::Trellis { path, want: (k, n), got: (g.k, g.n) });
        }
        if !g.bits.is_integer() {
            return Err(BindError::Bits { path, got: g.bits.twice() });
        }
        if g.codebook == Codebook::Inst3 || (g.in_scales, g.out_scales) != ("suh", "svh") {
            return Err(BindError::Codebook { path, got: g.codebook });
        }
        match (&g.bias, bias) {
            (Some(b), true) => {
                if b.dtype != Dtype::Bf16.name() {
                    return Err(BindError::Dtype { path: format!("{prefix}.bias"), want: Dtype::Bf16, got: b.dtype.clone() });
                }
            }
            (None, true) => return Err(BindError::Missing { path: format!("{prefix}.bias"), role: "an EXL3 linear's bias" }),
            (Some(_), false) => return Err(BindError::Unexpected { path: format!("{prefix}.bias") }),
            (None, false) => {}
        }
        Ok(Linear { prefix: prefix.to_string(), info: g.clone() })
    }

    fn attention(&mut self, cfg: &Inkling2LoopConfig, l: usize) -> Result<Attention, BindError> {
        let p = format!("model.llm.layers.{l}.attn.");
        let (h, d, hq, hkv, w) = (cfg.hidden, cfg.head_dim, cfg.heads, cfg.kv_heads, cfg.sconv_kernel);
        let conv = |b: &mut Self, which: &str| -> Result<KvConv, BindError> {
            if cfg.is_global(l) {
                Ok(KvConv::Dynamic {
                    static_w: b.whole(&format!("{p}{which}_sconv.static_w"), &[w, hkv * d], "a dynamic conv's static taps")?,
                    weight_proj: b.whole(
                        &format!("{p}{which}_sconv.weight_proj"),
                        &[hkv * w, h],
                        "a dynamic conv's tap projection",
                    )?,
                })
            } else {
                Ok(KvConv::Static {
                    weight: b.whole(&format!("{p}{which}_sconv.weight"), &[hkv * d, 1, w], "a static K/V conv")?,
                })
            }
        };
        Ok(Attention {
            wq: self.exl3(&format!("{p}wq_du"), h, hq * d, false, "the query projection")?,
            wr: self.exl3(&format!("{p}wr_du"), h, hq * cfg.d_rel, false, "the relative-position query projection")?,
            gate: self.exl3(&format!("{p}gate_attn"), h, hq * d, false, "the attention output gate")?,
            wk: self.exl3(&format!("{p}wk_dv"), h, hkv * d, false, "the key projection")?,
            wv: self.exl3(&format!("{p}wv_dv"), h, hkv * d, false, "the value projection")?,
            wo: self.exl3(&format!("{p}wo_ud"), hq * d, h, false, "the output projection")?,
            sink: self.whole(&format!("{p}attn_sink_proj.weight"), &[hq, h], "the input-conditioned sink")?,
            q_scale: self.whole(&format!("{p}q_l2_clip.scale"), &[hq, d], "the q clip scale")?,
            r_scale: self.whole(&format!("{p}rel_l2_clip.scale"), &[hq, cfg.d_rel], "the r clip scale")?,
            rel_proj: self.whole(
                &format!("{p}rel_logits_proj.proj"),
                &[cfg.d_rel, cfg.rel_extent],
                "the relative-logit table",
            )?,
            k_conv: conv(self, "k")?,
            v_conv: conv(self, "v")?,
        })
    }

    fn controllers(&mut self, cfg: &Inkling2LoopConfig, l: usize) -> Result<Controllers, BindError> {
        let (h, r) = (cfg.hidden, cfg.loop_cfg.gate_rank);
        let one = |b: &mut Self, stream: &str| -> Result<Controller, BindError> {
            let p = format!("model.llm.layers.{l}.controllers.{stream}.");
            Ok(Controller {
                down: b.whole(&format!("{p}down_weight"), &[r, 2 * h], "a loop controller's down projection")?,
                gain: b.whole(&format!("{p}gain_weight"), &[h, r], "a loop controller's gain")?,
                forget: b.whole(&format!("{p}forget_weight"), &[h, r], "a loop controller's forget gate")?,
            })
        };
        Ok(Controllers { attn: one(self, "attn")?, k: one(self, "k")?, v: one(self, "v")?, mlp: one(self, "mlp")? })
    }

    fn layer(&mut self, cfg: &Inkling2LoopConfig, l: usize) -> Result<Layer, BindError> {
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
        let attn = self.attention(cfg, l)?;
        let w = cfg.sconv_kernel;
        let attn_sconv = self.whole(&format!("{p}attn_sconv.weight"), &[h, 1, w], "the attention output conv")?;
        let mlp_norm = self.whole(&format!("{p}mlp_norm.weight"), &[h], "the MoE input norm")?;
        let mlp_sconv = self.whole(&format!("{p}mlp_sconv.weight"), &[h, 1, w], "the MoE output conv")?;
        let router = self.whole(&format!("{p}mlp.gate.weight"), &[cfg.experts, h], "the router")?;
        let router_bias = self.tensor(&format!("{p}mlp.gate.bias"), Dtype::F32, &[cfg.experts], "the router's selection bias")?;
        let i = cfg.moe_intermediate;
        let mut experts = Vec::with_capacity(cfg.experts);
        for e in 0..cfg.experts {
            let x = format!("{p}mlp.experts.{e}.");
            experts.push(Expert {
                id: e as u32,
                gate: self.exl3(&format!("{x}gate_proj"), h, i, false, "an EXL3 routed expert projection")?,
                up: self.exl3(&format!("{x}up_proj"), h, i, false, "an EXL3 routed expert projection")?,
                down: self.exl3(&format!("{x}down_proj"), i, h, false, "an EXL3 routed expert projection")?,
            });
        }
        let controllers = if cfg.is_looped(l) { Some(self.controllers(cfg, l)?) } else { None };
        Ok(Layer { index: l, norms, attn, attn_sconv, mlp_norm, mlp_sconv, router, router_bias, experts, controllers })
    }

    fn drafter(&mut self, cfg: &Inkling2LoopConfig) -> Result<Drafter, BindError> {
        let m = &cfg.mtp;
        let (h, d) = (m.hidden, m.head_dim);
        let taps = m.target_layer_ids.len();
        let (q, kv) = (m.heads * d, m.kv_heads * d);
        let mut layers = Vec::with_capacity(m.layers);
        for l in 0..m.layers {
            let p = format!("layers.{l}.");
            let a = format!("{p}self_attn.");
            layers.push(DraftLayer {
                index: l,
                dflare_norm: self.whole(&format!("{p}dflare_norm.weight"), &[h], "a draft layer's feature norm")?,
                input_norm: self.whole(&format!("{p}input_layernorm.weight"), &[h], "a draft layer's input norm")?,
                post_attention_norm: self.whole(&format!("{p}post_attention_layernorm.weight"), &[h], "a draft MLP norm")?,
                q_proj: self.exl3(&format!("{a}q_proj"), h, q, false, "a draft query projection")?,
                k_proj: self.exl3(&format!("{a}k_proj"), h, kv, false, "a draft key projection")?,
                v_proj: self.exl3(&format!("{a}v_proj"), h, kv, false, "a draft value projection")?,
                o_proj: self.exl3(&format!("{a}o_proj"), q, h, false, "a draft output projection")?,
                q_norm: self.whole(&format!("{a}q_norm.weight"), &[d], "a draft per-head query norm")?,
                k_norm: self.whole(&format!("{a}k_norm.weight"), &[d], "a draft per-head key norm")?,
                k_proj_ctx: self.exl3(&format!("{a}k_proj_ctx"), h, kv, false, "a draft context key projection")?,
                v_proj_ctx: self.exl3(&format!("{a}v_proj_ctx"), h, kv, false, "a draft context value projection")?,
                k_norm_ctx: self.whole(&format!("{a}k_norm_ctx.weight"), &[d], "a draft context key norm")?,
                gate_proj: self.exl3(&format!("{p}mlp.gate_proj"), h, m.intermediate, false, "a draft MLP gate")?,
                up_proj: self.exl3(&format!("{p}mlp.up_proj"), h, m.intermediate, false, "a draft MLP up projection")?,
                down_proj: self.exl3(&format!("{p}mlp.down_proj"), m.intermediate, h, false, "a draft MLP down projection")?,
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
                rnn_proj: self.exl3("markov_head.rnn_proj", rnn_in, 3 * r, true, "the Markov cell")?,
                markov_w1: self.whole("markov_head.markov_w1.weight", &[cfg.vocab, r], "the previous-token table")?,
                hidden_out: self.exl3("markov_head.hidden_out", r, h, true, "the latent's hidden projection")?,
            },
        })
    }

    fn vision(&mut self, cfg: &Inkling2LoopConfig) -> Result<Vision, BindError> {
        let v = &cfg.vision;
        let (w, p) = (v.hidden, "model.visual.backbone.");
        let norm = |b: &mut Self, name: &str| -> Result<(Tensor, Tensor), BindError> {
            Ok((
                b.whole(&format!("{name}.weight"), &[w], "a vision LayerNorm")?,
                b.whole(&format!("{name}.bias"), &[w], "a vision LayerNorm bias")?,
            ))
        };
        let class_embedding = self.whole(&format!("{p}embeddings.class_embedding"), &[w], "the CLS token")?;
        let cls_position_embedding = self.whole(&format!("{p}embeddings.cls_position_embedding"), &[w], "the CLS position")?;
        let patch_embedding =
            self.whole(&format!("{p}embeddings.patch_embedding.weight"), &[w, v.patch_features()], "the patch embedding")?;
        let position_embedding =
            self.whole(&format!("{p}embeddings.position_embedding"), &[v.posemb_grid * v.posemb_grid, w], "the position grid")?;
        let ln_pre = norm(self, &format!("{p}ln_pre"))?;
        let mut layers = Vec::with_capacity(v.layers);
        for l in 0..v.layers {
            let q = format!("{p}layers.{l}.");
            let lin = |b: &mut Self, name: &str, k: usize, n: usize| b.exl3(&format!("{q}{name}"), k, n, true, "a vision linear");
            layers.push(VisionLayer {
                ln_1: norm(self, &format!("{q}ln_1"))?,
                ln_2: norm(self, &format!("{q}ln_2"))?,
                ls_1: self.whole(&format!("{q}ls_1.gamma"), &[w], "a layer scale")?,
                ls_2: self.whole(&format!("{q}ls_2.gamma"), &[w], "a layer scale")?,
                q: lin(self, "self_attn.q_proj", w, w)?,
                k: lin(self, "self_attn.k_proj", w, w)?,
                v: lin(self, "self_attn.v_proj", w, w)?,
                out: lin(self, "self_attn.out_proj", w, w)?,
                c_fc: lin(self, "mlp.c_fc", w, v.mlp)?,
                c_proj: lin(self, "mlp.c_proj", v.mlp, w)?,
            });
        }
        Ok(Vision {
            class_embedding,
            cls_position_embedding,
            patch_embedding,
            position_embedding,
            ln_pre,
            layers,
            proj_in: self.exl3("model.visual.proj_in", v.merged_width(), v.projection_hidden, false, "the merge projector")?,
            proj_out: self.exl3(
                "model.visual.proj_out",
                v.projection_hidden,
                v.text_hidden,
                false,
                "the projector's output to the LM width",
            )?,
        })
    }
}

/// Bind the whole pack inventory `inv` onto the family's weights.
pub fn bind(cfg: &Inkling2LoopConfig, inv: &PackInventory) -> Result<Inkling2LoopWeights, BindError> {
    let mut b = Binder { inv, claimed_plain: BTreeSet::new(), claimed_groups: BTreeSet::new() };
    let h = cfg.hidden;
    let embed = b.whole("model.llm.embed.weight", &[cfg.vocab, h], "the token embedding")?;
    let embed_norm = b.whole("model.llm.embed_norm.weight", &[h], "the embedding norm")?;
    let mut attn_queries = Vec::with_capacity(cfg.layers - 1);
    for n in 0..cfg.layers - 1 {
        let shape: &[usize] = if cfg.attn_query_rows(n + 1) == 3 { &[3, h] } else { &[h] };
        let path = format!("model.llm.attn_res.attn_queries.{n}");
        attn_queries.push(b.tensor(&path, Dtype::F32, shape, "an attention-input residual query")?);
    }
    let mut mlp_queries = Vec::with_capacity(cfg.layers);
    for n in 0..cfg.layers {
        let path = format!("model.llm.attn_res.mlp_queries.{n}");
        mlp_queries.push(b.tensor(&path, Dtype::F32, &[h], "an MoE-input residual query")?);
    }
    let output_query = b.tensor("model.llm.attn_res.output_query", Dtype::F32, &[h], "the final residual query")?;
    let cross = [2 * cfg.loop_cfg.core_layers(), h];
    let cross_pass_queries =
        b.tensor("model.llm.middle_cycle_cross_pass_queries", Dtype::F32, &cross, "the loop's q and MoE stream queries")?;
    let cross_pass_kv_queries =
        b.tensor("model.llm.middle_cycle_cross_pass_kv_queries", Dtype::F32, &cross, "the loop's k and v stream queries")?;
    let mut layers = Vec::with_capacity(cfg.layers);
    for l in 0..cfg.layers {
        layers.push(b.layer(cfg, l)?);
    }
    let norm = b.whole("model.llm.norm.weight", &[h], "the final norm")?;
    // stored padded to a multiple of 128 rows
    let unembed = b.exl3("model.llm.unembed", h, cfg.vocab.div_ceil(128) * 128, false, "the unembedding")?;
    let drafter = b.drafter(cfg)?;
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
    Ok(Inkling2LoopWeights {
        embed,
        embed_norm,
        attn_res: AttnRes { attn_queries, mlp_queries, output_query, cross_pass_queries, cross_pass_kv_queries },
        layers,
        norm,
        unembed,
        drafter,
        vision,
    })
}

#[cfg(test)]
mod tests {
    use super::super::config::tests::MINI_CONFIG;
    use super::super::config::Inkling2LoopConfig;
    use super::super::inventory::{from_table, tests::TABLE};
    use super::*;
    use std::sync::LazyLock;

    static INV: LazyLock<PackInventory> = LazyLock::new(|| from_table(TABLE).unwrap());

    fn inv() -> &'static PackInventory {
        &INV
    }

    /// The real config edited to the fixture's shape (see `testdata/inkling2_loop/README.md`): 2 layers (layer 1 global and
    /// looped), 8 experts, 1 vision block, taps over the 4 visits.
    fn fixture_cfg() -> Inkling2LoopConfig {
        let mut v: serde_json::Value = serde_json::from_str(MINI_CONFIG).unwrap();
        let t = &mut v["text_config"];
        t["num_hidden_layers"] = serde_json::json!(2);
        t["local_layer_ids"] = serde_json::json!([0]);
        t["n_layers_per_attn_res_block"] = serde_json::json!(2);
        t["n_routed_experts"] = serde_json::json!(8);
        t["loop_config"]["core_start"] = serde_json::json!(1);
        t["loop_config"]["core_end"] = serde_json::json!(2);
        v["mtp_config"]["target_layer_ids"] = serde_json::json!([0, 1, 3, 4]);
        v["vision_config"]["num_hidden_layers"] = serde_json::json!(1);
        Inkling2LoopConfig::from_json(&v).unwrap()
    }

    fn counts<K: Ord + Copy>(pairs: &[(K, u64)]) -> BTreeMap<K, u64> {
        pairs.iter().copied().collect()
    }

    /// The expected census is what the fixture generator printed on the pinned census (testdata/inkling2_loop/README.md).
    #[test]
    fn bind_accepts_mixed_k_and_reports_the_k_census() {
        let c = fixture_cfg();
        let w = bind(&c, inv()).unwrap_or_else(|e| panic!("{e}"));
        let k = w.census();
        assert_eq!(k.routed, counts(&[(4, 39), (5, 9)]));
        assert_eq!(k.attention, counts(&[(6, 12)]));
        assert_eq!(k.unembed, counts(&[(6, 1)]));
        assert_eq!(k.vision, counts(&[(6, 8)]));
        assert_eq!(k.drafter, counts(&[(4, 29)]));
        // the experts: layer 0 is all 4-bit; layer 1 has three of each class (4,4,4), (4,4,5) and two (5,5,5)
        assert_eq!(k.expert_classes, counts(&[((4, 4, 4), 11), ((4, 4, 5), 3), ((5, 5, 5), 2)]));
        assert_eq!(k.routed_by_layer, vec![counts(&[(4, 24)]), counts(&[(4, 15), (5, 9)])]);
        // every group carries mul1 (none mcg)
        assert_eq!(k.codebooks, counts(&[("mul1", 39 + 9 + 12 + 1 + 8 + 29)]));
        // one MoE layer holds both widths side by side, and one expert holds both
        let layer1 = &w.layers[1];
        let widths: BTreeSet<u8> = layer1.experts.iter().flat_map(|e| [e.gate.bits(), e.up.bits(), e.down.bits()]).collect();
        assert_eq!(widths, BTreeSet::from([4, 5]));
        assert_eq!(layer1.experts[3].class(), (4, 4, 5));
        assert_eq!((layer1.experts[3].gate.bits(), layer1.experts[3].down.bits()), (4, 5));
        // mean routed width: (39 x 4 + 9 x 5) / 48
        assert!((k.routed_mean_bits() - (39.0 * 4.0 + 9.0 * 5.0) / 48.0).abs() < 1e-12);
        // the widths the weight model takes: the fixture's single widths, per group
        let bits = w.pack_bits();
        assert!(bits.attention.iter().all(|a| *a == AttnWidths::uniform(6)));
        assert_eq!(bits.unembed, 6);
        assert_eq!((bits.vision.proj_in, bits.vision.proj_out), (6, 6));
        assert!(bits.vision.blocks.iter().all(|b| *b == [6; 6]));
        assert_eq!((bits.drafter.rnn_proj, bits.drafter.hidden_out), (4, 4));
        assert!(bits.drafter.layers.iter().all(|l| *l == [4; 9]));
        assert_eq!(bits.routed, counts(&[(4, 39), (5, 9)]));
    }

    #[test]
    fn bind_claims_the_fixture_exactly_and_reads_dense_exl3_for_attention_unembed_and_vision() {
        let c = fixture_cfg();
        let w = bind(&c, inv()).unwrap();
        // every tensor of the table is claimed once: the bound bytes are the table's bytes
        let table: u64 = inv().plain.values().map(|t| t.bytes).sum::<u64>()
            + inv().groups.values().map(|g| g.trellis.bytes + g.in_scale.bytes + g.out_scale.bytes).sum::<u64>()
            + inv()
                .groups
                .values()
                .map(|g| g.marker.as_ref().map_or(0, |m| m.bytes) + g.bias.as_ref().map_or(0, |b| b.bytes))
                .sum::<u64>();
        assert_eq!(w.bytes(), table);
        // 12 attention + 48 expert + 1 unembed + 8 vision + 29 drafter groups
        assert_eq!(w.linears().len(), 12 + 48 + 1 + 8 + 29);
        // dense attention is EXL3 at the census shapes: wq 2304 -> 3072, wr 2304 -> 384, wo 3072 -> 2304
        let a = &w.layers[1].attn;
        assert_eq!((a.wq.info.k, a.wq.info.n, a.wq.bits()), (2304, 3072, 6));
        assert_eq!((a.wr.info.k, a.wr.info.n), (2304, 384));
        assert_eq!((a.wo.info.k, a.wo.info.n), (3072, 2304));
        assert_eq!((a.wk.info.n, a.wv.info.n, a.gate.info.n), (1024, 1024, 3072));
        // the unembed is 6-bit with its padded 201,088 rows; the embedding is a BF16 table
        assert_eq!((w.unembed.info.k, w.unembed.info.n, w.unembed.bits()), (2304, 201_088, 6));
        assert_eq!((w.embed.dtype, w.embed.shape.clone()), (Dtype::Bf16, vec![201_024, 2304]));
        // the vision tower's linears carry a bias; the projector's do not
        assert!(w.vision.layers[0].q.info.bias.is_some() && w.vision.proj_in.info.bias.is_none());
        assert_eq!((w.vision.proj_out.info.k, w.vision.proj_out.info.n), (4096, 2304));
        // the drafter is 4-bit EXL3 with its Markov cell and latent projection
        let m = &w.drafter.markov;
        assert_eq!(
            (m.rnn_proj.info.k, m.rnn_proj.info.n, m.rnn_proj.bits(), m.rnn_proj.info.bias.is_some()),
            (5120, 768, 4, true)
        );
        assert_eq!((m.hidden_out.info.k, m.hidden_out.info.n), (256, 2304));
        assert_eq!(w.drafter.layers.len(), 3);
        // sliding layer 0 has an attn_norm and static convs and no controllers; global looped layer 1 the reverse
        assert!(matches!(w.layers[0].norms, AttnNorms::Local { .. }) && w.layers[0].controllers.is_none());
        assert!(matches!(w.layers[1].norms, AttnNorms::Global { .. }) && w.layers[1].controllers.is_some());
        assert!(
            matches!(w.layers[0].attn.k_conv, KvConv::Static { .. }) && matches!(w.layers[1].attn.k_conv, KvConv::Dynamic { .. })
        );
        assert_eq!(w.attn_res.attn_queries[0].shape, vec![3, 2304]);
        assert_eq!(w.attn_res.cross_pass_queries.shape, vec![2, 2304]);
        let ctl = w.layers[1].controllers.as_ref().unwrap();
        assert_eq!((ctl.attn.down.shape.clone(), ctl.mlp.gain.shape.clone()), (vec![64, 4608], vec![2304, 64]));
    }

    /// Make one group's trellis say `bits` (the bind checks its `(k, n)`; the trellis' bytes follow the width).
    fn set_group_width(t: &mut PackInventory, prefix: &str, bits: u8) {
        let g = t.groups.get_mut(prefix).unwrap();
        g.bits = gb_exl3::Bits::from_twice(2 * bits).unwrap();
        let (a, b) = (g.k / 16, g.n / 16);
        g.trellis.shape = vec![a, b, 16 * bits as usize];
        g.trellis.bytes = (a * b * 16 * bits as usize * 2) as u64;
    }

    /// The closed-form weight model (`weights::weight_bytes`, which reproduces the memory-fit notes on the real pack) against the bytes the
    /// bind actually claims, component by component, and against the plan's text bytes: the device's own, the model less the tower and the
    /// drafter, less the codebook marker a group loses, plus the loader's f32 copies of two norms.
    fn assert_model_matches_claimed(c: &Inkling2LoopConfig, w: &Inkling2LoopWeights) -> super::super::weights::WeightBytes {
        use super::super::weights::weight_bytes;
        use super::super::engine::loaded_weight_bytes;
        let bits = w.pack_bits();
        let model = weight_bytes(c, &bits);
        let plain = |ts: &[&Tensor]| ts.iter().map(|t| t.bytes()).sum::<u64>();
        let lin = |ls: &[&Linear]| ls.iter().map(|l| l.bytes()).sum::<u64>();
        let (mut routed, mut attn, mut glue) = (0, 0, 0);
        for l in &w.layers {
            routed += l.experts.iter().map(|e| lin(&[&e.gate, &e.up, &e.down])).sum::<u64>();
            let a = &l.attn;
            attn += lin(&[&a.wq, &a.wr, &a.gate, &a.wk, &a.wv, &a.wo]) + plain(&[&a.sink, &a.q_scale, &a.r_scale, &a.rel_proj]);
            attn += plain(&[&l.attn_sconv, &l.mlp_sconv]);
            for conv in [&a.k_conv, &a.v_conv] {
                attn += match conv {
                    KvConv::Static { weight } => plain(&[weight]),
                    KvConv::Dynamic { static_w, weight_proj } => plain(&[static_w, weight_proj]),
                };
            }
            glue += plain(&[&l.mlp_norm, &l.router, &l.router_bias]);
            glue += match &l.norms {
                AttnNorms::Local { attn_norm } => plain(&[attn_norm]),
                AttnNorms::Global { q, k, v } => plain(&[q, k, v]),
            };
            if let Some(ctl) = &l.controllers {
                for x in [&ctl.attn, &ctl.k, &ctl.v, &ctl.mlp] {
                    glue += plain(&[&x.down, &x.gain, &x.forget]);
                }
            }
        }
        let r = &w.attn_res;
        glue += r.attn_queries.iter().chain(&r.mlp_queries).map(|t| t.bytes()).sum::<u64>();
        glue += plain(&[&r.output_query, &r.cross_pass_queries, &r.cross_pass_kv_queries, &w.embed_norm, &w.norm]);
        let v = &w.vision;
        let mut vision = plain(&[&v.class_embedding, &v.cls_position_embedding, &v.patch_embedding, &v.position_embedding]);
        vision += plain(&[&v.ln_pre.0, &v.ln_pre.1]) + lin(&[&v.proj_in, &v.proj_out]);
        for l in &v.layers {
            vision += plain(&[&l.ln_1.0, &l.ln_1.1, &l.ln_2.0, &l.ln_2.1, &l.ls_1, &l.ls_2])
                + lin(&[&l.q, &l.k, &l.v, &l.out, &l.c_fc, &l.c_proj]);
        }
        let d = &w.drafter;
        let mut drafter = plain(&[&d.fuse_weight, &d.mask_embed, &d.norm, &d.markov.dflare_norm, &d.markov.markov_w1]);
        drafter += lin(&[&d.markov.rnn_proj, &d.markov.hidden_out]);
        for l in &d.layers {
            drafter += plain(&[&l.dflare_norm, &l.input_norm, &l.post_attention_norm, &l.q_norm, &l.k_norm, &l.k_norm_ctx]);
            drafter += lin(&[
                &l.q_proj,
                &l.k_proj,
                &l.v_proj,
                &l.o_proj,
                &l.k_proj_ctx,
                &l.v_proj_ctx,
                &l.gate_proj,
                &l.up_proj,
                &l.down_proj,
            ]);
        }
        assert_eq!(model.routed_experts, routed, "routed experts");
        assert_eq!(model.attention, attn, "attention");
        assert_eq!(model.glue, glue, "glue");
        assert_eq!(model.vision, vision, "vision");
        assert_eq!(model.drafter, drafter, "drafter");
        assert_eq!((model.embedding, model.unembed), (w.embed.bytes(), w.unembed.bytes()));
        assert_eq!(model.total(), w.bytes());
        // the plan's text bytes: the device holds the pack's groups less their markers, plus the two f32 norm copies
        let groups = bits.routed.values().sum::<u64>() + c.layers as u64 * 6 + 1;
        let h = c.hidden as u64;
        assert_eq!(
            loaded_weight_bytes(c, &bits),
            w.bytes() - vision - drafter - 4 * groups + (h * 4 - h * 2) + h * 4,
            "the plan prices what the loader holds"
        );
        model
    }

    #[test]
    fn bind_claimed_bytes_equal_the_weight_model_component_by_component() {
        let c = fixture_cfg();
        assert_model_matches_claimed(&c, &bind(&c, inv()).unwrap());
    }

    /// A pack whose attention groups mix EXL3 widths (6 and 7) binds, and the model prices and plans every group at its own width.
    #[test]
    fn bind_accepts_a_mixed_attention_pack_and_prices_and_plans_each_group() {
        use super::super::weights::{exl3_bytes, weight_bytes};
        let c = fixture_cfg();
        let mut t = inv().clone();
        set_group_width(&mut t, "model.llm.layers.0.attn.wk_dv", 7);
        set_group_width(&mut t, "model.llm.layers.1.attn.gate_attn", 7);
        let w = bind(&c, &t).unwrap();
        let bits = w.pack_bits();
        assert_eq!((bits.attention[0].wk, bits.attention[1].gate), (7, 7));
        assert_eq!((bits.attention[0].wq, bits.attention[1].wq), (6, 6));
        assert!(bits.attention[1..].iter().all(|a| a.wo == 6));
        assert_eq!(w.census().attention, counts(&[(6, 10), (7, 2)]));
        // the model prices the pack to the byte, and the plan prices the loader's bytes
        let model = assert_model_matches_claimed(&c, &w);
        // the two 7-bit groups' delta against a uniform 6-bit pack, group by group
        let uniform = weight_bytes(&c, &PackBits::uniform(&c, bits.routed.clone(), 6, 6, 6, 4));
        let (h, q, kv) = (c.hidden as u64, (c.heads * c.head_dim) as u64, (c.kv_heads * c.head_dim) as u64);
        let delta = (exl3_bytes(h, kv, 7, false) - exl3_bytes(h, kv, 6, false))
            + (exl3_bytes(h, q, 7, false) - exl3_bytes(h, q, 6, false));
        assert_eq!(model.attention - uniform.attention, delta);
    }

    #[test]
    fn bind_the_first_mismatch_is_named() {
        let c = fixture_cfg();
        let mut t = inv().clone();
        t.plain.remove("model.llm.layers.1.controllers.v.gain_weight");
        let e = bind(&c, &t).unwrap_err();
        assert!(e.to_string().contains("`model.llm.layers.1.controllers.v.gain_weight` is not in the pack"), "{e}");

        let mut t = inv().clone();
        t.plain.get_mut("model.llm.attn_res.output_query").unwrap().dtype = "BF16".into();
        assert_eq!(
            bind(&c, &t).unwrap_err(),
            BindError::Dtype { path: "model.llm.attn_res.output_query".into(), want: Dtype::F32, got: "BF16".into() }
        );

        let mut t = inv().clone();
        t.plain.get_mut("model.llm.layers.1.attn.k_sconv.weight_proj").unwrap().shape = vec![16, 2304];
        assert!(
            matches!(bind(&c, &t).unwrap_err(), BindError::Shape { path, .. } if path == "model.llm.layers.1.attn.k_sconv.weight_proj")
        );

        // a group of the wrong shape is named with both shapes, whatever its width
        let mut t = inv().clone();
        t.groups.get_mut("model.llm.layers.0.attn.wr_du").unwrap().n = 512;
        assert_eq!(
            bind(&c, &t).unwrap_err(),
            BindError::Trellis { path: "model.llm.layers.0.attn.wr_du.trellis".into(), want: (2304, 384), got: (2304, 512) }
        );

        // a fractional width is refused where whole bits are required; a whole one of any value is accepted
        let mut t = inv().clone();
        t.groups.get_mut("model.llm.layers.0.mlp.experts.2.up_proj").unwrap().bits = gb_exl3::Bits::from_twice(5).unwrap();
        assert_eq!(
            bind(&c, &t).unwrap_err(),
            BindError::Bits { path: "model.llm.layers.0.mlp.experts.2.up_proj.trellis".into(), got: 5 }
        );
        let mut t = inv().clone();
        t.groups.get_mut("model.llm.layers.0.mlp.experts.2.up_proj").unwrap().bits = gb_exl3::Bits::from_twice(6).unwrap();
        let k = bind(&c, &t).unwrap().census();
        assert_eq!((k.expert_classes[&(4, 3, 4)], k.routed[&3]), (1, 1));

        let mut t = inv().clone();
        t.groups.get_mut("model.llm.layers.1.attn.wk_dv").unwrap().codebook = Codebook::Inst3;
        assert!(matches!(bind(&c, &t).unwrap_err(), BindError::Codebook { got: Codebook::Inst3, .. }));

        let mut t = inv().clone();
        t.groups.remove("model.llm.layers.0.mlp.experts.7.gate_proj").unwrap();
        t.refused.insert("model.llm.layers.0.mlp.experts.7.gate_proj".into(), "trellis shape".into());
        assert!(matches!(bind(&c, &t).unwrap_err(), BindError::Refused { .. }));

        let mut t = inv().clone();
        let extra = t.plain["mask_embed"].clone();
        t.plain.insert("layers.5.input_layernorm.weight".into(), extra);
        assert_eq!(bind(&c, &t).unwrap_err(), BindError::Unexpected { path: "layers.5.input_layernorm.weight".into() });

        // a vision linear without its bias, and a projector linear with one
        let mut t = inv().clone();
        t.groups.get_mut("model.visual.backbone.layers.0.mlp.c_fc").unwrap().bias = None;
        assert!(
            matches!(bind(&c, &t).unwrap_err(), BindError::Missing { path, .. } if path == "model.visual.backbone.layers.0.mlp.c_fc.bias")
        );
        let mut t = inv().clone();
        t.groups.get_mut("model.visual.proj_in").unwrap().bias =
            inv().groups["model.visual.backbone.layers.0.mlp.c_fc"].bias.clone();
        assert!(matches!(bind(&c, &t).unwrap_err(), BindError::Unexpected { path } if path == "model.visual.proj_in.bias"));

        // the drafter is claimed and checked like the target
        let mut t = inv().clone();
        t.groups.remove("markov_head.rnn_proj").unwrap();
        assert!(matches!(bind(&c, &t).unwrap_err(), BindError::Missing { path, .. } if path == "markov_head.rnn_proj.trellis"));
    }

    #[test]
    fn bind_refuses_a_config_the_pack_does_not_match() {
        // the real 24-layer config against the 2-layer fixture: the first missing tensor is named
        let real = Inkling2LoopConfig::from_json(&serde_json::from_str(MINI_CONFIG).unwrap()).unwrap();
        let e = bind(&real, inv()).unwrap_err();
        assert!(matches!(&e, BindError::Shape { .. } | BindError::Missing { .. }), "{e}");
    }

    #[test]
    fn bind_a_mixed_width_attention_group_is_claimed_at_its_own_width() {
        let c = fixture_cfg();
        let mut t = inv().clone();
        set_group_width(&mut t, "model.llm.layers.0.attn.wq_du", 4);
        let w = bind(&c, &t).unwrap();
        assert_eq!(w.census().attention, counts(&[(4, 1), (6, 11)]));
        assert_eq!(w.pack_bits().attention[0].wq, 4);
        assert_model_matches_claimed(&c, &w);
    }
}
