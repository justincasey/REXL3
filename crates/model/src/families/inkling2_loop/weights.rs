//! The resident weight bytes of a Mini pack, as a closed form of the config and the pack's bit widths.
//!
//! Every tensor the pack holds is one of three kinds, and its bytes follow from its shape:
//!
//! * a plain tensor: `elements x dtype size`;
//! * an EXL3 linear `in -> out` at `K` bits: the trellis `in x out x K / 8` bytes (an `I16` tensor of `[in/16, out/16, 16K]`), the fp16
//!   input scales `suh` (`2 x in`), the fp16 output scales `svh` (`2 x out`), the `I32` codebook marker (4), and a BF16 bias
//!   (`2 x out`) where the module has one;
//! * nothing else: the tensor names and shapes are [`super::bind`]'s claim list.
//!
//! The widths are not in the config: `quantization_config` names only the method, and each group's width is read from its trellis
//! ([`PackBits`], reported by the bind). With the widths of the shipped pack the closed form reproduces the memory-fit notes's component
//! table in the lab notes to the byte.

use super::config::Inkling2LoopConfig;
use std::collections::BTreeMap;

const BF16: u64 = 2;
const F32: u64 = 4;
const F16: u64 = 2;

/// The EXL3 widths of a pack, by tensor group.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackBits {
    /// Routed expert tensors (gate, up, down alike: all three are `hidden x inter`) by bit width: width -> tensor count.
    pub routed: BTreeMap<u8, u64>,
    /// The six attention linears of every layer.
    pub attention: u8,
    pub unembed: u8,
    /// The tower's block and projector linears.
    pub vision: u8,
    /// The drafter's linears.
    pub drafter: u8,
}

/// Bytes of an EXL3 linear `inp -> out` at `bits` per weight.
pub fn exl3_bytes(inp: u64, out: u64, bits: u8, bias: bool) -> u64 {
    inp * out * bits as u64 / 8 + F16 * inp + F16 * out + 4 + if bias { BF16 * out } else { 0 }
}

/// The weights of one pack by component (the rows of the memory-fit notes's component table).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WeightBytes {
    pub routed_experts: u64,
    /// The EXL3 attention linears and every small tensor under `attn.` plus the output convs.
    pub attention: u64,
    pub embedding: u64,
    pub unembed: u64,
    pub vision: u64,
    /// AttnRes queries, norms, routers, loop controllers and cross-pass queries.
    pub glue: u64,
    pub drafter: u64,
}

impl WeightBytes {
    pub fn total(&self) -> u64 {
        self.routed_experts + self.attention + self.embedding + self.unembed + self.vision + self.glue + self.drafter
    }
}

/// The weights of the pack the config describes, at the widths `bits`.
pub fn weight_bytes(c: &Inkling2LoopConfig, bits: &PackBits) -> WeightBytes {
    let (h, layers) = (c.hidden as u64, c.layers as u64);
    let (q, kv, r) = ((c.heads * c.head_dim) as u64, (c.kv_heads * c.head_dim) as u64, (c.heads * c.d_rel) as u64);
    let (heads, hd, d_rel, w) = (c.heads as u64, c.head_dim as u64, c.d_rel as u64, c.sconv_kernel as u64);
    let globals = c.global_layer_ids().len() as u64;
    let locals = layers - globals;
    let inter = c.moe_intermediate as u64;

    let routed_experts = bits.routed.iter().map(|(&k, &n)| n * exl3_bytes(h, inter, k, false)).sum();

    let k = bits.attention;
    let per_layer_linears = 2 * exl3_bytes(h, q, k, false) // wq_du, gate_attn
        + 2 * exl3_bytes(h, kv, k, false) // wk_dv, wv_dv
        + exl3_bytes(h, r, k, false) // wr_du
        + exl3_bytes(q, h, k, false); // wo_ud
                                      // attn_sink_proj [heads, h], q_l2_clip.scale [heads, d], rel_l2_clip.scale [heads, d_rel], rel_logits_proj.proj [d_rel, rel_extent]
    let per_layer_small = (heads * h + heads * hd + heads * d_rel + d_rel * c.rel_extent as u64) * BF16;
    // a sliding layer's static K and V convs [kv, 1, W]; a global layer's dynamic ones: static_w [W, kv] and weight_proj [kv_heads x W, h]
    let local_convs = 2 * kv * w * BF16;
    let global_convs = 2 * (w * kv + c.kv_heads as u64 * w * h) * BF16;
    // attn_sconv and mlp_sconv [h, 1, W]
    let out_convs = 2 * h * w * BF16;
    let attention = layers * (per_layer_linears + per_layer_small + out_convs) + locals * local_convs + globals * global_convs;

    let embedding = c.vocab as u64 * h * BF16;
    // the unembed is stored padded to a multiple of 128 rows (201,024 -> 201,088)
    let unembed = exl3_bytes(h, (c.vocab as u64).div_ceil(128) * 128, bits.unembed, false);

    let core = c.loop_cfg.core_layers() as u64;
    let rank = c.loop_cfg.gate_rank as u64;
    let queries = ((layers - 1 - globals) * h + globals * 3 * h + layers * h + h) * F32; // attn_queries, mlp_queries, output_query
    let norms = h * BF16 // embed_norm
        + locals * h * BF16 + globals * 3 * h * BF16 // attn_norm; q, k, v input norms
        + layers * h * BF16 // mlp_norm
        + h * BF16; // final norm
    let routers = layers * (c.experts as u64 * h * BF16 + c.experts as u64 * F32);
    // 4 controllers (attn, k, v, mlp) per core layer: down [rank, 2h], gain and forget [h, rank]
    let controllers = core * 4 * (rank * 2 * h + 2 * h * rank) * BF16;
    let cross_pass = 2 * (2 * core) * h * F32; // middle_cycle_cross_pass_queries and ..._kv_queries: [2 streams x core layers, h] each
    let glue = queries + norms + routers + controllers + cross_pass;

    let v = &c.vision;
    let (vw, vm, ph) = (v.hidden as u64, v.mlp as u64, v.projection_hidden as u64);
    let kb = bits.vision;
    let embeddings = vw * v.patch_features() as u64 * BF16 // patch_embedding
        + 2 * vw * BF16 // class_embedding, cls_position_embedding
        + (v.posemb_grid * v.posemb_grid) as u64 * vw * BF16 // position_embedding
        + 2 * vw * BF16; // ln_pre weight and bias
    let block = 2 * 2 * vw * BF16 // ln_1, ln_2: weight and bias
        + 2 * vw * BF16 // ls_1, ls_2 gamma
        + 4 * exl3_bytes(vw, vw, kb, true) // q, k, v, out
        + exl3_bytes(vw, vm, kb, true) // c_fc
        + exl3_bytes(vm, vw, kb, true); // c_proj
    let projector = exl3_bytes(v.merged_width() as u64, ph, kb, false) + exl3_bytes(ph, c.hidden as u64, kb, false);
    let vision = embeddings + v.layers as u64 * block + projector;

    let m = &c.mtp;
    let (dh, dq, dkv, dinter, dhd) = (
        m.hidden as u64,
        (m.heads * m.head_dim) as u64,
        (m.kv_heads * m.head_dim) as u64,
        m.intermediate as u64,
        m.head_dim as u64,
    );
    let kd = bits.drafter;
    let draft_layer = 3 * dh * BF16 // dflare_norm, input_layernorm, post_attention_layernorm
        + 3 * dhd * BF16 // q_norm, k_norm, k_norm_ctx
        + exl3_bytes(dh, dq, kd, false) // q_proj
        + 4 * exl3_bytes(dh, dkv, kd, false) // k_proj, v_proj, k_proj_ctx, v_proj_ctx
        + exl3_bytes(dq, dh, kd, false) // o_proj
        + 2 * exl3_bytes(dh, dinter, kd, false) // gate_proj, up_proj
        + exl3_bytes(dinter, dh, kd, false); // down_proj
    let mr = m.markov_rank as u64;
    let taps = m.target_layer_ids.len() as u64;
    let drafter = (m.layers as u64 + 1) * taps * BF16 // fuse_weight [layers + 1, taps]
        + m.layers as u64 * draft_layer
        + dh * BF16 // markov dflare_norm
        + exl3_bytes(mr, dh, kd, true) // hidden_out [h, rank] with bias
        + c.vocab as u64 * mr * BF16 // markov_w1
        + exl3_bytes(2 * mr + 2 * dh, 3 * mr, kd, true) // rnn_proj with bias
        + dh * BF16 // mask_embed
        + dh * BF16; // norm

    WeightBytes { routed_experts, attention, embedding, unembed, vision, glue, drafter }
}
