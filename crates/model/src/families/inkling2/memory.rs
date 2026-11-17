//! The Inkling 2 memory model of one tensor-parallel rank: what a token, a sequence slot and a step's rows cost, evaluated at the
//! serving settings. All integers, derived from the config and the rank layout, so the planner's page arithmetic and admission
//! cannot disagree (MiMo's pattern: page only what grows with the context, charge the fixed rings as per-slot state).
//!
//! Per rank of `R` (2 of 8 KV heads at TP4; the port spec section 6, the memory-fit notes in the lab notes):
//!
//! * **Paged KV** lives only on the 8 global layers: `8 x (K + V) x 2 KV heads x 128 x 2 B` = 8 KiB a token (32 KiB across the
//!   cluster), plus the drafter's one global layer (layer 2) when it drafts: 1 KiB a token. A 1,048,576-token lane is 9 GiB.
//!   Relative-position logits cache nothing (the bias is recomputed from the query's `r` and the distance).
//! * **Sliding rings** (per slot): the 40 local layers keep the last `window + draft tokens` = 1,031 positions (a verify window
//!   at `p..p+7` reaches back to `p - 1023`), 40.3 MiB; the drafter's 4 local layers keep `window + block` = 1,032, 4.0 MiB.
//!   Positions are absolute in the ring, so a rejected draft row is simply overwritten later: no K/V rollback is needed. The
//!   ring holds history only; a prefill chunk attends to its own rows from its step buffers and writes its last rows in.
//! * **Conv state** (per slot): every layer's four width-4 short convolutions keep their last 3 raw inputs — K and V at the
//!   rank's 256 channels each, and the replicated 4,608-wide attention and MoE outputs: `48 x 3 x (512 + 9,216) x 2 B` = 2.67 MiB.
//! * **Window records** (per row of a speculative window): the raw conv inputs of each row in every layer, so an accepted
//!   prefix re-derives the conv state: `48 x (512 + 9,216) x 2 B` = 912 KiB a row.
//! * **Drafter** (per slot, when it drafts): its local rings, plus the last committed row's 8 target features (the Markov
//!   head's `f_rnn` and the next step's context K/V are computed from them).
//! * **Vision** (rank 0 only): the tower's weights, one encode's buffers and one image's features at the largest image.

use super::config::Inkling2Config;
use crate::memory::MemoryOptions;
use gb_sched::{KvLayerClass, KvLayout, MemoryError, MemoryModel, MemoryProfile, StepShape, VisionMemory};

/// Tokens of a KV page (the paged cache every family shares).
pub const PAGE_TOKENS: u64 = 256;
/// What the engine holds back for workspaces allocated after the plan (cuBLASLt and EXL3 workspaces, graphs, the MoE and
/// attention partials not modelled per row): the memory-fit notes's "activations, graphs, scratch" line. Raised, never lowered, by the
/// modelled buffers.
pub const ACTIVATION_RESERVE: u64 = 6 << 30;
/// bf16.
const BF16: u64 = 2;
const F32: u64 = 4;

/// The rank a memory model is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tp {
    pub rank: usize,
    pub ranks: usize,
}

impl Tp {
    /// The layout this family serves: four ranks, one per DGX Spark (the weights do not fit fewer).
    pub const LEADER_OF_FOUR: Tp = Tp { rank: 0, ranks: 4 };
}

/// One position of one layer's K and V at the rank's KV heads, bf16.
fn kv_row_bytes(kv_heads: usize, head_dim: usize, ranks: usize) -> u64 {
    2 * (kv_heads / ranks) as u64 * head_dim as u64 * BF16
}

/// Positions a sliding layer's ring holds: the window plus the drafted rows a verify step appends.
pub fn ring_tokens(cfg: &Inkling2Config) -> u64 {
    (cfg.sliding_window + cfg.mtp.draft_tokens()) as u64
}

/// Positions a drafter sliding layer's ring holds: the window before the block plus the block.
pub fn draft_ring_tokens(cfg: &Inkling2Config) -> u64 {
    (cfg.mtp.window + cfg.mtp.block_size) as u64
}

/// Per-slot bytes of the 40 local layers' rings.
pub fn local_ring_bytes(cfg: &Inkling2Config, tp: Tp) -> u64 {
    cfg.local_layer_ids.len() as u64 * ring_tokens(cfg) * kv_row_bytes(cfg.kv_heads, cfg.head_dim, tp.ranks)
}

/// Per-slot bytes of the drafter's local rings.
pub fn draft_ring_bytes(cfg: &Inkling2Config, tp: Tp) -> u64 {
    let m = &cfg.mtp;
    m.local_layer_ids.len() as u64 * draft_ring_tokens(cfg) * kv_row_bytes(m.kv_heads, m.head_dim, tp.ranks)
}

/// One position of one layer's four conv inputs on this rank: K and V sharded, attention and MoE outputs replicated.
fn conv_row_bytes(cfg: &Inkling2Config, tp: Tp) -> u64 {
    let kv = 2 * (cfg.kv_heads / tp.ranks) as u64 * cfg.head_dim as u64;
    (kv + 2 * cfg.hidden as u64) * BF16
}

/// Per-slot bytes of every layer's conv history (the last `kernel - 1` raw inputs).
pub fn conv_state_bytes(cfg: &Inkling2Config, tp: Tp) -> u64 {
    cfg.layers as u64 * (cfg.sconv_kernel as u64 - 1) * conv_row_bytes(cfg, tp)
}

/// Per-row bytes a speculative window records so an accepted prefix re-derives the conv state.
pub fn conv_record_bytes_per_row(cfg: &Inkling2Config, tp: Tp) -> u64 {
    cfg.layers as u64 * conv_row_bytes(cfg, tp)
}

/// Bytes of the vision tower's weights, from the config (bf16).
pub fn vision_weight_bytes(cfg: &Inkling2Config) -> u64 {
    let v = &cfg.vision;
    let (w, m, ph) = (v.hidden as u64, v.mlp as u64, v.projection_hidden as u64);
    let embeddings = w * v.patch_features() as u64 + (v.posemb_grid * v.posemb_grid) as u64 * w + 2 * w + 2 * w;
    let layer = 4 * w + 2 * w + 4 * (w * w + w) + (m * w + m) + (w * m + w);
    let projector = ph * v.merged_width() as u64 + cfg.hidden as u64 * ph;
    (embeddings + v.layers as u64 * layer + projector) * BF16
}

/// The Inkling 2 memory model of one rank.
pub struct Inkling2Memory<'a> {
    pub cfg: &'a Inkling2Config,
    pub tp: Tp,
    pub opts: MemoryOptions,
}

impl MemoryModel for Inkling2Memory<'_> {
    fn family(&self) -> &str {
        "inkling2"
    }

    fn kv_layout(&self) -> KvLayout {
        let c = self.cfg;
        let r = self.tp.ranks;
        let mut layout = KvLayout::new().with(KvLayerClass {
            name: "gqa_global",
            ..KvLayerClass::gqa(c.global_layer_ids().len() as u64, (c.kv_heads / r) as u64, c.head_dim as u64, BF16)
        });
        if self.opts.mtp {
            let m = &c.mtp;
            layout = layout.with(KvLayerClass {
                name: "draft_gqa_global",
                ..KvLayerClass::gqa(m.global_layer_ids().len() as u64, (m.kv_heads / r) as u64, m.head_dim as u64, BF16)
            });
        }
        layout
    }

    /// Every layer carries fixed per-slot state (its conv history; the 40 local layers also their rings).
    fn recurrent_layers(&self) -> u64 {
        self.cfg.layers as u64
    }

    fn state_bytes_per_seq(&self) -> u64 {
        local_ring_bytes(self.cfg, self.tp) + conv_state_bytes(self.cfg, self.tp)
    }

    fn window_record_bytes_per_row(&self) -> u64 {
        conv_record_bytes_per_row(self.cfg, self.tp)
    }

    /// The step buffers of `rows` rows on this rank: the residual blocks and mixes on the replicated hidden stream, the rank's
    /// head slices, the two all-reduces' fp32 partials and peer slots, the router and the worst case of all 8 picks local, the
    /// rank's vocabulary slice of fp32 logits, and the drafter's tapped features. The engine's allocation test must equal it.
    fn scratch_bytes(&self, rows: u64) -> u64 {
        let c = self.cfg;
        let r = self.tp.ranks as u64;
        let (h, d) = (c.hidden as u64, c.head_dim as u64);
        let (hq, hkv) = (c.heads as u64 / r, c.kv_heads as u64 / r);
        let blocks = (c.layers / c.attn_res.block) as u64;
        let k = c.experts_per_tok as u64;
        let per_row = blocks * h * BF16 // completed AttnRes blocks
            + h * BF16 // the running partial block
            + h * F32 // the mix's fp32 accumulator
            + 3 * h * BF16 // up to three mix outputs (q, k, v inputs of a global layer)
            + (hq * d * 2 + hq * c.d_rel as u64 + hq + hkv * d * 2) * BF16 // q, gate, r, sink, k, v
            + 2 * hkv * c.sconv_kernel as u64 * BF16 // dynamic conv taps
            + hq * d * BF16 // attention output
            + 2 * (1 + r) * h * F32 // two all-reduces: own fp32 partial + one slot per rank
            + 2 * h * BF16 // the output convs
            + c.experts as u64 * F32 + k * (4 + 4) // router logits, picks and weights
            + 3 * k * c.moe_intermediate as u64 * BF16 // gate, up, activation of every pick
            + (c.vocab as u64 / r) * F32 // the rank's logits
            + if self.opts.mtp { c.mtp.target_layer_ids.len() as u64 * h * BF16 } else { 0 };
        per_row * rows
    }

    fn activation_reserve(&self) -> u64 {
        ACTIVATION_RESERVE
    }

    fn drafter_state_bytes_per_slot(&self) -> u64 {
        if !self.opts.mtp {
            return 0;
        }
        draft_ring_bytes(self.cfg, self.tp) + self.cfg.mtp.target_layer_ids.len() as u64 * self.cfg.hidden as u64 * BF16
    }

    fn vision(&self) -> Option<VisionMemory> {
        let o = self.opts.vision?;
        if self.tp.rank != 0 {
            return None; // the tower runs on rank 0 only; followers receive its feature rows
        }
        let v = &self.cfg.vision;
        let tokens = o.max_image_tokens as u64;
        // native patches of the largest image plus its CLS row, at the tower's width (residual, LN, q/k/v, attention, MLP)
        let native = (v.merge_size * v.merge_size) as u64 * tokens + 1;
        let w = v.hidden as u64;
        let per_native = (w * F32 + 6 * w * BF16 + v.mlp as u64 * BF16) + v.patch_features() as u64 * F32;
        let merge = tokens * (v.merged_width() + v.projection_hidden + self.cfg.hidden) as u64 * BF16;
        Some(VisionMemory {
            weight_bytes: Some(vision_weight_bytes(self.cfg)),
            encoder_scratch_bytes: native * per_native + merge,
            feature_bytes_per_image: tokens * self.cfg.hidden as u64 * BF16,
        })
    }
}

/// The profile of rank `tp` at serving settings.
pub fn memory_profile(cfg: &Inkling2Config, tp: Tp, opts: &MemoryOptions) -> Result<MemoryProfile, MemoryError> {
    cfg.check_ranks(tp.ranks).map_err(|e| MemoryError::Inconsistent(format!("inkling2: {e}")))?;
    if tp.rank >= tp.ranks {
        return Err(MemoryError::Inconsistent(format!("inkling2: rank {} of a {}-rank group", tp.rank, tp.ranks)));
    }
    let shape = StepShape {
        page_tokens: PAGE_TOKENS,
        window_rows: opts.window_rows as u64,
        scratch_rows: (opts.prefill_rows as u64).max(opts.window_rows as u64),
    };
    MemoryProfile::new(&Inkling2Memory { cfg, tp, opts: *opts }, shape)
}

#[cfg(test)]
mod tests {
    use super::super::config::tests::cfg;
    use super::*;

    const GIB: f64 = (1u64 << 30) as f64;
    const LANE: u64 = 1_048_576;

    fn opts(mtp: bool) -> MemoryOptions {
        MemoryOptions { mtp, max_context: LANE as usize, ..MemoryOptions::serving_defaults() }
    }

    #[test]
    fn kv_per_token_is_the_eight_global_layers_and_the_drafters_layer_two() {
        let c = cfg();
        let p = memory_profile(&c, Tp::LEADER_OF_FOUR, &opts(false)).unwrap();
        // 8 layers x (K + V) x 2 KV heads x 128 x 2 B
        assert_eq!(p.kv_bytes_per_token(), 8 * 2 * 2 * 128 * 2);
        assert_eq!(p.kv_bytes_per_token(), 8 << 10);
        let p = memory_profile(&c, Tp::LEADER_OF_FOUR, &opts(true)).unwrap();
        assert_eq!(p.kv_bytes_per_token(), 9 << 10, "FIT: 9 KiB a token a rank with the drafter");
        // the whole cluster: 36 KiB a token
        let one = memory_profile(&c, Tp { rank: 0, ranks: 1 }, &opts(true)).unwrap();
        assert_eq!(one.kv_bytes_per_token(), 36 << 10);
    }

    #[test]
    fn a_full_lane_is_the_fits_9_04_gib_a_rank() {
        let c = cfg();
        let tp = Tp::LEADER_OF_FOUR;
        let p = memory_profile(&c, tp, &opts(true)).unwrap();
        // the rings: 40 x 1,031 x 1 KiB and 4 x 1,032 x 1 KiB
        assert_eq!((ring_tokens(&c), draft_ring_tokens(&c)), (1031, 1032));
        assert_eq!(local_ring_bytes(&c, tp), 40 * 1031 * 1024);
        assert_eq!(draft_ring_bytes(&c, tp), 4 * 1032 * 1024);
        // the memory-fit notes's lane: 9 GiB of KV + the rings (0.04 GiB) = 9.04 GiB
        let lane = p.kv_bytes_per_token() * LANE + local_ring_bytes(&c, tp) + draft_ring_bytes(&c, tp);
        assert_eq!(p.kv_bytes_per_token() * LANE, 9 << 30);
        assert_eq!(format!("{:.2}", lane as f64 / GIB), "9.04");
        // with the conv history and the drafter's feature row on top, a lane stays under 9.05 GiB
        let slot = p.kv_bytes_per_token() * LANE + p.state_bytes_per_seq() + p.drafter_state_bytes_per_slot();
        assert!(slot as f64 / GIB < 9.05, "{}", slot as f64 / GIB);
        // the conv history: 48 x 3 x (512 + 9,216) x 2 B = 2.67 MiB a slot (the port spec 6)
        assert_eq!(conv_state_bytes(&c, tp), 48 * 3 * (512 + 9216) * 2);
        assert_eq!(p.state_bytes_per_seq(), local_ring_bytes(&c, tp) + 2_801_664);
        assert_eq!(p.drafter_state_bytes_per_slot(), draft_ring_bytes(&c, tp) + 8 * 4608 * 2);
        assert_eq!(p.recurrent_layers(), 48);
    }

    #[test]
    fn window_records_are_the_conv_inputs_of_every_row() {
        let c = cfg();
        let p = memory_profile(&c, Tp::LEADER_OF_FOUR, &opts(false)).unwrap();
        assert_eq!(p.window_record_bytes_per_row(), 48 * (512 + 9216) * 2);
        // no drafter state when the drafter is off
        assert_eq!(p.drafter_state_bytes_per_slot(), 0);
    }

    #[test]
    fn the_tower_is_priced_on_rank_zero_only() {
        let c = cfg();
        let v0 = memory_profile(&c, Tp::LEADER_OF_FOUR, &opts(false)).unwrap();
        let v1 = memory_profile(&c, Tp { rank: 1, ranks: 4 }, &opts(false)).unwrap();
        let tower = v0.vision().unwrap();
        // the memory-fit notes: the tower is 0.61 GiB
        assert_eq!(format!("{:.2}", tower.weight_bytes.unwrap() as f64 / GIB), "0.61");
        assert_eq!(tower.feature_bytes_per_image, 4096 * 4608 * 2);
        assert!(v1.vision().is_none());
        let text = MemoryOptions { vision: None, ..opts(false) };
        assert!(memory_profile(&c, Tp::LEADER_OF_FOUR, &text).unwrap().vision().is_none());
    }

    #[test]
    fn layouts_that_do_not_split_are_refused() {
        let c = cfg();
        assert!(memory_profile(&c, Tp { rank: 0, ranks: 3 }, &opts(false)).is_err());
        assert!(memory_profile(&c, Tp { rank: 4, ranks: 4 }, &opts(false)).is_err());
    }
}
