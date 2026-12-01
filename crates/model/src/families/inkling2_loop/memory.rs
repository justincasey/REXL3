//! The Inkling 2 Mini memory model of its one rank: what a token, a sequence slot and a step's rows cost, evaluated at the serving
//! settings. The Small's model (`families::inkling2::memory`) generalised to TP1: one device, no collectives, no vocabulary or head
//! sharding, and state keyed by **visit** (the 48 visits of [`super::schedule`]) where the Small keys it by layer. All integers,
//! derived from the config, so the planner's page arithmetic and admission cannot disagree.
//!
//! * **Paged KV** lives only on the 8 global visits, int8 with one power-of-two exponent byte per (token, KV head), K and V each:
//!   `8 x 2 x 8 x (128 + 1)` = 16,512 B a token (2,064 B a visit). The drafter's one global layer rides on the same pages in the same
//!   form: 2,064 B more, 18,576 B in all (the memory-fit notes in the lab notes).
//! * **Sliding rings** (per slot): the 40 sliding visits each keep the last `window + draft tokens` = 1,031 positions in bf16, K and V
//!   of 8 KV heads: 168,919,040 B (0.157 GiB). A verify window at `p..p+7` reaches back to `p - 1023`; positions are absolute in the
//!   ring, so a rejected draft row is overwritten later.
//! * **Conv state** (per slot): every visit's four width-4 short convolutions keep their last 3 raw inputs (K and V at the KV width,
//!   the hidden-wide attention and MoE outputs): 48 visits, 1,916,928 B.
//! * **Window records**: the raw conv inputs of a verify window's rows, from which `commit` advances the conv state by the rows kept.
//! * **The drafter** (when it drafts): per slot its two local layers' bf16 rings and `f_rnn`; its global layer on the pages (above).
//! * **Step buffers**: the buffers of [`step_items`], each named; what varies (graph captures, the first requests' pages) is [`UNPRICED`]
//!   and held by [`ACTIVATION_RESERVE`].
//! * **Weights** are not in the profile (the planner takes them from the pack): [`super::weights`] gives them per component.
//! * **Vision**: the tower's weights, one encode's buffers and one image's features at the largest image.

use super::config::Inkling2LoopConfig;
use super::dims::Dims;
use super::schedule::Schedule;
use crate::memory::MemoryOptions;
use gb_sched::{KvLayerClass, KvLayout, KvPlane, MemoryError, MemoryModel, MemoryProfile, StepShape, VisionMemory};

/// Tokens of a KV page (the paged cache every family shares).
pub const PAGE_TOKENS: u64 = 256;
/// What the engine holds back for what the boot does not fix: the variable part (CUDA graph captures and the pages the first requests
/// touch; the measured swing from ready to after the first requests is 1.5 GiB at the `max` profile and under 0.1 GiB at the others),
/// plus the driver's and cuBLAS's own context. Every fixed item is priced ([`step_items`], [`weight_allocation_padding`]), so this is
/// no longer a blanket over them: 2 GiB is the measured swing plus a margin. It is also the margin `--prefix-cache auto` leaves above
/// the engine's floor.
pub const ACTIVATION_RESERVE: u64 = 2 << 30;
/// Most rows one slot carries in a window: the anchor and the 7 drafts of a block (`mtp.draft_tokens() + 1`).
pub const SLOT_WINDOW_ROWS: usize = 8;
/// Candidates a row returns at most (the vocabulary top-k's limit).
pub const MAX_CANDIDATES: usize = 64;
/// Proposals one drafter call takes at most (the drafter's `max_reqs`); more streams run as further calls.
pub const DRAFT_MAX_REQS: usize = 4;
/// Bytes of the drafter's EXL3 workspace (the widest launch's input rotation over the commit's 512-row chunks, a block of
/// [`DRAFT_MAX_REQS`] requests and the Markov head): measured at boot (`bench/records/*-spec-exact`), because the workspace is a
/// function of the kernels' plans, not of the config.
pub const DRAFT_WORKSPACE_BYTES: u64 = 5_308_416;
/// Completed AttnRes blocks and partials a forward holds beyond the config's `layers / block` blocks: the running partial, the next
/// one, the prelude's partial every pass restarts from, and the message bank of the previous pass (one block and its final partial).
pub const RESIDUAL_EXTRA: u64 = 5;
const BF16: u64 = 2;
const F32: u64 = 4;

/// Bytes of one block of the experts' arena (`device::load` carves every expert trellis, scale stack and table from blocks of this
/// size instead of making one `cudaMalloc` of each: the driver rounds an allocation to 2 MiB, which held 6.4 GiB over the pack's 9,216
/// expert tensors). An arena leaves at most one block unused at its end.
pub const EXPERT_ARENA_BLOCK: usize = 64 << 20;

/// What the device holds for the weights beyond their bytes. Measured with the experts carved from the arena: the `weights_loaded` stage
/// took 13,699 MiB of the device against 13,879 MiB of loaded bytes (bootstrap, cache off, vision off, node-1, record `expert-arena`),
/// that is none; the figure priced is the arena's worst case, one unused block.
pub fn weight_allocation_padding(_cfg: &Inkling2LoopConfig, _bits: &super::weights::PackBits) -> u64 {
    EXPERT_ARENA_BLOCK as u64
}

/// Width bands a layer's experts split into at most (4 and 5 bit gate/up and down: layer 12 has three, `kernels-moe` record); the rank
/// allocates one decode scratch per band.
pub const MAX_BANDS: u64 = 3;

/// The device's allocation slack of the visit state (the pools' and rings' many allocations rounded to the granularity), measured at the
/// bootstrap profile: `visit_state_kv_pool_rings` took 17,569 MiB against 17,187 MiB of requested bytes (`VisitState::bytes_for`).
pub const VISIT_STATE_SLACK: u64 = 382 << 20;

/// Dense EXL3 workspaces (the main one and the two lanes'), the router and descriptor tables and the other small buffers the step
/// allocates, measured: the `lane_scratch`, `step_buffers`, `attention_and_controller_scratch` and `moe_scratch_...` stages together took
/// 2,267 MiB at the bootstrap profile against 2,219 MiB of the items listed here.
pub const SMALL_STEP_BUFFERS: u64 = 48 << 20;

/// Bytes the main dense EXL3 workspace grows by for the dense pipe at `rows` rows: three rotated inputs of the hidden width (q, gate and r share an
/// input) against the shipped workspace's widest single one (`wo`'s, at the attention output's `q_width`).
pub fn dense_pipe_extra_bytes(rows: u64, hidden: u64, q_width: u64) -> u64 {
    let one = |k: u64| gb_cuda::inkling2::dense_pipe::xf_bytes(rows as usize, k as usize) as u64;
    (3 * one(hidden)).max(one(q_width)) - one(q_width)
}

/// Buffers the plan does not price, and why: the CUDA graphs of the decode windows, which are captured as windows are first seen and move
/// the device's free memory by a few hundred MiB either way (measured: +275 MiB and -393 MiB at the first capture, and 1.5 GiB less
/// MemAvailable after the first requests at the `max` profile), and the pages the first requests touch: both are held by
/// [`ACTIVATION_RESERVE`], the variable part. The drafter's scratch is priced ([`draft_scratch_bytes`]).
pub const UNPRICED: &[&str] = &["CUDA graph capture workspaces and the pages the first requests touch (variable: held by the reserve)"];

/// Rounds up to a multiple of 8 elements (a 16-byte row boundary in bf16).
fn pad8(n: usize) -> u64 {
    (n.div_ceil(8) * 8) as u64
}

/// Positions a sliding visit's ring holds: the window plus the drafted rows a verify step appends.
pub fn ring_tokens(cfg: &Inkling2LoopConfig) -> u64 {
    (cfg.sliding_window + cfg.mtp.draft_tokens()) as u64
}

/// Positions a drafter sliding layer's ring holds: the window before the block plus the block.
pub fn draft_ring_tokens(cfg: &Inkling2LoopConfig) -> u64 {
    (cfg.mtp.window + cfg.mtp.block_size) as u64
}

/// Per-slot bytes of the 40 sliding visits' rings: K and V of every KV head, bf16.
pub fn ring_bytes(cfg: &Inkling2LoopConfig) -> u64 {
    let d = Dims::from_config(cfg);
    Schedule::new(cfg).ring_count() as u64 * ring_tokens(cfg) * d.kv_row as u64 * BF16
}

/// Per-slot bytes of the drafter's local rings.
pub fn draft_ring_bytes(cfg: &Inkling2LoopConfig) -> u64 {
    let m = &cfg.mtp;
    m.local_layer_ids.len() as u64 * draft_ring_tokens(cfg) * (2 * m.kv_heads * m.head_dim) as u64 * BF16
}

/// Per-slot bytes of the drafter: its rings and `f_rnn` (one hidden row).
pub fn draft_slot_bytes(cfg: &Inkling2LoopConfig) -> u64 {
    draft_ring_bytes(cfg) + cfg.mtp.hidden as u64 * BF16
}

/// Bytes of the drafter's fold of its Markov head into the target's unembed: `fold_w` `[201,088][256]` and `fold_b` `[201,088]`, bf16.
pub fn draft_fold_bytes(cfg: &Inkling2LoopConfig) -> u64 {
    (cfg.vocab.next_multiple_of(128) * (cfg.mtp.markov_rank + 1)) as u64 * BF16
}

/// Bytes of DraftSlim's proxy of the fold (always priced, also when `REXL3_INKLING2_LOOP_DRAFT_SLIM=0` leaves it unbuilt): the rank-16 table
/// `[201,088][16]` bf16 and the principal axes `[16][256]` f32.
pub fn draft_slim_bytes() -> u64 {
    use gb_cuda::inkling2::dspark::{mini as m, MARKOV_RANK};
    (m::VOCAB_COLS * m::SLIM_RANK * 2 + m::SLIM_RANK * MARKOV_RANK * 4) as u64
}

/// The drafter's resident weights: the pack's tensors ([`super::weights::weight_bytes`]), less the 4-byte codebook marker each of its
/// EXL3 groups carries on disk (nine linears a draft layer, `rnn_proj` and `hidden_out`), plus the mixing weights widened from bf16 to f32
/// (`alpha`, the softmax of `fuse_weight`), plus the fold ([`draft_fold_bytes`]) and its proxy ([`draft_slim_bytes`]).
pub fn draft_weight_bytes(cfg: &Inkling2LoopConfig, bits: &super::weights::PackBits) -> u64 {
    let m = &cfg.mtp;
    let groups = (m.layers * 9 + 2) as u64;
    let widened = ((m.layers + 1) * m.target_layer_ids.len()) as u64 * (F32 - BF16);
    super::weights::weight_bytes(cfg, bits).drafter - 4 * groups + widened + draft_fold_bytes(cfg) + draft_slim_bytes()
}

/// The drafter's scratch for [`DRAFT_MAX_REQS`] proposals at `max_context` (`gb_cuda::inkling2::dspark::mini::planned_bytes` less its state):
/// the commit's rows, a block's activations and attention partials, the base logits, the Markov step, and the EXL3 workspace.
pub fn draft_scratch_bytes(max_context: usize) -> u64 {
    use gb_cuda::inkling2::dspark::mini as m;
    m::scratch_fixed_bytes() + DRAFT_MAX_REQS as u64 * m::scratch_bytes_per_req(max_context) + DRAFT_WORKSPACE_BYTES
}

/// Per-slot bytes of every visit's conv history (the last `kernel - 1` raw inputs of the four streams).
pub fn conv_state_bytes(cfg: &Inkling2LoopConfig) -> u64 {
    let d = Dims::from_config(cfg);
    d.visits as u64 * d.conv_taps as u64 * (d.kv_row as u64 + 2 * d.hidden as u64) * BF16
}

/// Bytes of the trained DFlash2 draft's context a snapshot keeps: K and V of its five layers for the 2048 positions before the cut
/// ([`crate::draft::Draft::window_snapshot_bytes`]).
pub fn dflash_window_bytes() -> u64 {
    crate::draft::Draft::window_snapshot_bytes()
}

/// One prefix-cache snapshot of a slot: the rings, the conv state of all four streams and each attached drafter's state: the pack's own
/// drafter's rings and `f_rnn` (`dspark`), and the DFlash2 draft's context window (`dflash2`). The KV pages are shared by reference.
pub fn snapshot_bytes(cfg: &Inkling2LoopConfig, dspark: bool, dflash2: bool) -> u64 {
    ring_bytes(cfg)
        + conv_state_bytes(cfg)
        + if dspark { draft_slot_bytes(cfg) } else { 0 }
        + if dflash2 { dflash_window_bytes() } else { 0 }
}

/// The tokens one slot's block table addresses: the context in pages.
pub fn max_blocks(max_context: usize) -> usize {
    max_context.div_ceil(PAGE_TOKENS as usize)
}

/// The per-slot device buffers, by name: what the engine allocates for `slots` slots is `slots x` each of these.
pub fn slot_items(cfg: &Inkling2LoopConfig, opts: &MemoryOptions) -> Vec<(&'static str, u64)> {
    let d = Dims::from_config(cfg);
    let (v, h, taps) = (d.visits as u64, d.hidden as u64, d.conv_taps as u64);
    vec![
        ("rings", ring_bytes(cfg)),
        ("kv_conv_state", v * taps * d.kv_row as u64 * BF16),
        ("out_conv_state", v * 2 * taps * h * BF16),
        ("out_conv_records", v * 2 * SLOT_WINDOW_ROWS as u64 * h * BF16),
        ("block_table", max_blocks(opts.max_context) as u64 * 4),
    ]
}

/// The per-window-row device buffers, by name: the attention's raw K/V record of every visit and the per-row `keep` count.
pub fn window_record_items(cfg: &Inkling2LoopConfig) -> Vec<(&'static str, u64)> {
    let d = Dims::from_config(cfg);
    vec![("kv_records", d.visits as u64 * d.kv_row as u64 * BF16), ("keep", 4)]
}

/// The step's device buffers, by name, at the serving settings: a prefill chunk of `opts.prefill_rows` rows and a window of
/// `opts.window_rows` rows (`rows` below is the larger). What varies is [`UNPRICED`].
pub fn step_items(cfg: &Inkling2LoopConfig, opts: &MemoryOptions) -> Result<Vec<(&'static str, u64)>, MemoryError> {
    let d = Dims::from_config(cfg);
    let (p, w) = (opts.prefill_rows as u64, opts.window_rows as u64);
    let rows = p.max(w);
    let h = d.hidden as u64;
    let blocks = (cfg.layers / cfg.attn_res.block) as u64;
    let moe = d.moe_dims(cfg.route_scale);
    let err = |what: &str, e: gb_cuda::CudaError| MemoryError::Inconsistent(format!("inkling2_loop: {what}: {e}"));
    let moe_decode =
        gb_cuda::moe::MoeScratch::bytes_for(&moe, w.min(128) as usize).map_err(|e| err("the MoE decode scratch", e))? as u64 * MAX_BANDS;
    let moe_prefill =
        gb_cuda::moe_prefill::PrefillScratch::bytes_for(&moe, p as usize).map_err(|e| err("the MoE prefill scratch", e))?;
    let mut items = vec![
        ("ids", rows * 4),
        // the completed blocks, the running partial block, the next one, the prelude's partial and the message bank
        ("residual", (blocks + RESIDUAL_EXTRA) * rows * h * BF16),
        // the attention input mixes (q, k, v) and the MoE input mix; the final mix reuses the q one
        ("mix", 4 * rows * h * BF16),
        // a sliding visit's fused projection: q | gate | r | sink, then k and v
        ("qkv_proj", rows * (pad8(d.q_side_cols) + 2 * d.kv_width as u64) * BF16),
        // a global visit's k and v sides: k or v | dynamic conv taps
        ("k_proj", rows * pad8(d.kv_side_cols_global) * BF16),
        ("v_proj", rows * pad8(d.kv_side_cols_global) * BF16),
        ("attn_out", rows * d.q_width as u64 * BF16),
        ("prefill_kv_record", p * d.kv_row as u64 * BF16),
        // `wo` and the MoE are each rounded once to bf16 (no all-reduce at TP1)
        ("branch_out", rows * h * BF16),
        ("conv_out", rows * h * BF16),
        ("router", rows * d.experts as u64 * F32 + 2 * rows * d.topk as u64 * 4),
        ("moe_decode", moe_decode),
        ("moe_prefill", moe_prefill as u64),
        // the vocabulary tail of a window (and of a prefill's wanted rows, gathered): no vocabulary sharding
        ("h_rows", w * h * BF16),
        // the unembed writes the EXL3 columns (the vocabulary padded to 201,088), not the 201,024 rows of the table
        ("logits", w * gb_cuda::inkling2::vocab::EXL3_COLUMNS as u64 * F32),
        // the split top-k's per-block partials: `rows x blocks x k` (value, index) pairs
        ("topk_partials", gb_cuda::inkling2::vocab::split_part_bytes(w as usize, gb_cuda::inkling2::vocab::EXL3_COLUMNS, MAX_CANDIDATES) as u64),
        ("topk_out", 2 * w * MAX_CANDIDATES as u64 * 4),
        // the loop's AttnRes destinations (3) and message buffers (4), fp32, and the fp32 partial of a branch
        ("loop_dest", 3 * rows * h * F32),
        ("loop_msg", 4 * rows * h * F32),
        ("branch_partial", rows * h * F32),
        // the attention's partials and row plans: the split-K partials grow with the context
        ("attention_scratch", gb_cuda::inkling2_attn::Scratch::bytes_for_shape(
            gb_cuda::inkling2_attn::Shape::MINI,
            rows as usize,
            gb_cuda::inkling2_attn::Scratch::partials_for(w.min(128) as usize, opts.max_context),
        ) as u64),
        // the loop controllers' scratch at the widest step and the two side lanes' at a window
        ("controller_scratch", (gb_cuda::inkling2::loop_ctl::Scratch::bytes(rows as usize, d.hidden)
            + 2 * gb_cuda::inkling2::loop_ctl::Scratch::bytes(w as usize, d.hidden)) as u64),
        ("row_descriptors", rows * (8 + 16)),
        ("visit_state_slack", VISIT_STATE_SLACK),
        ("exl3_workspaces_and_small_buffers", SMALL_STEP_BUFFERS),
        // the dense pipe rotates the shared input of q, gate and r once for the three: the main EXL3 workspace holds three rotated inputs of the
        // chunk's rows instead of one (the widest single one is `wo`'s, in `SMALL_STEP_BUFFERS`); the pipe is priced whichever way its switch is set
        ("dense_pipe_rotated_inputs", dense_pipe_extra_bytes(p, h, d.q_width as u64)),
    ];
    if opts.mtp {
        // every row of the widest step leaves its target features for the drafter's commit
        items.push(("draft_taps", rows * d.draft_tap_row as u64 * BF16));
        items.push(("draft_scratch", draft_scratch_bytes(opts.max_context)));
    }
    Ok(items)
}

fn sum(items: &[(&'static str, u64)]) -> u64 {
    items.iter().map(|x| x.1).sum()
}

/// Bytes of EXL3 workspace the tower prices per tower row (on top of its listed buffers). Measured, not derived: the workspace of the
/// largest call is a function of the kernels' plans, and `Inkling2VisionTower::scratch_allocated()` of a loaded tower read 72.1 MiB at
/// 2,049 rows (8.7 KB of workspace a row; a lab record) and 568.5 MiB at 16,385 rows, the 4,096-token cap
/// (7.8 KB a row; a lab record). The priced figure is the larger, so the model covers both points.
pub const TOWER_WORKSPACE_BYTES_PER_ROW: u64 = 8_800;

/// The tower's scratch for one image of `max_tokens` tokens: the listed buffers of its 16,385 rows (patches padded to 1,216 columns,
/// the residual, the norm, q/k/v, attention, the MLP, one fp32 projection chunk) and the feature rows at the text width, then the
/// measured EXL3 workspace ([`TOWER_WORKSPACE_BYTES_PER_ROW`]).
pub fn tower_scratch_bytes(cfg: &Inkling2LoopConfig, max_tokens: usize) -> u64 {
    let d = Dims::from_config(cfg);
    let (w, m) = (d.vision_width as u64, cfg.vision.merge_size as u64);
    let rows = m * m * max_tokens as u64 + 1;
    // patches, per-row metadata (16 + 4 + 4), then hidden, normed, attn (3 w), qkv (3 w) and the MLP in bf16, the fp32 chunk
    let per_row = d.patch_k_pad as u64 * BF16 + 16 + 4 + 4 + (6 * w + d.vision_mlp as u64) * BF16 + w * F32;
    rows * (per_row + TOWER_WORKSPACE_BYTES_PER_ROW) + 4 + (rows / (m * m)) * d.out_hidden as u64 * BF16
}

/// Bytes of the vision tower's weights at its EXL3 width, from the config.
pub fn vision_weight_bytes(cfg: &Inkling2LoopConfig, bits: &super::weights::PackBits) -> u64 {
    super::weights::weight_bytes(cfg, bits).vision
}

/// The Inkling 2 Mini memory model of its rank.
pub struct Inkling2LoopMemory<'a> {
    pub cfg: &'a Inkling2LoopConfig,
    pub bits: &'a super::weights::PackBits,
    pub opts: MemoryOptions,
}

/// The int8 page planes of one global layer or visit at `kv_heads x head_dim`: values then one signed exponent a (token, head),
/// for K and again for V.
fn int8_planes(kv_heads: usize, head_dim: usize) -> Vec<KvPlane> {
    let (heads, d) = (kv_heads as u64, head_dim as u64);
    vec![
        KvPlane::per_token("k", heads * d, 1),
        KvPlane::per_token("k_exp", heads, 1),
        KvPlane::per_token("v", heads * d, 1),
        KvPlane::per_token("v_exp", heads, 1),
    ]
}

impl MemoryModel for Inkling2LoopMemory<'_> {
    fn family(&self) -> &str {
        "inkling2_loop"
    }

    fn kv_layout(&self) -> KvLayout {
        let c = self.cfg;
        let mut layout = KvLayout::new().with(KvLayerClass {
            name: "gqa_global_int8_visit",
            layers: Schedule::new(c).global_count() as u64,
            planes: int8_planes(c.kv_heads, c.head_dim),
        });
        if self.opts.mtp {
            let m = &c.mtp;
            layout = layout.with(KvLayerClass {
                name: "draft_gqa_global_int8",
                layers: m.global_layer_ids().len() as u64,
                planes: int8_planes(m.kv_heads, m.head_dim),
            });
        }
        layout
    }

    /// Every visit carries fixed per-slot state (its conv history; the sliding ones also their rings).
    fn recurrent_layers(&self) -> u64 {
        self.cfg.visits() as u64
    }

    fn state_bytes_per_seq(&self) -> u64 {
        sum(&slot_items(self.cfg, &self.opts))
    }

    fn window_record_bytes_per_row(&self) -> u64 {
        sum(&window_record_items(self.cfg))
    }

    /// The step buffers ([`step_items`]), whatever `rows` the planner asks at. Zero when the settings cannot be priced (the profile
    /// then refuses by name).
    fn scratch_bytes(&self, _rows: u64) -> u64 {
        step_items(self.cfg, &self.opts).map_or(0, |v| sum(&v))
    }

    /// The priced step buffers and a full window of per-row history, plus [`ACTIVATION_RESERVE`], the variable part: the planner holds
    /// back the larger of this and the modelled buffers, so the reserve is the buffers and the variable part, never less.
    fn activation_reserve(&self) -> u64 {
        step_items(self.cfg, &self.opts).map_or(0, |v| sum(&v))
            + self.opts.window_rows as u64 * sum(&window_record_items(self.cfg))
            + ACTIVATION_RESERVE
    }

    fn drafter_state_bytes_per_slot(&self) -> u64 {
        if self.opts.mtp {
            draft_slot_bytes(self.cfg)
        } else {
            0
        }
    }

    fn vision(&self) -> Option<VisionMemory> {
        let o = self.opts.vision?;
        let d = Dims::from_config(self.cfg);
        let tokens = o.max_image_tokens as u64;
        Some(VisionMemory {
            weight_bytes: Some(vision_weight_bytes(self.cfg, self.bits)),
            encoder_scratch_bytes: tower_scratch_bytes(self.cfg, o.max_image_tokens),
            feature_bytes_per_image: tokens * d.out_hidden as u64 * BF16,
        })
    }
}

/// The profile of the rank at serving settings.
pub fn memory_profile(
    cfg: &Inkling2LoopConfig,
    bits: &super::weights::PackBits,
    opts: &MemoryOptions,
) -> Result<MemoryProfile, MemoryError> {
    step_items(cfg, opts)?;
    let shape = StepShape {
        page_tokens: PAGE_TOKENS,
        window_rows: opts.window_rows as u64,
        scratch_rows: (opts.prefill_rows as u64).max(opts.window_rows as u64),
    };
    MemoryProfile::new(&Inkling2LoopMemory { cfg, bits, opts: *opts }, shape)
}

/// The bytes the plan holds for `slots` slots' state (the drafter's too), a window's records and the step buffers.
pub fn planned_buffer_bytes(cfg: &Inkling2LoopConfig, opts: &MemoryOptions, slots: usize) -> Result<u64, MemoryError> {
    let draft = if opts.mtp { draft_slot_bytes(cfg) } else { 0 };
    Ok(slots as u64 * (sum(&slot_items(cfg, opts)) + draft)
        + opts.window_rows as u64 * sum(&window_record_items(cfg))
        + sum(&step_items(cfg, opts)?))
}

#[cfg(test)]
mod tests {
    use super::super::config::tests::cfg;
    use super::super::weights::{weight_bytes, PackBits};
    use super::*;
    use std::collections::BTreeMap;

    const GIB: f64 = (1u64 << 30) as f64;
    const LANE: u64 = 1_048_576;

    /// The widths of the shipped pack: 7,944 routed tensors at 4 bits and 1,272 at 5 (the port spec A.3, from the census), 6-bit
    /// attention, unembed and vision, a 4-bit drafter.
    fn shipped_bits() -> PackBits {
        PackBits { routed: BTreeMap::from([(4, 7944), (5, 1272)]), attention: 6, unembed: 6, vision: 6, drafter: 4 }
    }

    fn opts(mtp: bool) -> MemoryOptions {
        MemoryOptions { mtp, max_context: LANE as usize, vision: None, ..MemoryOptions::serving_defaults() }
    }

    /// the memory-fit notes, "Pack": the weights are 15,032,344,840 B = 14.000 GiB, and its component table to three decimals.
    #[test]
    fn memory_weights_reproduce_the_fit_component_table() {
        let w = weight_bytes(&cfg(), &shipped_bits());
        assert_eq!(w.total(), 15_032_344_840);
        assert_eq!(format!("{:.3}", w.total() as f64 / GIB), "14.000");
        for (what, got, want) in [
            ("routed experts", w.routed_experts, "11.843"),
            ("attention", w.attention, "0.457"),
            ("embedding", w.embedding, "0.863"),
            ("unembed", w.unembed, "0.324"),
            ("vision tower", w.vision, "0.226"),
            ("loop controllers, routers, glue", w.glue, "0.067"),
            ("drafter", w.drafter, "0.220"),
        ] {
            assert_eq!(format!("{:.3}", got as f64 / GIB), want, "{what}");
        }
        // and within 0.1% of the memory-fit notes's total whatever the rounding
        assert!((w.total() as f64 / 15_032_344_840.0 - 1.0).abs() < 1e-3);
    }

    /// the memory-fit notes, "KV per token": int8 + one exponent byte per (token, KV head) is 16,512 B, 18,576 B with the drafter's plane.
    #[test]
    fn memory_kv_per_token_is_the_eight_global_visits_in_int8() {
        let c = cfg();
        let p = memory_profile(&c, &shipped_bits(), &opts(false)).unwrap();
        assert_eq!(p.kv_bytes_per_token(), 16_512);
        assert_eq!(p.kv_page_bytes(), 16_512 * 256);
        // the drafter's one global layer rides on the same pages in the same form
        let d = memory_profile(&c, &shipped_bits(), &opts(true)).unwrap();
        assert_eq!(d.kv_bytes_per_token(), 18_576);
        assert_eq!(d.kv_bytes_per_token() - p.kv_bytes_per_token(), 2_064);
        // the profiles of the memory-fit notes: a lane of 1,048,576 tokens is 18.14 GiB with the drafter; bootstrap 4 x 262,144 the same; long 2 x
        // 1,048,576 is 36.28; max 4 x 1,048,576 is 72.56, under the 73.1 GiB pool
        let gib = |tokens: u64| (tokens * d.kv_bytes_per_token()) as f64 / GIB;
        assert_eq!(format!("{:.2}", gib(LANE)), "18.14");
        assert_eq!(format!("{:.2}", gib(4 * 262_144)), "18.14");
        assert_eq!(format!("{:.2}", gib(2 * LANE)), "36.28");
        assert_eq!(format!("{:.2}", gib(4 * LANE)), "72.56");
        assert!(gib(4 * LANE) < 73.1);
    }

    /// the memory-fit notes, "KV per token": the sliding visits keep a fixed 1,031-position ring (0.157 GiB bf16); "KV budget": slot state of
    /// 4 slots is 0.63 GiB.
    #[test]
    fn memory_rings_are_1031_positions_a_sliding_visit() {
        let c = cfg();
        assert_eq!((ring_tokens(&c), draft_ring_tokens(&c)), (1031, 1032));
        // 40 sliding visits x 1,031 positions x (K + V) x 8 heads x 128 x 2 B
        assert_eq!(ring_bytes(&c), 40 * 1031 * 2 * 8 * 128 * 2);
        assert_eq!(ring_bytes(&c), 168_919_040);
        assert_eq!(format!("{:.3}", ring_bytes(&c) as f64 / GIB), "0.157");
        assert_eq!(format!("{:.2}", 4.0 * ring_bytes(&c) as f64 / GIB), "0.63");
        // the conv history: 48 visits x 3 x (K 1,024 + V 1,024 + attention 2,304 + MoE 2,304) x 2 B
        assert_eq!(conv_state_bytes(&c), 48 * 3 * (1024 + 1024 + 2304 + 2304) * 2);
        assert_eq!(conv_state_bytes(&c), 1_916_928);
        // the drafter's two local layers keep 1,032 positions; f_rnn is one hidden row
        assert_eq!(draft_ring_bytes(&c), 2 * 1032 * 2 * 8 * 128 * 2);
        assert_eq!(draft_slot_bytes(&c), 8_454_144 + 2304 * 2);
    }

    #[test]
    fn memory_profile_holds_one_recurrent_state_per_visit_and_no_collectives() {
        let c = cfg();
        let (o, off) = (opts(true), opts(false));
        let p = memory_profile(&c, &shipped_bits(), &off).unwrap();
        assert_eq!(p.recurrent_layers(), 48);
        let items = slot_items(&c, &off);
        let get = |n: &str| items.iter().find(|x| x.0 == n).unwrap().1;
        assert_eq!(get("kv_conv_state") + get("out_conv_state"), conv_state_bytes(&c));
        assert_eq!(get("out_conv_records"), 48 * 2 * 8 * 2304 * 2);
        assert_eq!(get("block_table"), 4096 * 4);
        assert_eq!(p.state_bytes_per_seq(), 168_919_040 + 1_916_928 + 48 * 2 * 8 * 2304 * 2 + 16_384);
        assert_eq!(p.window_record_bytes_per_row(), 48 * 2048 * 2 + 4);
        // the drafter adds its rings and f_rnn a slot
        let d = memory_profile(&c, &shipped_bits(), &o).unwrap();
        assert_eq!(d.drafter_state_bytes_per_slot(), draft_slot_bytes(&c));
        assert_eq!(snapshot_bytes(&c, true, false), snapshot_bytes(&c, false, false) + draft_slot_bytes(&c));
        // the trained DFlash2 draft adds its context window, alone or beside the pack's drafter
        assert_eq!(snapshot_bytes(&c, false, true), snapshot_bytes(&c, false, false) + dflash_window_bytes());
        assert_eq!(
            snapshot_bytes(&c, true, true),
            snapshot_bytes(&c, false, false) + draft_slot_bytes(&c) + dflash_window_bytes()
        );
        assert_eq!(dflash_window_bytes(), 5 * 2 * 2048 * 8 * 128 * 2);
        // no all-reduce: no staging or partial buffer, no vocabulary shard
        let step = step_items(&c, &off).unwrap();
        assert!(step.iter().all(|x| !x.0.contains("oneshot") && !x.0.contains("exchange") && x.0 != "partial"));
        let logits = step.iter().find(|x| x.0 == "logits").unwrap().1;
        // the unembed's output is 201,088 columns wide (EXL3_COLUMNS), which is what the rank allocates
        assert_eq!(logits, off.window_rows as u64 * 201_088 * 4);
        let parts = step.iter().find(|x| x.0 == "topk_partials").unwrap().1;
        // 64 rows x 98 blocks of 2,048 columns x 64 candidates x (f32 value + i32 index)
        assert_eq!(parts, 64 * 98 * 64 * 8);
    }

    #[test]
    fn memory_the_plan_prices_exactly_the_listed_buffers() {
        let c = cfg();
        let o = opts(true);
        let p = memory_profile(&c, &shipped_bits(), &o).unwrap();
        let step = sum(&step_items(&c, &o).unwrap());
        assert_eq!(p.scratch_bytes(), step);
        assert_eq!(p.state_bytes_per_slot(), sum(&slot_items(&c, &o)) + draft_slot_bytes(&c));
        assert_eq!(p.window_record_bytes(), o.window_rows as u64 * sum(&window_record_items(&c)));
        assert_eq!(
            planned_buffer_bytes(&c, &o, 4).unwrap(),
            4 * p.state_bytes_per_slot() + p.window_record_bytes() + p.scratch_bytes()
        );
        // every fixed item is priced, so the reserve is the priced buffers and a full window of history plus the variable part
        assert_eq!(p.engine_reserve_bytes(), step + p.window_record_bytes() + ACTIVATION_RESERVE);
        // the items are named: removing or renaming one is a change the test sees
        let names: Vec<&str> = step_items(&c, &o).unwrap().iter().map(|x| x.0).collect();
        assert_eq!(
            names,
            [
                "ids", "residual", "mix", "qkv_proj", "k_proj", "v_proj", "attn_out", "prefill_kv_record", "branch_out", "conv_out", "router",
                "moe_decode", "moe_prefill", "h_rows", "logits", "topk_partials", "topk_out", "loop_dest", "loop_msg", "branch_partial",
                "attention_scratch", "controller_scratch", "row_descriptors", "visit_state_slack", "exl3_workspaces_and_small_buffers",
                "dense_pipe_rotated_inputs", "draft_taps", "draft_scratch"
            ]
        );
        // the taps of the widest step: 4 features of 2,304 per row
        let taps = step_items(&c, &o).unwrap().iter().find(|x| x.0 == "draft_taps").unwrap().1;
        assert_eq!(taps, 4096 * 4 * 2304 * 2);
    }

    /// The drafter's bytes at the bootstrap plan (4 slots, 4,100 pages, a 262,144-token window, 4,096-row chunks) against what the engine
    /// allocated and logged at boot (`event=inkling2_loop_drafter_loaded`: `weight_bytes` and `state_and_scratch_bytes`).
    #[test]
    fn memory_the_drafter_is_priced_to_the_boot_log() {
        let c = cfg();
        let page = gb_cuda::inkling2::dspark::mini::MiniKv::page_bytes(gb_cuda::inkling2::dspark::PlaneFmt::Int8);
        assert_eq!(page, 528_384);
        let taps = 4096 * 4 * 2304 * 2;
        let state = 4 * draft_slot_bytes(&c) + 4100 * page + taps + draft_scratch_bytes(262_144);
        // 2,335,736,192 before the drafter's draft pick moved onto the split top-k: its candidate buffer is 784 bytes a request, the exchange
        // buffer's was 8 (4 requests: + 3,104 bytes; `state_and_taps_bytes` 216,461,696 -> 216,464,800 in the boot log)
        // DraftSlim: 2,335,739,296 before. The attention partial buffers at 262,144 positions shrink from 65 to 33 partials a request (the
        // global layer's group grows with the context: 12.6 MB at 4 requests) and the scratch adds the scan's scores, block bests, key and
        // counter (3.2 MB at 4 requests): -9,555,760 bytes
        assert_eq!(state, 2_326_183_536);
        // 339,917,888 before, plus the proxy of the fold: [201,088][16] bf16 and [16][256] f32 (6,451,200 bytes)
        assert_eq!(draft_weight_bytes(&c, &shipped_bits()), 346_369_088);
    }

    #[test]
    fn memory_the_tower_is_priced_at_its_six_bit_weights_and_the_text_width() {
        let c = cfg();
        let with = MemoryOptions { vision: Some(crate::memory::VisionOptions::SERVER_DEFAULT), ..opts(false) };
        let p = memory_profile(&c, &shipped_bits(), &with).unwrap();
        let tower = p.vision().unwrap();
        // the memory-fit notes: the vision tower is 0.226 GiB
        assert_eq!(format!("{:.3}", tower.weight_bytes.unwrap() as f64 / GIB), "0.226");
        assert_eq!(tower.feature_bytes_per_image, 4096 * 2304 * 2);
        // the scratch covers the measured points: 72.1 MiB at 2,049 rows (512 tokens) and 568.5 MiB at the 4,096-token cap, within 3 %
        let mib = |b: u64| b as f64 / 1048576.0;
        let (small, cap) = (mib(tower_scratch_bytes(&c, 512)), mib(tower.encoder_scratch_bytes));
        assert!((72.1..72.1 * 1.03).contains(&small), "{small}");
        assert!((568.5..568.5 * 1.03).contains(&cap), "{cap}");
        // the structural part is the tower's own formula (the Small's buffer list with the Mini's feature width)
        let rows = 4 * 4096 + 1;
        let own = gb_cuda::inkling2::vision::Inkling2VisionTower::scratch_bytes(rows) as u64 - 4096 * 4608 * 2 + 4096 * 2304 * 2;
        assert_eq!(tower.encoder_scratch_bytes, own + rows as u64 * TOWER_WORKSPACE_BYTES_PER_ROW);
        assert!(memory_profile(&c, &shipped_bits(), &opts(false)).unwrap().vision().is_none());
    }
}
