//! The Inkling 2 memory model of one tensor-parallel rank: what a token, a sequence slot and a step's rows cost, evaluated at the
//! serving settings. All integers, derived from the config and the rank layout, so the planner's page arithmetic and admission
//! cannot disagree (MiMo's pattern: page only what grows with the context, charge the fixed rings as per-slot state).
//!
//! **Plan == allocation.** Every device buffer the engine allocates for its slots and its steps is named here, with its bytes
//! ([`slot_items`], [`step_items`], [`window_record_items`]); the engine allocates exactly these sizes by name (`model::Bufs`) and
//! refuses to boot when the sum of what it holds differs from the sum the plan priced. The memory model's figures are the sums of
//! the same lists, so the test `the_plan_prices_exactly_the_listed_buffers` holds the three together.
//!
//! Per rank of `R` (2 of 8 KV heads at TP4; docs/PORT-SPEC.md section 6, docs/FIT.md in the recipe):
//!
//! * **Paged KV** lives only on the 8 global layers, int8 with a power-of-two exponent per (token, KV head) (the Nemotron page,
//!   `gb_cuda::inkling2_attn::kv8`): `8 x (K + V) x 2 KV heads x (128 + 1) B` = 4,128 B a token (516 a layer), 4.03 GiB for a
//!   1,048,576-token lane. Relative-position logits cache nothing (the bias is recomputed from the query's `r` and the distance).
//!   The DSpark drafter's global layer (draft layer 2, when it drafts: `MemoryOptions::mtp`) rides on the same pages, int8 with an
//!   exponent per (token, KV head) too (`gb_cuda::inkling2::dspark::PlaneFmt::Int8`): 516 B a token more, 4,644 B in all.
//! * **Sliding rings** (per slot): the 40 local layers keep the last `window + draft tokens` = 1,031 positions (a verify window
//!   at `p..p+7` reaches back to `p - 1023`), 40.3 MiB. Positions are absolute in the ring, so a rejected draft row is simply
//!   overwritten later: no K/V rollback is needed.
//! * **Conv state** (per slot): every layer's four width-4 short convolutions keep their last 3 raw inputs: K and V at the rank's
//!   256 channels each, and the replicated 4,608-wide attention and MoE outputs: `48 x 3 x (512 + 9,216) x 2 B` = 2.67 MiB.
//! * **Window records**: the raw conv inputs of a verify window's rows, from which `commit` advances the conv state by the rows
//!   kept. The attention's K/V record is per window row (`48 x 512 x 2 B` = 48 KiB a row); the output convs record per slot
//!   (`48 x 2 x 8 rows x 4,608 x 2 B` = 6.75 MiB a slot: a slot's window is at most an anchor and 7 drafts).
//! * **The drafter** (when it drafts): per slot its local layers' bf16 rings, `f_rnn` and one proposal's scratch ([`draft_slot_bytes`]);
//!   the scratch it shares across slots and the taps of the widest step (`[rows][8][4,608]` bf16: the partial block entering target
//!   layers 5, 11, …, 41 and the final norm's output, what a commit mixes) in [`step_items`]; layer 2 on the pages (above).
//! * **Step buffers**: the residual blocks, mixes, projections, attention and MoE scratch, the all-reduce partial and the one-shot
//!   collective's staging, the vocabulary tail ([`step_items`]).
//! * **Prefix-cache snapshots** (per snapshot slot, [`snapshot_bytes`]): a slot's rings, its conv state of all four streams and
//!   the drafter's rings and `f_rnn`; the snapshot's pages are the pool's, shared by reference.
//! * **Vision** (rank 0 only): the tower's weights, one encode's buffers and one image's features at the largest image.

use super::config::Inkling2Config;
use crate::memory::MemoryOptions;
use gb_cuda::inkling2::dspark::{self, DraftKv, Geometry, PlaneFmt};
use gb_cuda::inkling2::moe::dims as moe_dims;
use gb_cuda::inkling2_attn::{self as attn, kv8};
use gb_sched::{KvLayerClass, KvLayout, KvPlane, MemoryError, MemoryModel, MemoryProfile, StepShape, VisionMemory};

/// Tokens of a KV page (the paged cache every family shares).
pub const PAGE_TOKENS: u64 = 256;
/// What the engine holds back for allocations made after the plan that are not listed here (NCCL's own buffers and connections,
/// the CUDA context's growth): docs/FIT.md's "activations, graphs, scratch" line. Raised, never lowered, by the listed buffers.
pub const ACTIVATION_RESERVE: u64 = 6 << 30;
/// Most rows one slot carries in a window: the anchor and the 7 drafts of a DSpark block (`mtp.draft_tokens() + 1`; the copy
/// drafter offers at most 7 too). The output convs' records hold this many rows a slot.
pub const SLOT_WINDOW_ROWS: usize = 8;
/// Rows a decode-sized attention call may carry in partial mode at the full context (`inkling2_attn::Mode::Partial`): 4 lanes of a
/// verify window of 2 rows or 8 single-row lanes. A call with more partials than this folds its chunks itself (same bits).
pub const PARTIAL_ROWS: usize = 8;
/// Candidates a row returns at most (the vocabulary top-k's limit).
pub const MAX_CANDIDATES: usize = 64;
/// Columns of the q-side projection output: `q [1536] | gate [1536] | r [192] | sink [12]`, 3,276, then 4 padding columns so that what follows is on
/// a 16-byte boundary (`QB_LD`).
pub const QB_COLS: usize = 3276;
pub const QB_LD: usize = 3280;
/// Columns of the k- and v-side projection outputs: `k [256] | dyn taps [8]` (the taps on global layers only).
pub const KB_LD: usize = 264;
/// A local layer's fused projection: the q-side columns up to `QB_LD`, then `k [256]` and `v [256]` (`REXL3_INKLING2_FUSE_KV`). The q buffer of every
/// layer has this row stride (a global layer fills the first `QB_COLS` columns of it and keeps k and v in their own buffers).
pub const QKV_COLS: usize = QB_LD + 2 * 256;
pub const QKV_LD: usize = QKV_COLS;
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

/// One position of one layer's K and V at the rank's KV heads in a bf16 ring.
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

/// The format of the drafter's layer-2 plane on the target's pages: int8, so four 1M lanes fit beside the target's own int8 pages
/// (bf16 would add 1 KiB a token a rank; the plane's format changes acceptance only, never a committed byte).
pub const DRAFT_PLANE: PlaneFmt = PlaneFmt::Int8;

/// The drafter's slice at this rank (the kernels split it over 1, 2, 4 or 8 ranks).
pub fn draft_geo(tp: Tp) -> Result<Geometry, MemoryError> {
    Geometry::new(tp.rank, tp.ranks).map_err(|e| MemoryError::Inconsistent(format!("inkling2 drafter: {e}")))
}

/// Per-slot bytes of the drafter: its rings and `f_rnn` ([`DraftKv::slot_bytes`]) and one proposal's scratch (a drafter takes one
/// proposal a slot a call). What `dspark::Drafter::new` allocates for `slots` slots is `slots x` this, plus [`draft_shared_bytes`]
/// and the layer-2 plane on the pages.
pub fn draft_slot_bytes(tp: Tp, max_context: usize) -> Result<u64, MemoryError> {
    let g = draft_geo(tp)?;
    Ok(DraftKv::slot_bytes(g) + dspark::scratch_bytes_per_req(g, max_context))
}

/// The drafter's scratch that does not grow with the slots (a commit's mixes and K/V rows).
pub fn draft_shared_bytes(tp: Tp) -> Result<u64, MemoryError> {
    Ok(dspark::scratch_fixed_bytes(draft_geo(tp)?))
}

/// Bytes one page of the target's pool adds for the drafter's layer 2.
pub fn draft_page_bytes(tp: Tp) -> Result<u64, MemoryError> {
    Ok(DraftKv::page_bytes(draft_geo(tp)?, DRAFT_PLANE))
}

/// One prefix-cache snapshot slot of a sequence slot: the 40 local layers' rings, the conv state of the K and V streams and of the
/// attention and MoE outputs, and (drafting) the drafter's rings and `f_rnn`. The KV pages (the drafter's layer 2 among them) are
/// shared by reference, the partial last page copied at restore.
pub fn snapshot_bytes(cfg: &Inkling2Config, tp: Tp, mtp: bool) -> Result<u64, MemoryError> {
    let draft = if mtp { dspark::Drafter::slot_snapshot_bytes(draft_geo(tp)?) as u64 } else { 0 };
    Ok(local_ring_bytes(cfg, tp) + conv_state_bytes(cfg, tp) + draft)
}

/// The rank's K and V channels (`2 x KV heads / R x head_dim`).
fn kv_channels(cfg: &Inkling2Config, tp: Tp) -> u64 {
    2 * (cfg.kv_heads / tp.ranks) as u64 * cfg.head_dim as u64
}

/// Per-slot bytes of every layer's conv history (the last `kernel - 1` raw inputs of the four streams).
pub fn conv_state_bytes(cfg: &Inkling2Config, tp: Tp) -> u64 {
    cfg.layers as u64 * (cfg.sconv_kernel as u64 - 1) * (kv_channels(cfg, tp) + 2 * cfg.hidden as u64) * BF16
}

/// Bytes of one int8 KV page of one global layer, K and V (`kv8::PAGE_BYTES` each at the rank's 2 KV heads).
pub fn kv8_page_bytes_per_layer(cfg: &Inkling2Config, tp: Tp) -> u64 {
    let heads = (cfg.kv_heads / tp.ranks) as u64;
    2 * PAGE_TOKENS * heads * (cfg.head_dim as u64 + 1)
}

/// The tokens one slot's block table addresses: the context in pages.
pub fn max_blocks(max_context: usize) -> usize {
    max_context.div_ceil(PAGE_TOKENS as usize)
}

/// The per-slot device buffers, by name: what `model::Bufs` allocates for `slots` slots is `slots x` each of these.
pub fn slot_items(cfg: &Inkling2Config, tp: Tp, opts: &MemoryOptions) -> Vec<(&'static str, u64)> {
    let l = cfg.layers as u64;
    let (kv, h) = (kv_channels(cfg, tp), cfg.hidden as u64);
    let taps = cfg.sconv_kernel as u64 - 1;
    vec![
        ("rings", local_ring_bytes(cfg, tp)),
        ("kv_conv_state", l * taps * kv * BF16),
        ("out_conv_state", l * 2 * taps * h * BF16),
        ("out_conv_records", l * 2 * SLOT_WINDOW_ROWS as u64 * h * BF16),
        ("block_table", max_blocks(opts.max_context) as u64 * 4),
    ]
}

/// The per-window-row device buffers, by name: the attention's raw K/V record of every layer (`[layers][window rows][kv]` bf16) and
/// the per-row `keep` count `commit` uploads.
pub fn window_record_items(cfg: &Inkling2Config, tp: Tp) -> Vec<(&'static str, u64)> {
    vec![("kv_records", cfg.layers as u64 * kv_channels(cfg, tp) * BF16), ("keep", 4)]
}

/// Attention partials of a decode-sized call at the full context ([`PARTIAL_ROWS`] rows).
pub fn partial_cap(opts: &MemoryOptions) -> usize {
    attn::Scratch::partials_for(PARTIAL_ROWS, opts.max_context)
}

/// The step's device buffers, by name, at the serving settings: a prefill chunk of `opts.prefill_rows` rows and a window of
/// `opts.window_rows` rows (`rows` below is the larger, the rows any buffer both use must hold).
pub fn step_items(cfg: &Inkling2Config, tp: Tp, opts: &MemoryOptions) -> Result<Vec<(&'static str, u64)>, MemoryError> {
    let (p, w) = (opts.prefill_rows as u64, opts.window_rows as u64);
    let rows = p.max(w);
    let h = cfg.hidden as u64;
    let r = tp.ranks as u64;
    let q_cols = (cfg.heads as u64 / r) * cfg.head_dim as u64;
    let kv = kv_channels(cfg, tp);
    let blocks = (cfg.layers / cfg.attn_res.block) as u64;
    let vocab_shard = cfg.vocab as u64 / r;
    let dims = moe_dims();
    let err = |what: &str, e: gb_cuda::CudaError| MemoryError::Inconsistent(format!("inkling2: {what}: {e}"));
    let moe_decode =
        gb_cuda::moe::MoeScratch::bytes_for(&dims, w.min(128) as usize).map_err(|e| err("the MoE decode scratch", e))?;
    let moe_prefill =
        gb_cuda::moe_prefill::PrefillScratch::bytes_for(&dims, p as usize).map_err(|e| err("the MoE prefill scratch", e))?;
    let oneshot = gb_cuda::nccl::NcclComm::oneshot_staging_bytes(tp.ranks, (rows * h * F32) as usize) as u64;
    let mut items = vec![
        ("ids", rows * 4),
        // the completed blocks, the running partial block and the next one
        ("residual", (blocks + 2) * rows * h * BF16),
        // the attention input mixes (q, k, v) and the MoE input mix; the final mix reuses the q one
        ("mix", 4 * rows * h * BF16),
        ("q_proj", rows * QKV_LD as u64 * BF16),
        ("k_proj", rows * KB_LD as u64 * BF16),
        ("v_proj", rows * KB_LD as u64 * BF16),
        ("attn_out", rows * q_cols * BF16),
        ("attn_scratch", attn::Scratch::bytes_for(rows as usize, partial_cap(opts)) as u64),
        ("attn_rows", rows * 8 + attn::Rows::plan_bytes(rows as usize) as u64),
        // the second lane's row plan (a prefill chunk run as two lanes, `Inkling2Rank::forward_lanes`)
        ("attn_rows_lane", rows * 8 + attn::Rows::plan_bytes(rows as usize) as u64),
        ("prefill_kv_record", p * kv * BF16),
        ("partial", rows * h * F32),
        ("conv_out", rows * h * BF16),
        ("conv_desc", rows * 8 + rows * 16),
        ("router", rows * dims.experts as u64 * F32 + 2 * rows * dims.topk as u64 * 4),
        ("moe_decode", moe_decode as u64),
        ("moe_prefill", moe_prefill as u64),
        ("moe_own", gb_cuda::moe_owned::OwnScratch::bytes_for(&dims, rows as usize) as u64),
        ("oneshot_staging", oneshot),
        // the vocabulary tail of a window (and of a prefill's wanted rows, gathered)
        ("h_rows", w * h * BF16),
        ("logits", w * vocab_shard * F32),
        ("topk_exchange", gb_cuda::inkling2::vocab::exch_bytes(tp.ranks, w as usize, MAX_CANDIDATES) as u64),
        ("topk_out", 2 * w * MAX_CANDIDATES as u64 * 4),
    ];
    let dequant: usize = dequant_slot_bytes(cfg, tp).iter().sum();
    if dequant > 0 {
        items.push(("int8_dequant_cache", dequant as u64));
    }
    if opts.mtp {
        // every row of the widest step leaves its 8 target features for the drafter's commit
        items.push(("draft_taps", rows * dspark::TAP_ROW as u64 * BF16));
        items.push(("draft_scratch", draft_shared_bytes(tp)?));
    }
    Ok(items)
}

/// The slots of the dequantized-weight cache (`gb_cuda::inkling2::linear::DequantCache`), in bytes: the fused q/k/v matrix and the output projection
/// as bf16, each 0 when that group is served in bf16 (`REXL3_INKLING2_INT8`). The prefill's wide kernels read these copies; a decode window never does.
pub fn dequant_slot_bytes(cfg: &Inkling2Config, tp: Tp) -> [usize; 2] {
    let q_cols = cfg.heads / tp.ranks * cfg.head_dim;
    [
        if super::device::int8_part("attn_qkv") { QKV_COLS * cfg.hidden * 2 } else { 0 },
        if super::device::int8_part("attn_o") { cfg.hidden * q_cols * 2 } else { 0 },
    ]
}

fn sum(items: &[(&'static str, u64)]) -> u64 {
    items.iter().map(|x| x.1).sum()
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
        let (heads, d) = ((c.kv_heads / r) as u64, c.head_dim as u64);
        // the int8 page: values [256][heads][128] then one signed exponent a (token, head), for K and again for V
        let mut layout = KvLayout::new().with(KvLayerClass {
            name: "gqa_global_int8",
            layers: c.global_layer_ids().len() as u64,
            planes: vec![
                KvPlane::per_token("k", heads * d, 1),
                KvPlane::per_token("k_exp", heads, 1),
                KvPlane::per_token("v", heads * d, 1),
                KvPlane::per_token("v_exp", heads, 1),
            ],
        });
        if self.opts.mtp {
            // the drafter's layer 2 on the same pages, in the same int8 form ([`DRAFT_PLANE`], `DraftKv::page_bytes`)
            let m = &c.mtp;
            let (heads, d) = ((m.kv_heads / r) as u64, m.head_dim as u64);
            layout = layout.with(KvLayerClass {
                name: "draft_gqa_global_int8",
                layers: m.global_layer_ids().len() as u64,
                planes: vec![
                    KvPlane::per_token("k", heads * d, 1),
                    KvPlane::per_token("k_exp", heads, 1),
                    KvPlane::per_token("v", heads * d, 1),
                    KvPlane::per_token("v_exp", heads, 1),
                ],
            });
        }
        layout
    }

    /// Every layer carries fixed per-slot state (its conv history; the 40 local layers also their rings).
    fn recurrent_layers(&self) -> u64 {
        self.cfg.layers as u64
    }

    fn state_bytes_per_seq(&self) -> u64 {
        sum(&slot_items(self.cfg, self.tp, &self.opts))
    }

    fn window_record_bytes_per_row(&self) -> u64 {
        sum(&window_record_items(self.cfg, self.tp))
    }

    /// The step buffers ([`step_items`]): sized by the settings (prefill chunk, window, context), whatever `rows` the planner asks
    /// at, since the engine allocates both the prefill and the window paths at boot. Zero when the settings cannot be priced
    /// (the profile then refuses by name).
    fn scratch_bytes(&self, _rows: u64) -> u64 {
        step_items(self.cfg, self.tp, &self.opts).map_or(0, |v| sum(&v))
    }

    fn activation_reserve(&self) -> u64 {
        ACTIVATION_RESERVE
    }

    /// The drafter's rings, `f_rnn` and one proposal's scratch ([`draft_slot_bytes`]; validated by [`memory_profile`]).
    fn drafter_state_bytes_per_slot(&self) -> u64 {
        if !self.opts.mtp {
            return 0;
        }
        draft_slot_bytes(self.tp, self.opts.max_context).unwrap_or(u64::MAX)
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
    step_items(cfg, tp, opts)?;
    if opts.mtp {
        draft_slot_bytes(tp, opts.max_context)?;
        // the kernels' page is the one the layout prices
        let (kernel, layout) = (draft_page_bytes(tp)?, draft_plane_layout_bytes(cfg, tp));
        if kernel != layout {
            return Err(MemoryError::Inconsistent(format!(
                "inkling2: the drafter's layer-2 page is {kernel} bytes, the layout prices {layout}"
            )));
        }
    }
    let shape = StepShape {
        page_tokens: PAGE_TOKENS,
        window_rows: opts.window_rows as u64,
        scratch_rows: (opts.prefill_rows as u64).max(opts.window_rows as u64),
    };
    MemoryProfile::new(&Inkling2Memory { cfg, tp, opts: *opts }, shape)
}

/// Bytes of one page of the drafter's layer 2 as the KV layout prices it (`(K + V) x KV heads x (head_dim + 1)` x 256 tokens).
fn draft_plane_layout_bytes(cfg: &Inkling2Config, tp: Tp) -> u64 {
    let m = &cfg.mtp;
    m.global_layer_ids().len() as u64 * 2 * PAGE_TOKENS * (m.kv_heads / tp.ranks) as u64 * (m.head_dim as u64 + 1)
}

/// The bytes the plan holds for `slots` slots' state (the drafter's too), a window's records and the step buffers: what `model::Bufs`
/// and the drafter (less its layer-2 plane, which is the pool's) must hold.
pub fn planned_buffer_bytes(cfg: &Inkling2Config, tp: Tp, opts: &MemoryOptions, slots: usize) -> Result<u64, MemoryError> {
    let draft = if opts.mtp { draft_slot_bytes(tp, opts.max_context)? } else { 0 };
    Ok(slots as u64 * (sum(&slot_items(cfg, tp, opts)) + draft)
        + opts.window_rows as u64 * sum(&window_record_items(cfg, tp))
        + sum(&step_items(cfg, tp, opts)?))
}

/// The int8 page the kernels write is the one the layout prices (a page of one layer, K and V).
pub const fn kv8_page_bytes_tp4() -> u64 {
    2 * kv8::PAGE_BYTES as u64
}

#[cfg(test)]
mod tests {
    use super::super::config::tests::cfg;
    use super::*;

    const GIB: f64 = (1u64 << 30) as f64;
    const LANE: u64 = 1_048_576;

    fn opts(mtp: bool) -> MemoryOptions {
        MemoryOptions { mtp, max_context: LANE as usize, vision: None, ..MemoryOptions::serving_defaults() }
    }

    #[test]
    fn kv_per_token_is_the_eight_global_layers_in_int8() {
        let c = cfg();
        let p = memory_profile(&c, Tp::LEADER_OF_FOUR, &opts(false)).unwrap();
        // 8 layers x (K + V) x 2 KV heads x (128 values + 1 exponent)
        assert_eq!(p.kv_bytes_per_token(), 8 * 2 * 2 * 129);
        assert_eq!(p.kv_bytes_per_token(), 8 * 516, "516 B a token a layer");
        // a page is exactly the kernels' int8 page of every global layer, K and V
        assert_eq!(kv8_page_bytes_per_layer(&c, Tp::LEADER_OF_FOUR), kv8_page_bytes_tp4());
        assert_eq!(p.kv_page_bytes(), 8 * kv8_page_bytes_tp4());
        // the drafter's layer 2, when it drafts, rides on the same pages in the same int8 form: 516 B a token more, the kernels' page
        let d = memory_profile(&c, Tp::LEADER_OF_FOUR, &opts(true)).unwrap();
        assert_eq!(d.kv_bytes_per_token(), 9 * 516);
        assert_eq!(draft_page_bytes(Tp::LEADER_OF_FOUR).unwrap(), 256 * 516);
        assert_eq!(d.kv_page_bytes(), 8 * kv8_page_bytes_tp4() + 256 * 516);
        // the whole cluster: 4 x the rank's
        let one = memory_profile(&c, Tp { rank: 0, ranks: 1 }, &opts(false)).unwrap();
        assert_eq!(one.kv_bytes_per_token(), 4 * 8 * 516);
    }

    #[test]
    fn a_full_lane_is_four_gib_of_int8_kv_a_rank_and_four_lanes_fit_the_pool() {
        let c = cfg();
        let tp = Tp::LEADER_OF_FOUR;
        let p = memory_profile(&c, tp, &opts(false)).unwrap();
        assert_eq!((ring_tokens(&c), draft_ring_tokens(&c)), (1031, 1032));
        assert_eq!(local_ring_bytes(&c, tp), 40 * 1031 * 1024);
        let lane = p.kv_bytes_per_token() * LANE;
        assert_eq!(format!("{:.2}", lane as f64 / GIB), "4.03");
        // the conv history: 48 x 3 x (512 + 9,216) x 2 B = 2.67 MiB a slot (PORT-SPEC 6)
        assert_eq!(conv_state_bytes(&c, tp), 48 * 3 * (512 + 9216) * 2);
        let items = slot_items(&c, tp, &opts(false));
        let get = |n: &str| items.iter().find(|x| x.0 == n).unwrap().1;
        assert_eq!(get("kv_conv_state") + get("out_conv_state"), conv_state_bytes(&c, tp));
        assert_eq!(get("out_conv_records"), 48 * 2 * 8 * 4608 * 2);
        assert_eq!(get("block_table"), 4096 * 4);
        assert_eq!(p.state_bytes_per_seq(), local_ring_bytes(&c, tp) + 2_801_664 + 7_077_888 + 16_384);
        // four 1M lanes: 16.1 GiB of KV plus 4 x 50 MiB of slot state
        let four = 4 * (lane + p.state_bytes_per_seq());
        assert!((four as f64 / GIB) < 16.4, "{}", four as f64 / GIB);
        assert_eq!(p.recurrent_layers(), 48);
        assert_eq!(p.drafter_state_bytes_per_slot(), 0);
    }

    #[test]
    fn window_records_are_the_attention_kv_inputs_of_every_row() {
        let c = cfg();
        let p = memory_profile(&c, Tp::LEADER_OF_FOUR, &opts(false)).unwrap();
        assert_eq!(p.window_record_bytes_per_row(), 48 * 512 * 2 + 4);
    }

    #[test]
    fn the_plan_prices_exactly_the_listed_buffers() {
        let c = cfg();
        let tp = Tp::LEADER_OF_FOUR;
        let o = opts(false);
        let p = memory_profile(&c, tp, &o).unwrap();
        let step = sum(&step_items(&c, tp, &o).unwrap());
        assert_eq!(p.scratch_bytes(), step);
        assert_eq!(p.state_bytes_per_slot(), sum(&slot_items(&c, tp, &o)));
        assert_eq!(p.window_record_bytes(), o.window_rows as u64 * sum(&window_record_items(&c, tp)));
        assert_eq!(
            planned_buffer_bytes(&c, tp, &o, 4).unwrap(),
            4 * p.state_bytes_per_slot() + p.window_record_bytes() + p.scratch_bytes()
        );
        // the listed buffers stay inside the blanket at the shipped settings, so the reserve is the blanket
        assert!(step + p.window_record_bytes() < ACTIVATION_RESERVE, "{}", step as f64 / GIB);
        assert_eq!(p.engine_reserve_bytes(), ACTIVATION_RESERVE);
        // the one-shot staging holds three peers' f32 partials of the widest step
        let items = step_items(&c, tp, &o).unwrap();
        let stage = items.iter().find(|x| x.0 == "oneshot_staging").unwrap().1;
        assert_eq!(stage, 3 * 4096 * 4608 * 4);
    }

    #[test]
    fn the_drafter_is_priced_as_it_allocates() {
        let c = cfg();
        let tp = Tp::LEADER_OF_FOUR;
        let (o, off) = (opts(true), opts(false));
        let p = memory_profile(&c, tp, &o).unwrap();
        let base = memory_profile(&c, tp, &off).unwrap();
        let geo = draft_geo(tp).unwrap();
        // per slot: the rings and f_rnn, and one proposal's scratch at the full context
        assert_eq!(
            p.drafter_state_bytes_per_slot(),
            DraftKv::slot_bytes(geo) + dspark::scratch_bytes_per_req(geo, LANE as usize)
        );
        assert_eq!(DraftKv::slot_bytes(geo), draft_ring_bytes(&c, tp) + 4608 * 2);
        assert_eq!(p.state_bytes_per_slot(), base.state_bytes_per_slot() + p.drafter_state_bytes_per_slot());
        // the step: the taps of the widest step and the shared scratch
        let step = step_items(&c, tp, &o).unwrap();
        let get = |n: &str| step.iter().find(|x| x.0 == n).unwrap().1;
        assert_eq!(get("draft_taps"), 4096 * 8 * 4608 * 2);
        assert_eq!(get("draft_scratch"), dspark::scratch_fixed_bytes(geo));
        // what the drafter allocates for 4 slots and a pool of `pages` is the plan's per-slot, shared and per-page figures
        let pages = 16_388;
        let d = dspark::DrafterOptions { slots: 4, pages, max_reqs: 4, max_context: LANE as usize, plane: DRAFT_PLANE };
        assert_eq!(
            dspark::planned_bytes(geo, &d),
            4 * p.drafter_state_bytes_per_slot() + get("draft_scratch") + pages as u64 * draft_page_bytes(tp).unwrap()
        );
        // and the rank's listed buffers are the target's plus the drafter's less its plane
        assert_eq!(
            planned_buffer_bytes(&c, tp, &o, 4).unwrap(),
            planned_buffer_bytes(&c, tp, &off, 4).unwrap() + dspark::planned_bytes(geo, &d)
                - pages as u64 * draft_page_bytes(tp).unwrap()
                + get("draft_taps")
        );
    }

    #[test]
    fn a_snapshot_is_a_slots_rings_conv_state_and_drafter_state() {
        let c = cfg();
        let tp = Tp::LEADER_OF_FOUR;
        let geo = draft_geo(tp).unwrap();
        assert_eq!(snapshot_bytes(&c, tp, false).unwrap(), local_ring_bytes(&c, tp) + conv_state_bytes(&c, tp));
        assert_eq!(
            snapshot_bytes(&c, tp, true).unwrap(),
            local_ring_bytes(&c, tp) + conv_state_bytes(&c, tp) + DraftKv::slot_bytes(geo)
        );
        // about 49 MiB a snapshot slot at TP4
        assert_eq!(format!("{:.1}", snapshot_bytes(&c, tp, true).unwrap() as f64 / 1048576.0), "47.0");
    }

    #[test]
    fn the_tower_is_priced_on_rank_zero_only() {
        let c = cfg();
        let with = MemoryOptions { vision: Some(crate::memory::VisionOptions::SERVER_DEFAULT), ..opts(false) };
        let v0 = memory_profile(&c, Tp::LEADER_OF_FOUR, &with).unwrap();
        let v1 = memory_profile(&c, Tp { rank: 1, ranks: 4 }, &with).unwrap();
        let tower = v0.vision().unwrap();
        // docs/FIT.md: the tower is 0.61 GiB
        assert_eq!(format!("{:.2}", tower.weight_bytes.unwrap() as f64 / GIB), "0.61");
        assert_eq!(tower.feature_bytes_per_image, 4096 * 4608 * 2);
        assert!(v1.vision().is_none());
        assert!(memory_profile(&c, Tp::LEADER_OF_FOUR, &opts(false)).unwrap().vision().is_none());
    }

    #[test]
    fn layouts_that_do_not_split_are_refused() {
        let c = cfg();
        assert!(memory_profile(&c, Tp { rank: 0, ranks: 3 }, &opts(false)).is_err());
        assert!(memory_profile(&c, Tp { rank: 4, ranks: 4 }, &opts(false)).is_err());
    }
}
