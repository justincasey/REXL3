//! The Flash-Next model on the device: weights, per-slot state and the forward (prefill chunks, decode and verify
//! windows, the MTP head). This file is the API CONTRACT the backend (`backend.rs`) and the prefix cache (`prefix.rs`)
//! are written against; the forward port fills in the bodies and may add private fields and helpers, but keeps every
//! public item below (names, types, meaning).
//!
//! Per-slot state a sequence leaves behind (what a prefix-cache snapshot must hold, nothing else may differ):
//! - KV pages of the 12 trunk attention layers ([`FlashNextModel::kv`], 2 KV heads) and of the MTP layer
//!   ([`FlashNextModel::mtp_kv`]), and the QSA pooled-key planes ([`FlashNextModel::qsa_pool`]), all addressed through one
//!   page table ([`FlashNextModel::kv_tab`] on the host, [`FlashNextModel::table`] on the device);
//! - per GDN layer the delta-rule state and conv history ([`FlashNextModel::pools`]);
//! - the PLE conv ring and token history ([`FlashNextModel::ple_ring`], [`FlashNextModel::ple_tok`]);
//! - the QSA raw-key rings ([`FlashNextModel::qsa_ring`]);
//! - the MTP head's progress ([`FlashNextModel::mtp_done`]): it runs one position ahead of the trunk, so after a prefill
//!   chunk that ends at `L` it has written its K/V row at `L`.
//!
//! Bits rules (docs/PREFIX_CACHE.md, the chunk-invariance audit): a prefill chunk's arithmetic depends only on the
//! prompt's TOTAL length through [`PrefillPath`] (decode GEMV up to 128 tokens, never cached; the pinned GEMM for every
//! chunk of a longer prompt, a 1-row tail included), never on the chunk's own row count. Windows (`window_candidates`)
//! have their own arithmetic and are never cached.
//!
//! What that means for every arm of a prefill chunk, whatever its row count (the audit's "minimum changes" list):
//! every EXL3 linear takes [`PrefillPath`]'s arm; the hyper-connection pre-mix is the per-row `hcx::pre`; the router and
//! the shared-expert gate are `small_linear_f16w`, or its bit-identical many-row form on a chunk of 64 rows or more; the
//! routed experts are `moe_topk_softmax` plus
//! `coopmk_decode`; attention is the native `attn_prefill`; sparse attention is `qsa::attend` with one part; the n-gram
//! projections are `ple::proj_prefill`. The row-count-dependent arms (FrostMoE, the HCG GEMM pre-mix, the router GEMM,
//! `qsa::attend` with 32 parts, `ple::proj_window`) belong to windows alone and are not reachable from a prefill.
#![allow(dead_code)]

use super::config::FlashNextConfig;
use super::device::{FlashNextLayer, FlashNextWeights, MixerWeights, PleWeights};
use super::graph_cache::{logs_evictions, GraphLru, GraphStats, CHAIN_GRAPH_CAP, WINDOW_GRAPH_CAP};
use super::ngram::{RowFormat, TokContext};
use super::weights::WeightMap;
use crate::error::ModelError;
use crate::forward::{Candidates, Mode, PrefillPath};
use crate::kvtables::{KvTables, BLOCK_TOKENS};
use crate::pack::Pack;
use crate::rows::RowBatch;
use gb_cuda::attention::{self, AttnShape, BlockTable, KvHeads, PagedKv, RowIndex};
use gb_cuda::exl3_linear::{Dtype, Exl3Weights, MAX_DECODE_ROWS};
use gb_cuda::fn_mhc::{self, Mixer, PreScratch};
use gb_cuda::gdn::{self, Batch, GdnShape, PreInputs, PreWeights, Record};
use gb_cuda::glue::AttnPrepCfg;
use gb_cuda::graph::{CaptureError, Graph};
use gb_cuda::moe::{MoeDims, MoeExperts, SharedExpert};
use gb_cuda::moe_prefill::{finish_shared, PrefillScratch, SharedScratchBig};
use gb_cuda::rt::HostStage;
use gb_cuda::{fmoe, fn_glue, fn_moe, glue, hcx, logprob, mtpk, ple, qfn_verify, qsa, CudaError, DevBuf, Stream};
use gb_engine::RowRequest;
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::Arc;

#[path = "model_dflash.rs"]
mod dflash;
pub use dflash::{tap_buffer_bytes, DflashAsk, DflashState};

// ---------------------------------------------------------------------------------------------------------------------
// Positions of the PLE conv ring and of the QSA raw-key rings, per slot (both indexed by absolute position mod this).
pub const PLE_RING: usize = 128;
pub const QSA_RING: usize = 128;

/// Rows of the widest decode / verify window.
pub const WINDOW_ROWS: usize = 64;
/// Candidates per row the LM head's top-k can return.
pub const MAX_CANDIDATES: usize = 64;
/// Columns of the shared LM head a draft is read from (ids past it are never drafted; verification reads all of them).
pub const MTP_HEAD_N: usize = 65536;
/// The candidate domain of the MTP drafter: the first [`MTP_HEAD_N`] ids of the shared LM head, the same prefix
/// `mtpk::pick` reads.
pub(crate) fn draft_head_nv(vocab: usize) -> usize {
    MTP_HEAD_N.min(vocab)
}

/// Fail-closed validation for the exact draft-head prefix. The strip copy keeps its kernel's K split and is
/// bit-identical to the full head only for aligned widths of at least 8192 columns (64 strips, the kernel's minimum),
/// and the checkpoint's LM head must cover the whole candidate domain (a narrower head could not serve the same `pick`
/// domain the full head serves).
pub(crate) fn check_draft_head_shapes(nv: usize, head_n: usize) -> Result<(), ModelError> {
    if nv % 128 != 0 || nv < 8192 {
        return Err(ModelError::Config(format!("exact MTP draft-head strips require an aligned width >= 8192, got {nv}")));
    }
    if head_n < nv {
        return Err(ModelError::Config(format!(
            "exact MTP draft-head: checkpoint LM head width {head_n} < candidate domain {nv}"
        )));
    }
    Ok(())
}

/// Device bytes of the exact draft-head copy: the packed trellis `[K/16, N/16, 16*bits]` int16 plus the fp16 `suh`
/// `[K]` and `svh` `[N]` scales (this family's LM head has no bias). Identical to the bytes a
/// [`Exl3Weights::select_strips`] copy of `nv` columns actually owns (`Exl3Weights::weight_bytes`).
pub(crate) fn draft_head_prefix_bytes(k: usize, nv: usize, bits: usize) -> usize {
    k * nv * bits * 2 / 16 + 2 * (k + nv)
}

/// Longest MTP draft chain.
pub const MAX_DRAFTS: usize = 16;
/// Rows a prefill chunk scores and selects at once.
pub const QSA_SLAB: usize = 256;
/// Contexts up to this many tokens attend densely (every block would be selected there, so it is the same function).
pub const QSA_DENSE_CTX: usize = 2048;
/// The epsilon every norm of this model runs with; a pack that says otherwise is refused at load.
const EPS: f32 = 1e-6;

const _: () = assert!(QSA_RING >= WINDOW_ROWS + 3, "a window must not overwrite a key the next block still reads");
const _: () = assert!(PLE_RING >= WINDOW_ROWS + 9, "a window must not overwrite a conv tap the next window still reads");
const _: () = assert!(QSA_DENSE_CTX < qsa::SPARSE_FROM);
const _: () = assert!(WINDOW_ROWS <= MAX_DECODE_ROWS);

/// How a step's host inputs reach the device. [`UploadMode::Ordered`] is the engine; the other two exist only so the race
/// test can run the code this replaced next to it. Never changed outside that test.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UploadMode {
    /// Queued on the model's stream from bytes the model keeps until the stream has run the copy ([`HostStage`]).
    Ordered,
    /// The code before the fix: `DevBuf::upload`, a pageable `cudaMemcpy` on the legacy default stream. It can return before
    /// its DMA lands, and the model's stream is non-blocking, so a kernel launched after it can read the previous step's bytes.
    Legacy,
    /// [`UploadMode::Legacy`] followed by `cudaDeviceSynchronize` after every write: the old code made safe by brute force, the
    /// reference the ordered writes must equal bit for bit.
    LegacySynced,
}

static UPLOAD_MODE: AtomicU8 = AtomicU8::new(0);

/// Test hook: the way the per-step uploads are made (see [`UploadMode`]).
#[doc(hidden)]
pub fn set_upload_mode(mode: UploadMode) {
    UPLOAD_MODE.store(mode as u8, Ordering::Relaxed);
}

fn upload_mode() -> UploadMode {
    match UPLOAD_MODE.load(Ordering::Relaxed) {
        1 => UploadMode::Legacy,
        2 => UploadMode::LegacySynced,
        _ => UploadMode::Ordered,
    }
}

/// Writes `v` at the start of `dst` in the order of `st` (every per-step input of the model goes through here): a kernel
/// launched on `st` after this call reads the new bytes, and a kernel of an earlier step still reading the old ones is not
/// overtaken. The bytes are copied into `stage`, which keeps them until the model's next stream sync, so `v` may be a
/// temporary. No device synchronisation is made.
fn put<T: Copy>(stage: &mut HostStage, dst: &mut DevBuf, v: &[T], st: &Stream) -> Result<(), CudaError> {
    match upload_mode() {
        UploadMode::Ordered => stage.upload(dst, v, st),
        UploadMode::Legacy => dst.upload(v),
        UploadMode::LegacySynced => {
            dst.upload(v)?;
            gb_cuda::rt::device_sync()
        }
    }
}

/// [`put`] for the device page table.
fn put_table(stage: &mut HostStage, table: &mut BlockTable, tables: &[Vec<u32>], st: &Stream) -> Result<(), CudaError> {
    match upload_mode() {
        UploadMode::Ordered => table.upload_on(tables, stage, st),
        UploadMode::Legacy => table.upload(tables),
        UploadMode::LegacySynced => {
            table.upload(tables)?;
            gb_cuda::rt::device_sync()
        }
    }
}

/// Per GDN (linear-attention) layer, in layer order: the delta-rule state `S` (f32 `[slots][value heads][128][128]`) and the
/// conv history (bf16 `[slots][3][conv channels]`), at the layer shape the pack selected (`GdnShape::Hv48`: 48 heads and
/// 10,240 channels for `qwen4_exp`; `GdnShape::Hv32`: 32 and 8,192 for `qwen4_moe`).
pub struct FlashNextGdnPools {
    pub slots: usize,
    /// The layout the pools are sized for; every kernel call on them uses it.
    pub shape: GdnShape,
    pub s: Vec<DevBuf>,
    pub conv: Vec<DevBuf>,
}

impl FlashNextGdnPools {
    /// Zeroed pools for `layers` gated delta net layers and `slots` sequence slots of `shape`.
    pub fn new(layers: usize, slots: usize, shape: GdnShape) -> Result<Self, ModelError> {
        let mut s = Vec::with_capacity(layers);
        let mut conv = Vec::with_capacity(layers);
        for _ in 0..layers {
            s.push(DevBuf::zeroed(slots * shape.s_slot_elems() * 4)?);
            conv.push(DevBuf::zeroed(slots * shape.conv_slot_elems() * 2)?);
        }
        Ok(Self { slots, shape, s, conv })
    }

    /// Zero one slot's state in every layer (a new sequence starts from a zero state).
    pub fn reset_slot(&mut self, slot: usize, st: &Stream) -> Result<(), ModelError> {
        if slot >= self.slots {
            return Err(ModelError::Request(format!("slot {slot} of {}", self.slots)));
        }
        let (s_len, conv_len) = (self.shape.s_slot_elems() * 4, self.shape.conv_slot_elems() * 2);
        for (s, conv) in self.s.iter_mut().zip(self.conv.iter_mut()) {
            s.memset_range_async(slot * s_len, s_len, 0, st)?;
            conv.memset_range_async(slot * conv_len, conv_len, 0, st)?;
        }
        Ok(())
    }

    pub fn bytes(&self) -> u64 {
        self.s.iter().chain(self.conv.iter()).map(|b| b.bytes() as u64).sum()
    }
}

/// Sizes the model is built for.
#[derive(Clone, Copy, Debug)]
pub struct ModelOptions {
    pub slots: usize,
    /// KV pages (256 tokens each) shared by every slot.
    pub kv_pages: usize,
    pub max_context: usize,
    /// Largest prefill chunk (rows).
    pub prefill_rows: usize,
    /// Whether the n-gram table warm must complete before load returns (readiness gate).
    pub warm: bool,
}

/// The attention grid a captured graph was sized for: a power-of-two bucket of 512-token chunks covering the live
/// context (the kernel skips chunks past each row's position, so one graph stays exact while the context grows inside
/// its bucket). A graph only replays for a window its grid covers.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct AttnGrid(usize);

impl AttnGrid {
    pub fn cover(live: usize, max_context: usize) -> Self {
        Self((live.div_ceil(512).next_power_of_two() * 512).min(max_context).max(live))
    }
    pub fn ctx(self) -> usize {
        self.0
    }
    pub fn covers(self, live: usize) -> bool {
        live <= self.0
    }
}

/// The shape a captured graph was recorded for; replaying it on any other shape would be wrong.
trait GraphKey: Copy + Eq + std::hash::Hash + std::fmt::Debug {
    /// The cache's name in the log.
    const KIND: &'static str;
    fn grid(&self) -> AttnGrid;
}

/// Model-local, load-time dispatch decisions. The graph maps belong to one model, but encoding these in the key also
/// documents the capture contract: changing any weight-side stage or runtime kernel family requires a new graph.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct GraphFeatures {
    qsa_trunk: bool,
    qsa_mtp: bool,
    ple: bool,
    mtp: bool,
    fast: bool,
}

/// One bit per row: exactly the host-side QSA run partition in `run_layer`, including interleaved sequences.
/// Row positions and slots themselves stay in the uploaded device arrays, not in the graph key.
fn sparse_rows(positions: &[i32], qsa: bool) -> u64 {
    assert!(positions.len() <= WINDOW_ROWS && WINDOW_ROWS <= u64::BITS as usize);
    if !qsa {
        return 0;
    }
    positions.iter().enumerate().fold(0, |bits, (r, &p)| bits | (u64::from(p as usize >= QSA_DENSE_CTX) << r))
}

/// A verify / decode window. Sequence boundaries matter even with the same number of rows and sequences: GDN and PLE
/// receive per-sequence grids, and QSA runs are partitioned by the absolute row order.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct WindowKey {
    rows: usize,
    seqs: usize,
    seq_ends: u64,
    candidates: usize,
    sparse: u64,
    /// Whether the window kernel folds the previous window's accepted rows in (`gdn::window_owed`).
    owed: bool,
    /// Which record set the window fills: the two alternating sets (`recs_pool[0]` / `recs_pool[1]`), and a
    /// captured graph bakes the record pointers, so the parity is part of the key.
    rec_par: bool,
    features: GraphFeatures,
    grid: AttnGrid,
}

impl WindowKey {
    fn for_batch(b: &RowBatch, candidates: usize, grid: AttnGrid, features: GraphFeatures) -> Self {
        Self::for_batch_owed(b, candidates, grid, features, false, false)
    }
    fn for_batch_owed(
        b: &RowBatch,
        candidates: usize,
        grid: AttnGrid,
        features: GraphFeatures,
        owed: bool,
        rec_par: bool,
    ) -> Self {
        let seq_ends = b.seq_start.iter().skip(1).fold(0, |bits, &end| bits | (1u64 << (end as usize - 1)));
        Self {
            rows: b.rows,
            seqs: b.n_seq(),
            seq_ends,
            candidates,
            sparse: sparse_rows(&b.positions, features.qsa_trunk),
            owed,
            rec_par,
            features,
            grid,
        }
    }
}

/// Most sequences one MTP draft chain carries (a round with more has the copy drafter for the rest).
pub const MTP_MAX_SEQS: usize = 4;

/// An MTP draft chain over up to [`MTP_MAX_SEQS`] sequences: the catch-up rows of each (one sequence reads them from trunk stack row
/// `src_row`; several are gathered into one contiguous stack first, `src_row` 0), then `drafts - 1` chained one-row steps of every
/// sequence. Both the catch-up mask AND the one-row mask of every step are needed: a chain can cross the QSA threshold between drafts.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct ChainKey {
    seqs: usize,
    catchup_rows: [u8; MTP_MAX_SEQS],
    src_row: usize,
    drafts: usize,
    sparse_catchup: u64,
    sparse_steps: [u16; MTP_MAX_SEQS],
    features: GraphFeatures,
    grid: AttnGrid,
}

impl ChainKey {
    fn for_chain(b: &RowBatch, src_row: usize, drafts: usize, grid: AttnGrid, features: GraphFeatures) -> Self {
        let mut catchup_rows = [0u8; MTP_MAX_SEQS];
        let mut sparse_steps = [0u16; MTP_MAX_SEQS];
        for s in 0..b.n_seq() {
            let r = b.seq_rows(s);
            catchup_rows[s] = r.len() as u8;
            let last = b.positions[r.end - 1] as usize;
            if features.qsa_mtp {
                sparse_steps[s] = (1..drafts).fold(0, |bits, j| bits | (u16::from(last + j >= QSA_DENSE_CTX) << (j - 1)));
            }
        }
        Self {
            seqs: b.n_seq(),
            catchup_rows,
            src_row,
            drafts,
            sparse_catchup: sparse_rows(&b.positions, features.qsa_mtp),
            sparse_steps,
            features,
            grid,
        }
    }
}

impl GraphKey for WindowKey {
    const KIND: &'static str = "window";
    fn grid(&self) -> AttnGrid {
        self.grid
    }
}
impl GraphKey for ChainKey {
    const KIND: &'static str = "chain";
    fn grid(&self) -> AttnGrid {
        self.grid
    }
}

/// Where the MTP head reads its input stack: rows of the trunk's last stack, or of its own previous output.
#[derive(Clone, Copy, Debug)]
enum StackSrc {
    Trunk(usize),
    Head(usize),
}

/// A sequence's request for drafts ([`FlashNextModel::mtp_propose_batch`]): its slot, its committed tokens (the last one not yet
/// run through the trunk) and the most drafts wanted.
pub struct MtpAsk<'a> {
    pub slot: usize,
    pub tokens: &'a [u32],
    pub k: usize,
}

/// Where one sequence's rows of the last window (or prefill chunk) lie in `x_streams`: positions `pos0..pos0 + rows` are the stack
/// rows `row0..row0 + rows`.
#[derive(Clone, Copy, Debug)]
struct StackSeg {
    slot: usize,
    pos0: usize,
    row0: usize,
    rows: usize,
}
pub struct FlashNextModel {
    pub cfg: FlashNextConfig,
    pub opts: ModelOptions,
    /// The kernel builds this pack selected at load, from its config (never a module constant): the attention shape
    /// (`Q24Kv2` for `qwen4_exp`, `Q16Kv2` for `qwen4_moe`), the gated delta net shape (`Hv48` / `Hv32`) and the FrostMoE
    /// K chunk count (10 at hidden 2,560, 4 at 2,048).
    attn_shape: AttnShape,
    gdn_shape: GdnShape,
    fmoe_kc: usize,
    pub stream: Stream,
    /// Paged KV of the trunk's full-attention layers, in layer order (one cache each, at the shape the config selected:
    /// `PagedKv::with_shape(pages, AttnShape::Q24Kv2 | Q16Kv2)`).
    pub kv: Vec<PagedKv>,
    /// The MTP layer's paged KV (same page table); `None` without an MTP head.
    pub mtp_kv: Option<PagedKv>,
    /// QSA pooled-key planes, one per trunk attention layer then one for the MTP layer, paged by the same table.
    pub qsa_pool: Vec<DevBuf>,
    /// QSA raw-key rings `[slots][QSA_RING][128]` f16, same order as `qsa_pool`.
    pub qsa_ring: Vec<DevBuf>,
    pub pools: FlashNextGdnPools,
    /// PLE conv ring `[slots][PLE_RING][hc * hidden]` f16.
    pub ple_ring: DevBuf,
    /// PLE token history per slot (host).
    pub ple_tok: TokContext,
    pub kv_tab: KvTables,
    pub table: BlockTable,
    /// Per slot: the position the MTP head has run through (its K/V row there is written).
    pub mtp_done: BTreeMap<usize, usize>,

    // ---- private: the weights, the scratch and the bookkeeping the forward runs on ----
    /// Shared so a layer's weights can be borrowed while the model runs it (`run_layer` takes `&mut self`).
    w: Arc<FlashNextWeights>,
    /// The exact EXL3 copy of the draft-candidate prefix of the LM head (its first [`MTP_HEAD_N`] columns): the MTP
    /// drafter reads only those columns, so this is the same function on the same strips as the full head, bit-identical
    /// for the columns `mtpk::pick` reads, without evaluating the columns it never reads. `None` when the pack has no
    /// MTP head (the full head is then used and the `pick` domain is still the same prefix).
    draft_lm_head: Option<Exl3Weights>,
    /// The DFlash2 draft (`--draft`), when one drafts instead of the MTP head ([`FlashNextModel::enable_dflash`]).
    dflash: Option<DflashState>,
    /// Rows the scratch was sized for: `max(WINDOW_ROWS, opts.prefill_rows)`.
    rows: usize,
    rowidx: RowIndex,
    /// Per-row and per-sequence index arrays of the batch being run.
    ids: DevBuf,
    positions: DevBuf,
    /// The batch's rope position triples (interleaved M-RoPE), three i32 a row: the batch's own image triples when it carries them, else
    /// the cache index plus the row's slot delta on all three streams. A pack without a tower ropes at `positions` itself (one position
    /// a row is what its kernel takes), so these exist but are not read.
    rope3: DevBuf,
    /// The rope triple of the block each row completes (the indexer pools four rows and ropes the block at its first token): the triple
    /// of three rows back in the same sequence, or, for the rows a chunk starts in, the uniform text offset's.
    blk3: DevBuf,
    /// Per slot: rope position minus cache index of the rows after a completed prompt with images (0 for a text-only sequence). A decode
    /// window ropes at `position + rope_delta` on all three streams.
    rope_delta: Vec<i32>,
    /// The block triples of the next batch, when its caller knows them better than [`FlashNextModel::rope_plan`] does: the MTP head's rows
    /// start one position into a chunk, so their blocks can start before the batch. Consumed by the next `prepare_batch`.
    blk3_lead: Option<Vec<i32>>,
    seq_start: DevBuf,
    seq_slot: DevBuf,
    keep: DevBuf,
    /// The residual stream stack `[rows, hc, h]` f32 and the buffers one layer reuses.
    x_streams: DevBuf,
    x_mixed: DevBuf,
    x_normed: DevBuf,
    low_buf: DevBuf,
    inj_attn: DevBuf,
    inj_mlp: DevBuf,
    block_out: DevBuf,
    mixer_out: DevBuf,
    router_logits: DevBuf,
    topk_indices: DevBuf,
    topk_weights: DevBuf,
    act_workspace: DevBuf,
    moe_out: DevBuf,
    sh_gate_scalar: DevBuf,
    qkv: DevBuf,
    z: DevBuf,
    ga: DevBuf,
    gb: DevBuf,
    fk: DevBuf,
    fv: DevBuf,
    fq: DevBuf,
    fk2: DevBuf,
    fgate: DevBuf,
    /// EXL3 decode workspace, EXL3 pinned-prefill scratch, the GDN prefill workspace, the dense attention partials,
    /// the FrostMoE window workspace and the HCX pre-mix scratch.
    ws: DevBuf,
    prefill_ws: DevBuf,
    gdn_prefill_ws: DevBuf,
    attn_ws: DevBuf,
    fmoe_ws: DevBuf,
    hcx_scratch: DevBuf,
    /// Per GDN layer, the window's record and the raw qkv rows its commit replays.
    win_qkv: Vec<DevBuf>,
    /// Two alternating GDN record sets. The window of parity `p` fills `recs_pool[p]` and replays the previous
    /// window's accepted rows from `recs_pool[1 - p]` when a commit is deferred into it. The sets are fixed
    /// allocations (never swapped), so a captured window graph's baked record pointers are stable for a parity.
    recs_pool: [Vec<Record>; 2],
    /// A deferred state commit (the S half of `flush`) waiting for the next window kernel: the keep counts, the
    /// window's row starts (`owed_row0[i]` = where sequence i's rows begin in the previous record) and its slots.
    /// Contents are stable until the owed replay consumes them (or `apply_owed_state` runs them eagerly).
    owed_keep: DevBuf,
    owed_row0: DevBuf,
    owed_seq_slot: DevBuf,
    owed_pending: bool,
    owed_n_seq: usize,
    owed_rows: usize,
    owed_slots: Vec<i32>,
    /// Which of the two record sets the last window filled: alternates every window so the captured window graphs
    /// (which bake the record pointers) stay consistent with the ping-pong sets.
    window_par: bool,
    logits: DevBuf,
    topk_ws: DevBuf,
    topk_ids: DevBuf,
    topk_vals: DevBuf,
    /// Device-side greedy gather outputs: the packed argmax column of a verify window,
    /// `[WINDOW_ROWS]` each. See [`FlashNextModel::window_candidates_dv`].
    dv_ids: DevBuf,
    dv_vals: DevBuf,
    /// PLE stage scratch (1-byte buffers when the model has no PLE stage).
    ple_host: Vec<u16>,
    /// The history (two context tokens, then the positions) of the prompt chunk after the one in flight, set by the backend
    /// before a chunk and handed to [`NgramTable::readahead`] once that chunk's own gather is done.
    ple_ahead: Option<Vec<u32>>,
    ple_packed: DevBuf,
    ple_emb: DevBuf,
    ple_key: DevBuf,
    ple_value: DevBuf,
    ple_sg: DevBuf,
    ple_nb: DevBuf,
    /// QSA batch scratch (1-byte buffers when no layer runs its indexer).
    qsa_qk: DevBuf,
    qsa_q: DevBuf,
    qsa_kraw: DevBuf,
    qsa_scores: DevBuf,
    qsa_sel: DevBuf,
    qsa_sel_n: DevBuf,
    qsa_ws: DevBuf,
    /// MTP head scratch and its device-resident draft chain.
    mtp_streams: DevBuf,
    mtp_xs: DevBuf,
    mtp_xe: DevBuf,
    mtp_h: DevBuf,
    mtp_e: DevBuf,
    chain_pos: DevBuf,
    drafts_dev: DevBuf,
    conf_dev: DevBuf,
    /// One row of zero K and V, and a one-row index, for the MTP cache's row at position 0 (see `zero_mtp_row0`).
    zero_kv: DevBuf,
    one_row: RowIndex,
    /// Drafts after the first one whose probability is below this are not verified.
    mtp_conf: f32,
    /// Where the rows now in `x_streams` (the last window or prefill chunk) lie, one segment per sequence.
    stack: Vec<StackSeg>,
    /// Rows of the last prefill chunk or window whose collapsed trunk rows are still in `x_mixed` (0 once the MTP head
    /// has overwritten them).
    mixed_rows: usize,
    /// The last window, and per slot the rows of it a `commit` keeps until the next forward replays them.
    last_window: Option<RowBatch>,
    pending: BTreeMap<usize, usize>,
    /// Replayable windows and draft chains, and the context the grid of the one being run covers.
    graphs: GraphLru<WindowKey, Graph>,
    mtp_graphs: GraphLru<ChainKey, Graph>,
    /// Windows and chains that ran eagerly, and captures the runtime refused (`graph_stats`).
    graph_eager: u64,
    graph_capture_failures: u64,
    attn_ctx: Option<usize>,
    use_graphs: bool,
    /// The fused hyper-connection pre-mix (`REXL3_FAST=0` takes the reference kernels instead).
    fast: bool,
    /// Whether the QSA indexer runs at all (`REXL3_QSA=0` leaves every attention layer dense).
    qsa: bool,
    /// A page table change made outside a forward that the device table has not seen yet.
    table_dirty: bool,
    /// The host bytes of the per-step uploads queued on `stream`, kept until the stream has run them (see [`put`]).
    stage: HostStage,
    /// Device bytes by category, for [`FlashNextModel::allocated_bytes`].
    bytes_weights: u64,
    bytes_kv: u64,
    bytes_state: u64,
    bytes_scratch: u64,
    /// Grouped MoE prefill scratch (`REXL3_FLASH_NEXT_GROUPED_MOE_PREFILL=1` and a supported shape), sized for
    /// `rows` rows of the exact Flash-Next dims. `None` keeps the CoopMK decode.
    moe_pf: Option<PrefillScratch>,
    /// The grouped prefill's per-layer routed experts (index == trunk layer index): pointer tables into the loaded
    /// weights and the stacked fp16 scales the grouped kernels read. Empty when the path is off; a `None` layer has an
    /// unsupported width layout and falls back to CoopMK for that layer.
    moe_experts: Vec<Option<MoeExperts>>,
    /// The shared expert's big-row scratch of the grouped prefill, and the two fp32 outputs the path works in (the
    /// routed sum, and the scaled shared-expert output), before the single fp32 -> bf16 cast.
    moe_shared_scratch: Option<SharedScratchBig>,
    moe_out_f32: DevBuf,
    shared_out_f32: DevBuf,
    /// The hcg hyper-connection pre-mix (the declared prefill contract): the same `hcx::pre` math as tensor-core
    /// GEMMs on fp16 hi+lo Dekker-split operands. Sized for `rows` rows of the exact Flash-Next dims; `None` keeps
    /// the fp32 `hcx::pre` everywhere (unsupported shape, or allocation refused).
    hcg: bool,
    hcg_scratch: Option<DevBuf>,
}

/// An on-by-default switch: only `0` turns it off.
fn env_on(key: &str) -> bool {
    std::env::var(key).map(|v| v != "0").unwrap_or(true)
}

/// The on-by-default switch that selects the grouped MoE prefill (`MoeExperts::run_prefill`) for Flash-Next.
/// Only an explicit `0` turns it off (a documented opt-out for debugging); unset means on.
fn grouped_moe_switch() -> bool {
    env_on("REXL3_FLASH_NEXT_GROUPED_MOE_PREFILL")
}

/// The declared prefill contract engages when the family shapes qualify for the tensor-core GEMM path
/// (H % 4 == 0, hc >= 1, rank >= 1 — true of Flash-Next). There is no switch; the compensated-fp16 hcg
/// pre-mix is unconditional for tiled prefill on qualifying shapes (the boot log names it as the active
/// contract; decode and GEMV prefill always keep the fp32 `hcx::pre` reference).
fn hcg_applies(h: usize, hc: usize, rank: usize) -> bool {
    h % 4 == 0 && hc >= 1 && rank >= 1
}

/// hcg engages only for tiled prefill: decode (`Mode::Window`) and GEMV prefill keep the fp32 `hcx::pre` path. This is
/// the only place the mode is allowed to decide, so the contract applies for the process but is exercised only in the
/// prefill chunk, not the hot decode token (fp32 all the way there).
fn hcg_for_mode(hcg: bool, mode: Mode) -> bool {
    hcg && matches!(mode, Mode::Prefill(PrefillPath::Tiled))
}

/// The MoE dims the grouped prefill path is built for: hidden 2,560, inter 640, 512 routed experts, top-k 10 (`qwen4_exp`)
/// or hidden 2,048, inter 512, 256 routed experts, top-k 8 (`qwen4_moe`). `scale`/`limit` are unused by the grouped kernels
/// because routing stays on the Qwen `moe_topk_softmax` path (`limit <= 0` disables the SwiGLU clamps). `None` when the shape
/// is outside what the grouped path supports (the caller then keeps the CoopMK decode).
fn flash_next_moe_dims(hidden: usize, interm: usize, experts: usize, topk: usize) -> Option<MoeDims> {
    if hidden % 128 != 0 || interm % 128 != 0 || experts == 0 || experts > 1024 || topk == 0 || topk > 16 || topk > experts {
        return None;
    }
    Some(MoeDims { hidden, inter: interm, experts, topk, scale: 1.0, limit: 0.0 })
}

/// Enabled by default. `0` forces eager windows and MTP chains; capture refusal also falls back to eager.
fn graphs_enabled() -> bool {
    env_on("REXL3_GRAPHS")
}

/// Sizes the model can be built for, checked before a weight is read.
fn check_opts(opts: &ModelOptions) -> Result<(), ModelError> {
    let ModelOptions { slots, kv_pages, max_context, prefill_rows, .. } = *opts;
    if slots == 0 || kv_pages == 0 || max_context == 0 || prefill_rows == 0 {
        return Err(ModelError::Config(format!("{opts:?}: every size must be positive")));
    }
    let cap = gdn::PREFILL_MAX_ROWS.min(attention::MAX_PREFILL_ROWS);
    if prefill_rows > cap {
        return Err(ModelError::Config(format!("a prefill chunk of {prefill_rows} rows is past what the kernels take ({cap})")));
    }
    if max_context > kv_pages * BLOCK_TOKENS {
        return Err(ModelError::Config(format!(
            "a context of {max_context} tokens needs more than the {kv_pages} pages of {BLOCK_TOKENS} the pool holds"
        )));
    }
    Ok(())
}

/// One EXL3 linear of a trunk batch: the decode GEMV for a window and for the prefill of a short prompt, the pinned
/// fixed-algorithm GEMM for every chunk of a longer one. The choice is the mode's, never `m`'s (see [`PrefillPath`]).
#[allow(clippy::too_many_arguments)]
fn lin(
    wt: &Exl3Weights,
    x: &DevBuf,
    y: &mut DevBuf,
    m: usize,
    mode: Mode,
    ws: &mut DevBuf,
    pws: &mut DevBuf,
    st: &Stream,
) -> Result<(), ModelError> {
    match mode {
        Mode::Prefill(PrefillPath::Tiled) => prefill_gemm(wt, x, y, m, Dtype::BF16, pws, st)?,
        Mode::Window | Mode::Prefill(PrefillPath::Gemv) => wt.forward(x, y, m, Dtype::BF16, Dtype::BF16, ws, st)?,
    }
    Ok(())
}

/// The Tiled prefill GEMM of one EXL3 linear: the fused tensor-core chain GEMM (`gb_cuda::glm_p2`, `Variant::Chain`: the input
/// rotation as one light kernel, then one GEMM that decodes the trellis tiles into the MMA's B fragments and applies the output
/// rotation, the scale and the rounding in its epilogue), which is the pinned path's bits (one chain of m16n8k16 MMAs over all of K
/// from +0.0, see `prefill_p2.rs` and `tests/qwen_prefill_fused.rs`); a layer it does not take (not Mul1, or a K/N that is not a
/// multiple of 128) keeps the pinned reconstruct + cublasLt path. `pws` holds the rotated input (`rows * k` fp16 is the first
/// section of the pinned scratch, which `prefill_scratch_need` sizes).
fn prefill_gemm(wt: &Exl3Weights, x: &DevBuf, y: &mut DevBuf, m: usize, dt: Dtype, pws: &mut DevBuf, st: &Stream) -> Result<(), ModelError> {
    if gb_cuda::glm_p2::supported(wt) {
        gb_cuda::glm_p2::linear_variant(wt, x, y, m, dt, dt, pws, gb_cuda::glm_p2::Variant::Chain, 0, st)?;
    } else {
        wt.forward_prefill_pinned(x, y, m, dt, pws, st)?;
    }
    Ok(())
}

/// The MTP head's own two input projections, which run in fp16 over `rows * hc` stack rows. The Tiled prefill arm pins
/// them like any other prefill linear; everywhere else they take the decode GEMV, in slices of its row limit when the
/// stack is wider (the GEMV is row invariant, so the slicing is not a change of function).
#[allow(clippy::too_many_arguments)]
fn lin_f16(
    wt: &Exl3Weights,
    x: &DevBuf,
    y: &mut DevBuf,
    m: usize,
    mode: Mode,
    ws: &mut DevBuf,
    pws: &mut DevBuf,
    st: &Stream,
) -> Result<(), ModelError> {
    if matches!(mode, Mode::Prefill(PrefillPath::Tiled)) {
        prefill_gemm(wt, x, y, m, Dtype::F16, pws, st)?;
        return Ok(());
    }
    // the decode GEMV is row invariant, so a stack wider than its row limit is the same function run in slices (and a
    // slice stays capturable in a graph, which the pinned GEMM is not)
    let mut r0 = 0;
    while r0 < m {
        let n = MAX_DECODE_ROWS.min(m - r0);
        let xs = x.subview(r0 * wt.k * 2, n * wt.k * 2);
        let mut ys = y.subview(r0 * wt.n * 2, n * wt.n * 2);
        wt.forward(&xs, &mut ys, n, Dtype::F16, Dtype::F16, ws, st)?;
        r0 += n;
    }
    Ok(())
}

/// The linears a trunk or MTP batch pushes through `Exl3Weights` (the routed experts go through the MoE kernels'
/// pointer tables instead, so they need none of this scratch).
fn forward_linears(w: &FlashNextWeights) -> Vec<&Exl3Weights> {
    let mut v = Vec::new();
    for layer in w.layers.iter().chain(w.mtp.as_ref().map(|m| &m.layer)) {
        match &layer.mixer {
            MixerWeights::Linear(m) => v.extend([&m.in_proj_qkv, &m.in_proj_z, &m.out_proj]),
            MixerWeights::Full(m) => {
                v.extend([&m.q_proj, &m.k_proj, &m.v_proj, &m.o_proj]);
                if let Some(ix) = &m.indexer {
                    v.push(&ix.qk_proj);
                }
            }
        }
    }
    v
}

type PinnedPrefillShape = (usize, usize, usize, Dtype);

/// Every row count a Tiled prefill can dispatch, retaining activation dtype because trunk and MTP use different buffers.
/// The pinned GEMM itself operates on reconstructed fp16 matrices; dtype is still recorded in diagnostics/tests so the
/// checked inventory mirrors the actual EXL3 calls. MTP's hidden projection sees `hc` stacked rows per token; the
/// embedding projection sees one row per token.
fn pinned_prefill_shapes(
    trunk: &[(usize, usize)],
    mtp_hidden: &[(usize, usize)],
    mtp_embedding: &[(usize, usize)],
    hc: usize,
    rows: usize,
) -> Vec<PinnedPrefillShape> {
    let mut shapes = Vec::new();
    for &(k, n) in trunk {
        shapes.extend((1..=rows).map(|m| (m, k, n, Dtype::BF16)));
    }
    for &(k, n) in mtp_hidden {
        shapes.extend((1..=rows).map(|m| (m * hc, k, n, Dtype::F16)));
    }
    for &(k, n) in mtp_embedding {
        shapes.extend((1..=rows).map(|m| (m, k, n, Dtype::F16)));
    }
    shapes.sort_by_key(|&(m, k, n, dtype)| (m, k, n, dtype as i32));
    shapes.dedup();
    shapes
}

/// Test seam for the loader's fail-closed pinned-GEMM boot gate.
fn run_pinned_prefill_boot<E>(
    shapes: &[PinnedPrefillShape],
    init: impl FnOnce() -> Result<(), E>,
    mut check: impl FnMut(usize, usize, usize, Dtype) -> Result<(), E>,
) -> Result<(), E> {
    init()?;
    for &(m, k, n, dtype) in shapes {
        check(m, k, n, dtype)?;
    }
    Ok(())
}

fn init_pinned_prefill(w: &FlashNextWeights, hc: usize, rows: usize) -> Result<(), ModelError> {
    let trunk = forward_linears(w).into_iter().map(|x| (x.k, x.n)).collect::<Vec<_>>();
    let mtp_hidden = w.mtp.as_ref().map_or_else(Vec::new, |m| vec![(m.fc_hidden.k, m.fc_hidden.n)]);
    let mtp_embedding = w.mtp.as_ref().map_or_else(Vec::new, |m| vec![(m.fc_embedding.k, m.fc_embedding.n)]);
    let shapes = pinned_prefill_shapes(&trunk, &mtp_hidden, &mtp_embedding, hc, rows);
    run_pinned_prefill_boot(
        &shapes,
        || gb_cuda::exl3_linear::prefill_init().map_err(|e| e.to_string()),
        |m, k, n, dtype| gb_cuda::exl3_linear::prefill_pin_check(m, k, n).map_err(|e| {
            format!(
                "the pinned prefill GEMM ({}) does not run a {m} x {k} x {n} {dtype:?} problem here ({e}); row-invariant prefill cannot be guaranteed on this cuBLAS",
                gb_cuda::exl3_linear::prefill_pin_name()
            )
        }),
    )
    .map_err(|e| ModelError::Config(e.to_string()))
}

/// The pinned-prefill scratch a chunk of `rows` rows needs: the widest of every linear it runs (the MTP head's hidden
/// projection takes `rows * hc` stack rows).
fn prefill_scratch_need(w: &FlashNextWeights, hc: usize, rows: usize) -> usize {
    let mut need = 1 << 20;
    for x in forward_linears(w) {
        need = need.max(x.prefill_scratch_bytes(rows));
    }
    if let Some(m) = &w.mtp {
        need = need.max(m.fc_hidden.prefill_scratch_bytes(rows * hc));
        need = need.max(m.fc_embedding.prefill_scratch_bytes(rows));
    }
    need
}

/// The decode workspace: the widest of every linear at the decode kernel's row limit, and of the LM head at a window.
fn decode_scratch_need(w: &FlashNextWeights, window_rows: usize) -> usize {
    let mut need = 1 << 20;
    for x in forward_linears(w) {
        need = need.max(x.workspace_bytes(MAX_DECODE_ROWS));
    }
    if let Some(m) = &w.mtp {
        need = need.max(m.fc_hidden.workspace_bytes(MAX_DECODE_ROWS));
        need = need.max(m.fc_embedding.workspace_bytes(MAX_DECODE_ROWS));
    }
    need.max(w.lm_head.workspace_bytes(window_rows)).max(w.lm_head.workspace_bytes(1))
}

// --- thin safe wrappers over the raw-pointer glue launchers (every argument is a whole device buffer) ---

fn g_embed(
    table: &DevBuf,
    ids: &DevBuf,
    out: &DevBuf,
    rows: usize,
    dim: usize,
    vocab: usize,
    st: &Stream,
) -> Result<(), ModelError> {
    // SAFETY: bf16 table `[vocab, dim]`, i32 ids `[rows]`, bf16 out `[rows, dim]`, all checked by the caller's sizing.
    unsafe { glue::embed(table.ptr().cast_const(), ids.ptr().cast_const(), out.ptr(), rows, dim, vocab, st) }?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn g_small_linear(x: &DevBuf, w: &DevBuf, y: &DevBuf, rows: usize, k: usize, n: usize, st: &Stream) -> Result<(), ModelError> {
    // SAFETY: bf16 x `[rows, k]`, f16 w `[n, k]`, bf16 y `[rows, n]`.
    unsafe {
        // a prefill chunk (many rows) takes the 8-row x 8-column kernel, which leaves the per-row kernel's bits
        // (`small_linear_rows_kernel_is_bit_identical_to_the_per_row_kernel`) and reads each weight row once per 8-row group
        if rows >= SMALL_LINEAR_ROWS_MIN {
            glue::small_linear_f16w_rows(x.ptr().cast_const(), w.ptr().cast_const(), y.ptr(), rows, k, n, st)
        } else {
            glue::small_linear_f16w(x.ptr().cast_const(), w.ptr().cast_const(), y.ptr(), rows, k, n, st)
        }
    }?;
    Ok(())
}

/// Rows from which [`g_small_linear`] runs the many-row kernel (decode windows and short chunks keep the per-row one).
const SMALL_LINEAR_ROWS_MIN: usize = 64;

#[allow(clippy::too_many_arguments)]
fn g_small_linear_pair(
    x: &DevBuf,
    w0: &DevBuf,
    y0: &DevBuf,
    w1: &DevBuf,
    y1: &DevBuf,
    rows: usize,
    k: usize,
    n0: usize,
    n1: usize,
    st: &Stream,
) -> Result<(), ModelError> {
    if rows >= SMALL_LINEAR_ROWS_MIN {
        // a prefill chunk: the pair kernel is the per-row one and would give back what the many-row kernel saves
        g_small_linear(x, w0, y0, rows, k, n0, st)?;
        return g_small_linear(x, w1, y1, rows, k, n1, st);
    }
    // SAFETY: bf16 x `[rows, k]`, f16 w0/w1 `[n0, k]`/`[n1, k]`, bf16 y0/y1 `[rows, n0]`/`[rows, n1]`.
    unsafe {
        glue::small_linear_pair_f16w(
            x.ptr().cast_const(),
            w0.ptr().cast_const(),
            w1.ptr().cast_const(),
            y0.ptr(),
            y1.ptr(),
            rows,
            k,
            n0,
            n1,
            st,
        )
    }?;
    Ok(())
}

/// `out = out * sigmoid(gate)` in place over `n` elements.
fn g_gate_mul(out: &DevBuf, gate: &DevBuf, n: usize, st: &Stream) -> Result<(), ModelError> {
    let p = out.ptr();
    // SAFETY: the kernel reads every element before it writes it, by the same thread, so in place is allowed.
    unsafe { glue::gate_mul(p.cast_const(), gate.ptr().cast_const(), p, n, st) }?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn g_topk(
    logits: &DevBuf,
    rows: usize,
    vocab: usize,
    count: usize,
    ids: &DevBuf,
    vals: &DevBuf,
    ws: &DevBuf,
    st: &Stream,
) -> Result<(), ModelError> {
    // SAFETY: bf16 logits `[rows, vocab]`, i32 ids and f32 vals `[rows, count]`, workspace of the asked size.
    unsafe { glue::topk(logits.ptr().cast_const(), rows, vocab, count, ids.ptr(), vals.ptr(), ws.ptr(), ws.bytes(), st) }?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn g_attn_prep(
    cfg: &AttnPrepCfg,
    q_in: &DevBuf,
    k_in: &DevBuf,
    positions: &DevBuf,
    q_w: &DevBuf,
    k_w: &DevBuf,
    q_out: &DevBuf,
    gate_out: &DevBuf,
    k_out: &DevBuf,
    rows: usize,
    st: &Stream,
) -> Result<(), ModelError> {
    // SAFETY: the shapes `AttnPrepCfg` documents, which this model's buffers are sized for.
    unsafe {
        glue::attn_prep(
            cfg,
            q_in.ptr().cast_const(),
            k_in.ptr().cast_const(),
            positions.ptr().cast_const(),
            q_w.ptr().cast_const(),
            k_w.ptr().cast_const(),
            q_out.ptr(),
            gate_out.ptr(),
            k_out.ptr(),
            rows,
            st,
        )
    }?;
    Ok(())
}

/// A run of a chunk's rows that hold the tower's features instead of token embeddings: rows `src_row..src_row + n` of the image's
/// encoder output (a [`super::vision::FlashNextFeatures`] behind the span) replace chunk rows `dst_row..dst_row + n` of the embedded
/// chunk, before the hyper-connection expand.
pub struct ChunkSplice<'a> {
    pub features: &'a (dyn std::any::Any + Send + Sync),
    pub dst_row: usize,
    pub src_row: usize,
    pub n: usize,
}

impl FlashNextModel {
    /// Load the pack in `dir` (weights through `WeightMap`, the n-gram table, its warm read) and allocate every buffer.
    pub fn load(dir: &Path, opts: ModelOptions) -> Result<Self, ModelError> {
        Self::load_with(dir, opts, true)
    }

    /// [`FlashNextModel::load`], with the MTP head loaded only when `mtp` (a boot that drafts with a DFlash2 draft leaves it on disk).
    pub fn load_with(dir: &Path, opts: ModelOptions, mtp: bool) -> Result<Self, ModelError> {
        let cfg = Self::load_config(dir, &opts)?;
        let w = FlashNextWeights::load_with(dir, &cfg, opts.warm, mtp, |_, _| {})?;
        Self::new(cfg, w, opts)
    }

    /// [`FlashNextModel::load_with`] from the pack in `dir` as the boot has already opened (`pack`) and bound (`map`) it: the weights are
    /// staged from those, not from a new scan of the same headers.
    pub fn load_from(dir: &Path, pack: &Pack, map: &WeightMap, opts: ModelOptions, mtp: bool) -> Result<Self, ModelError> {
        let cfg = Self::load_config(dir, &opts)?;
        let w = FlashNextWeights::load_from(dir, &cfg, pack, map, opts.warm, mtp, |_, _| {})?;
        Self::new(cfg, w, opts)
    }

    /// The pack's config, checked against what the kernels are built for (before any weight is read).
    fn load_config(dir: &Path, opts: &ModelOptions) -> Result<FlashNextConfig, ModelError> {
        check_opts(opts)?;
        let cfg = FlashNextConfig::from_dir(dir).map_err(ModelError::Config)?;
        cfg.check_shapes().map_err(ModelError::Config)?;
        if cfg.rms_norm_eps as f32 != EPS {
            return Err(ModelError::Config(format!(
                "rms_norm_eps {} (the Flash-Next kernels are built for {EPS})",
                cfg.rms_norm_eps
            )));
        }
        Ok(cfg)
    }

    /// The model on already loaded weights (the path the device tests take).
    pub fn new(cfg: FlashNextConfig, w: FlashNextWeights, opts: ModelOptions) -> Result<Self, ModelError> {
        check_opts(&opts)?;
        let ModelOptions { slots, kv_pages, max_context, prefill_rows, .. } = opts;
        let (h, hc, rank) = (cfg.hidden, cfg.hc_streams, cfg.hc_lowrank);
        // the compiled builds this pack's geometry selects; `load_config` has already refused a pack without them
        let attn_shape = cfg.attn_shape();
        let gdn_shape = cfg.gdn_shape();
        let fmoe_kc = cfg.fmoe_kc().ok_or_else(|| ModelError::Config(format!("hidden {h} has no FrostMoE chunk count")))?;
        let (vh, v_dim, conv_dim) = (gdn_shape.value_heads(), gdn_shape.v_dim(), gdn_shape.conv_dim());
        let (ch, pd) = (hc * h, cfg.ple_embed_dim);
        let (top_k, num_experts, interm) = (cfg.experts_per_tok, cfg.experts, cfg.moe_intermediate);
        let (q_dim, kv_dim) = (cfg.heads * cfg.head_dim, cfg.kv_heads * cfg.head_dim);
        let rows = WINDOW_ROWS.max(prefill_rows);
        init_pinned_prefill(&w, hc, prefill_rows)?;
        let lin_layers = cfg.linear_layers();
        let full_layers = cfg.full_layers();
        let max_blocks = max_context.div_ceil(BLOCK_TOKENS);
        let has_mtp = w.mtp.is_some();
        // The exact draft-head prefix: the MTP drafter reads only the first MTP_HEAD_N columns of the shared LM head,
        // so the model owns an exact device copy of those 128-column strips and evaluates only them. The target head is
        // untouched and still used for verification; the strip copy is bit-identical for the columns `pick` reads.
        let draft_lm_head = if has_mtp {
            let nv = draft_head_nv(cfg.vocab);
            check_draft_head_shapes(nv, w.lm_head.n)?;
            let head = w.lm_head.select_strips(&[(0, nv / 128)]).map_err(ModelError::Cuda)?;
            eprintln!(
                "rexl3 event=mtp_exact_prefix enabled=true full_vocab={} draft_vocab={} added_bytes={} precision=unchanged_exl3",
                cfg.vocab,
                nv,
                head.weight_bytes()
            );
            Some(head)
        } else {
            None
        };
        // the planes and the indexer launches go together: with REXL3_QSA=0 the layers attend densely at any context
        let has_qsa = w.has_qsa() && env_on("REXL3_QSA");

        let mut bytes_kv = 0u64;
        let kv = (0..full_layers).map(|_| PagedKv::with_shape(kv_pages, attn_shape)).collect::<Result<Vec<_>, _>>()?;
        for c in &kv {
            bytes_kv += (c.k.bytes() + c.v.bytes()) as u64;
        }
        let mtp_kv = match has_mtp {
            true => {
                let c = PagedKv::with_shape(kv_pages, attn_shape)?;
                bytes_kv += (c.k.bytes() + c.v.bytes()) as u64;
                Some(c)
            }
            false => None,
        };
        // the pooled key planes live in the same pages as K and V
        let planes = if has_qsa { full_layers + has_mtp as usize } else { 0 };
        let qsa_pool =
            (0..planes).map(|_| DevBuf::zeroed(kv_pages * qsa::PAGE_BLOCKS * qsa::DK * 2)).collect::<Result<Vec<_>, _>>()?;
        bytes_kv += qsa_pool.iter().map(|b| b.bytes() as u64).sum::<u64>();

        let pools = FlashNextGdnPools::new(lin_layers, slots, gdn_shape)?;
        let qsa_ring = (0..planes).map(|_| DevBuf::zeroed(slots * QSA_RING * qsa::DK * 2)).collect::<Result<Vec<_>, _>>()?;
        let ple_ring = DevBuf::zeroed(if w.ple.is_some() { slots * PLE_RING * ch * 2 } else { 1 })?;
        let bytes_state = pools.bytes() + qsa_ring.iter().map(|b| b.bytes() as u64).sum::<u64>() + ple_ring.bytes() as u64;

        let pws_bytes = prefill_scratch_need(&w, hc, rows);
        let ws_bytes = decode_scratch_need(&w, WINDOW_ROWS);
        let nb_cap = max_context.div_ceil(qsa::CR);
        let fast = std::env::var("REXL3_FAST").map(|v| v != "0").unwrap_or(true);
        let ple_on = w.ple.is_some();
        let ple_words = w.ple.as_ref().map_or(0, |p| p.table.packed_words());
        let one = |on: bool, n: usize| if on { n } else { 1 };
        let bytes_weights = w.bytes as u64 + draft_lm_head.as_ref().map_or(0, |h| h.weight_bytes() as u64);
        // the weights hold device buffers, which are Send but not Sync: this Arc never crosses a thread, it only lets a
        // layer be borrowed while `run_layer` takes the model mutably
        #[allow(clippy::arc_with_non_send_sync)]
        let w = Arc::new(w);

        let mut moe_pf = if grouped_moe_switch() {
            flash_next_moe_dims(cfg.hidden, cfg.moe_intermediate, cfg.experts, cfg.experts_per_tok)
                .and_then(|dims| PrefillScratch::new(&dims, rows).ok())
        } else {
            None
        };
        if let Some(p) = moe_pf.as_mut() {
            p.use_parallel_plan(true);
        }
        // The grouped prefill's per-layer routed experts and its shared-expert scratch, built when the switch is on and
        // the shape is supported. `MoeExperts::from_exl3` uploads only the stacked fp16 scales the grouped kernels read
        // (construction; the pointer tables reference the weights' own device buffers), so it runs once here, not per chunk.
        let (moe_experts, moe_shared_scratch, moe_out_f32, shared_out_f32) = if moe_pf.is_some() {
            let dims = flash_next_moe_dims(cfg.hidden, cfg.moe_intermediate, cfg.experts, cfg.experts_per_tok)
                .expect("the grouped scratch was allocated, so the shape is supported");
            let shared_inter = w.layers[0].moe.shared_expert.gate.n;
            if w.layers.iter().any(|l| l.moe.shared_expert.gate.n != shared_inter) {
                return Err(ModelError::Config("grouped MoE prefill: layers disagree on the shared-expert width".into()));
            }
            let mut exs = Vec::with_capacity(w.layers.len());
            for l in &w.layers {
                let g: Vec<&Exl3Weights> = l.moe.experts.iter().map(|e| &e.gate).collect();
                let u: Vec<&Exl3Weights> = l.moe.experts.iter().map(|e| &e.up).collect();
                let dn: Vec<&Exl3Weights> = l.moe.experts.iter().map(|e| &e.down).collect();
                // A layer whose width layout the grouped path cannot represent (e.g. split gate/up widths, a per-expert
                // shape mismatch) refuses the layer with `CudaError(1)` (INVALID): it keeps the CoopMK decode instead of
                // failing the boot. Any other error (allocation, fatal) still propagates.
                match MoeExperts::from_exl3(&g, &u, &dn, dims) {
                    Ok(ex) => exs.push(Some(ex)),
                    Err(e) if e.0 == 1 => {
                        eprintln!(
                            "grouped MoE prefill: layer {} has an unsupported mixed-width layout; using CoopMK for it",
                            exs.len()
                        );
                        exs.push(None);
                    }
                    Err(e) => return Err(ModelError::Cuda(e)),
                }
            }
            let ss = SharedScratchBig::new_dims(h, shared_inter, rows).map_err(ModelError::Cuda)?;
            (exs, Some(ss), DevBuf::zeroed(rows * h * 4)?, DevBuf::zeroed(rows * h * 4)?)
        } else {
            (Vec::new(), None, DevBuf::zeroed(1)?, DevBuf::zeroed(1)?)
        };

        // The hcg pre-mix scratch: a ~260 MB per-chunk buffer for the max row count on every qualifying shape
        // (H % 4 == 0, hc and rank positive — true of the family). `None` keeps the fp32 `hcx::pre` path
        // (unsupported shape, or allocation refused).
        let (hcg, hcg_scratch) = if hcg_applies(h, hc, rank) {
            (true, Some(DevBuf::zeroed(hcx::gemm_scratch_bytes(rows, h, hc, rank))?))
        } else {
            (false, None)
        };

        // Programmatic dependent launch (csrc/pdl.cuh): a launch may start while its predecessor still runs and reads the
        // predecessor's writes only after `pdl_wait`. Family bits: 1 the EXL3 chain, 8 the Flash-Next glue, GDN, MoE and attention
        // launches, 16 the hyper-connection pre-mix and hc_post; only timing changes, never a bit. `REXL3_GLM_PDL` (0..31) overrides.
        let pdl = std::env::var("REXL3_GLM_PDL").ok().and_then(|v| v.trim().parse::<i32>().ok()).unwrap_or(9 | 16) & 31;
        gb_cuda::exl3_linear::set_pdl_mask(pdl).map_err(|e| ModelError::Config(format!("pdl mask: {e}")))?;
        let mut m = Self {
            attn_shape,
            gdn_shape,
            fmoe_kc,
            stream: Stream::new_nonblocking()?,
            kv,
            mtp_kv,
            qsa_pool,
            qsa_ring,
            pools,
            ple_ring,
            ple_tok: TokContext::new(slots),
            kv_tab: KvTables::new(kv_pages, slots, max_blocks),
            table: BlockTable::from_host(&vec![Vec::new(); slots], max_blocks)?,
            mtp_done: BTreeMap::new(),

            rows,
            rowidx: RowIndex { slot: DevBuf::zeroed_view(rows * 4)?, pos: DevBuf::zeroed_view(rows * 4)?, rows },
            ids: DevBuf::zeroed(rows * 4)?,
            positions: DevBuf::zeroed(rows * 4)?,
            rope3: DevBuf::zeroed(rows * 12)?,
            blk3: DevBuf::zeroed(rows * 12)?,
            rope_delta: vec![0; slots],
            blk3_lead: None,
            seq_start: DevBuf::zeroed((slots + 1) * 4)?,
            seq_slot: DevBuf::zeroed(slots * 4)?,
            keep: DevBuf::zeroed((slots + 1) * 4)?,
            x_streams: DevBuf::zeroed_view(rows * ch * 4)?,
            x_mixed: DevBuf::zeroed_view(rows * h * 2)?,
            x_normed: DevBuf::zeroed(one(!fast, rows * ch * 4))?,
            low_buf: DevBuf::zeroed(one(!fast, rows * rank * 4))?,
            inj_attn: DevBuf::zeroed(rows * hc * 4)?,
            inj_mlp: DevBuf::zeroed(rows * hc * 4)?,
            block_out: DevBuf::zeroed(rows * h * 2)?,
            mixer_out: DevBuf::zeroed_view(rows * q_dim.max(v_dim) * 2)?,
            router_logits: DevBuf::zeroed(rows * num_experts * 2)?,
            topk_indices: DevBuf::zeroed(rows * (top_k + 1) * 4)?,
            topk_weights: DevBuf::zeroed(rows * (top_k + 1) * 4)?,
            act_workspace: DevBuf::zeroed(fn_moe::coopmk_workspace_bytes(rows, top_k + 1, interm))?,
            moe_out: DevBuf::zeroed(rows * h * 2)?,
            sh_gate_scalar: DevBuf::zeroed(rows * 2)?,
            qkv: DevBuf::zeroed(rows * (2 * q_dim).max(conv_dim) * 2)?,
            z: DevBuf::zeroed(rows * v_dim * 2)?,
            ga: DevBuf::zeroed(rows * vh * 2)?,
            gb: DevBuf::zeroed(rows * vh * 2)?,
            fk: DevBuf::zeroed(rows * kv_dim * 2)?,
            fv: DevBuf::zeroed(rows * kv_dim * 2)?,
            fq: DevBuf::zeroed_view(rows * q_dim * 2)?,
            fk2: DevBuf::zeroed(rows * kv_dim * 2)?,
            fgate: DevBuf::zeroed(rows * q_dim * 2)?,
            ws: DevBuf::zeroed(ws_bytes)?,
            prefill_ws: DevBuf::zeroed(pws_bytes)?,
            gdn_prefill_ws: DevBuf::zeroed(gdn::prefill_workspace_bytes_shaped(gdn_shape, rows))?,
            attn_ws: DevBuf::zeroed(attention::decode_workspace_bytes_for(attn_shape, WINDOW_ROWS, max_context))?,
            fmoe_ws: fmoe::workspace(WINDOW_ROWS, top_k, h, interm, fmoe_kc)?,
            hcx_scratch: DevBuf::zeroed(hcx::scratch_bytes(hc, rank))?,
            win_qkv: (0..lin_layers).map(|_| DevBuf::zeroed(WINDOW_ROWS * conv_dim * 2)).collect::<Result<Vec<_>, _>>()?,
            recs_pool: [
                (0..lin_layers).map(|_| Record::alloc_shaped(WINDOW_ROWS, gdn_shape)).collect::<Result<Vec<_>, _>>()?,
                (0..lin_layers).map(|_| Record::alloc_shaped(WINDOW_ROWS, gdn_shape)).collect::<Result<Vec<_>, _>>()?,
            ],
            owed_keep: DevBuf::zeroed((slots + 1) * 4)?,
            owed_row0: DevBuf::zeroed((slots + 1) * 4)?,
            owed_seq_slot: DevBuf::zeroed((slots + 1) * 4)?,
            owed_pending: false,
            owed_n_seq: 0,
            owed_rows: 0,
            owed_slots: Vec::new(),
            window_par: false,
            logits: DevBuf::zeroed(WINDOW_ROWS * cfg.vocab * 2)?,
            topk_ws: DevBuf::zeroed(glue::topk_workspace_bytes(WINDOW_ROWS, cfg.vocab, MAX_CANDIDATES))?,
            topk_ids: DevBuf::zeroed(WINDOW_ROWS * MAX_CANDIDATES * 4)?,
            topk_vals: DevBuf::zeroed(WINDOW_ROWS * MAX_CANDIDATES * 4)?,
            dv_ids: DevBuf::zeroed(WINDOW_ROWS * 4)?,
            dv_vals: DevBuf::zeroed(WINDOW_ROWS * 4)?,
            ple_host: Vec::new(),
            ple_ahead: None,
            ple_packed: DevBuf::zeroed(one(ple_on, rows * ple_words * 2))?,
            ple_emb: DevBuf::zeroed(one(ple_on, rows * pd * 2))?,
            ple_key: DevBuf::zeroed(one(ple_on, rows * ch * 2))?,
            ple_value: DevBuf::zeroed(one(ple_on, rows * h * 2))?,
            ple_sg: DevBuf::zeroed(one(ple_on, rows * hc * 4))?,
            ple_nb: DevBuf::zeroed(one(ple_on, rows * ch * 2))?,
            qsa_qk: DevBuf::zeroed(one(has_qsa, rows * qsa::QK * 2))?,
            qsa_q: DevBuf::zeroed_view(one(has_qsa, rows * qsa::N_HEADS * qsa::DK * 2))?,
            qsa_kraw: DevBuf::zeroed(one(has_qsa, rows * qsa::DK * 2))?,
            qsa_scores: DevBuf::zeroed(one(has_qsa, QSA_SLAB.max(WINDOW_ROWS) * nb_cap * 4))?,
            qsa_sel: DevBuf::zeroed_view(one(has_qsa, rows * qsa::TOPK * 4))?,
            qsa_sel_n: DevBuf::zeroed_view(one(has_qsa, rows * 4))?,
            qsa_ws: DevBuf::zeroed(one(
                has_qsa,
                qsa::attend_workspace_bytes_for(attn_shape, rows, 1).max(qsa::attend_workspace_bytes_for(
                    attn_shape,
                    WINDOW_ROWS,
                    qsa::WINDOW_PARTS,
                )),
            ))?,
            mtp_streams: DevBuf::zeroed_view(one(has_mtp, rows * ch * 4))?,
            mtp_xs: DevBuf::zeroed_view(one(has_mtp, rows * ch * 2))?,
            mtp_xe: DevBuf::zeroed_view(one(has_mtp, rows * h * 2))?,
            mtp_h: DevBuf::zeroed_view(one(has_mtp, rows * ch * 2))?,
            mtp_e: DevBuf::zeroed_view(one(has_mtp, rows * h * 2))?,
            chain_pos: DevBuf::zeroed(MTP_MAX_SEQS * MAX_DRAFTS * 4)?,
            drafts_dev: DevBuf::zeroed(MTP_MAX_SEQS * MAX_DRAFTS * 4)?,
            conf_dev: DevBuf::zeroed(MTP_MAX_SEQS * MAX_DRAFTS * 4)?,
            zero_kv: DevBuf::zeroed(one(has_mtp, KvHeads::Two.token_elems() * 2))?,
            one_row: RowIndex { slot: DevBuf::zeroed(4)?, pos: DevBuf::zeroed(4)?, rows: 1 },
            mtp_conf: std::env::var("REXL3_MTP_CONF").ok().and_then(|v| v.parse().ok()).unwrap_or(0.60),
            stack: Vec::new(),
            mixed_rows: 0,
            last_window: None,
            pending: BTreeMap::new(),
            dflash: None,
            graphs: GraphLru::new(WINDOW_GRAPH_CAP),
            mtp_graphs: GraphLru::new(CHAIN_GRAPH_CAP),
            graph_eager: 0,
            graph_capture_failures: 0,
            attn_ctx: None,
            use_graphs: graphs_enabled(),
            fast,
            qsa: has_qsa,
            moe_pf,
            moe_experts,
            moe_shared_scratch,
            moe_out_f32,
            shared_out_f32,
            hcg,
            hcg_scratch,
            draft_lm_head,
            table_dirty: false,
            stage: HostStage::new(),
            bytes_weights,
            bytes_kv,
            bytes_state,
            bytes_scratch: 0,
            w,
            cfg,
            opts,
        };
        m.bytes_scratch = m.scratch_bytes();
        // every buffer above was zeroed (`DevBuf::zeroed`: an asynchronous `cudaMemset`) or written (the empty page table, the
        // weights) on the legacy default stream, which the model's non-blocking stream does not wait for: settle them once
        // here, so no kernel of the first step can run before them or have its output zeroed after it
        gb_cuda::rt::device_sync()?;
        Ok(m)
    }

    pub fn vocab_size(&self) -> usize {
        self.cfg.vocab
    }

    pub fn has_mtp(&self) -> bool {
        self.w.mtp.is_some()
    }

    /// Start a sequence in `slot`: zero its recurrent state, drop its pages and MTP progress.
    pub fn begin_slot(&mut self, slot: usize) -> Result<(), ModelError> {
        if slot >= self.opts.slots {
            return Err(ModelError::Request(format!("slot {slot} of {}", self.opts.slots)));
        }
        self.flush()?;
        self.mtp_done.remove(&slot);
        self.pending.remove(&slot);
        self.rope_delta[slot] = 0;
        self.dflash_begin(slot);
        self.stack.clear();
        self.mixed_rows = 0;
        self.pools.reset_slot(slot, &self.stream)?;
        let ch = self.cfg.hc_streams * self.cfg.hidden;
        if self.w.ple.is_some() {
            let (off, len) = (slot * PLE_RING * ch * 2, PLE_RING * ch * 2);
            self.ple_ring.memset_range_async(off, len, 0, &self.stream)?;
        }
        let (off, len) = (slot * QSA_RING * qsa::DK * 2, QSA_RING * qsa::DK * 2);
        for r in self.qsa_ring.iter_mut() {
            r.memset_range_async(off, len, 0, &self.stream)?;
        }
        self.kv_tab.release(slot);
        self.upload_table()?;
        self.sync()?;
        Ok(())
    }

    /// End the sequence in `slot` and give back its pages.
    pub fn end_slot(&mut self, slot: usize) {
        self.pending.remove(&slot);
        self.mtp_done.remove(&slot);
        if slot < self.opts.slots {
            self.kv_tab.release(slot);
            self.rope_delta[slot] = 0;
            self.table_dirty = true;
        }
    }

    /// Set the slot's rope delta (rope position minus cache index of its later rows): the offset interleaved M-RoPE leaves after a
    /// prompt with images (`mrope::positions`' `next - n`), set when that prompt completes and 0 for a text-only sequence.
    pub fn set_rope_delta(&mut self, slot: usize, delta: i32) -> Result<(), ModelError> {
        match self.rope_delta.get_mut(slot) {
            Some(d) => {
                *d = delta;
                Ok(())
            }
            None => Err(ModelError::Request(format!("slot {slot} of {}", self.opts.slots))),
        }
    }

    /// One prefill chunk of ONE sequence (`b`: rows of one slot at consecutive positions). `path` is
    /// `PrefillPath::for_prompt(total)` of the whole prompt, the same for every chunk of it. Candidates of the chunk's
    /// last row when `want` is set.
    pub fn prefill_chunk(
        &mut self,
        b: &RowBatch,
        path: PrefillPath,
        want: Option<usize>,
    ) -> Result<Option<Candidates>, ModelError> {
        if b.n_seq() != 1 {
            return Err(ModelError::Request(format!("a prefill chunk is one sequence, got {}", b.n_seq())));
        }
        if b.rows == 0 || b.rows > self.opts.prefill_rows {
            return Err(ModelError::Request(format!(
                "a prefill chunk takes 1..={} rows, got {}",
                self.opts.prefill_rows, b.rows
            )));
        }
        if path == PrefillPath::Gemv && b.rows > PrefillPath::GEMV_MAX_PROMPT {
            return Err(ModelError::Request(format!(
                "a prefill on the GEMV path takes at most {} rows, got {}",
                PrefillPath::GEMV_MAX_PROMPT,
                b.rows
            )));
        }
        self.prefill_chunk_mm(b, path, want, &[])
    }

    /// [`FlashNextModel::prefill_chunk`] for a chunk that carries images: `b.rope3` holds the interleaved M-RoPE triples of its rows when
    /// the chunk touches an image (`mrope::positions` over the whole prompt), and `splice` replaces the image tokens' embedding rows with
    /// the tower's features before the first layer.
    pub fn prefill_chunk_mm(
        &mut self,
        b: &RowBatch,
        path: PrefillPath,
        want: Option<usize>,
        splice: &[ChunkSplice<'_>],
    ) -> Result<Option<Candidates>, ModelError> {
        if b.parents.is_some() {
            return Err(ModelError::Request("a Flash-Next prefill chunk is a plain text chain".into()));
        }
        for op in splice {
            if op.dst_row + op.n > b.rows {
                return Err(ModelError::Request("a feature splice outside the chunk".into()));
            }
        }
        self.forward(b, Mode::Prefill(path), splice)?;
        self.note_stack(b);
        self.mixed_rows = b.rows;
        self.dflash_prefill_chunk(b.seq_slot[0] as usize, b.positions[0] as usize, b.rows)?;
        let Some(count) = want else { return Ok(None) };
        self.candidates_of_last_row(b.rows, count)
    }

    /// A decode / verify window over one or more sequences: candidates for every row. The window's recurrent state is
    /// committed by [`FlashNextModel::commit`] + the next forward (or [`FlashNextModel::flush`]).
    pub fn window_candidates(&mut self, b: &RowBatch, count: usize) -> Result<Candidates, ModelError> {
        if count == 0 || count > MAX_CANDIDATES {
            return Err(ModelError::Request(format!("candidate count must be 1..={MAX_CANDIDATES}, got {count}")));
        }
        if b.rows == 0 || b.rows > WINDOW_ROWS {
            return Err(ModelError::Request(format!("a window takes 1..={WINDOW_ROWS} rows, got {}", b.rows)));
        }
        if b.parents.is_some() {
            return Err(ModelError::Request("a Flash-Next window of trees is not built".into()));
        }
        let rows = b.rows;
        // commit the previous window: deferred into this window's graph when the sequences match (gdn::window_owed),
        // eagerly otherwise
        let owed = self.prepare_owed_for_window(b)?;
        self.last_window = Some(b.clone());
        self.dflash_new_window();
        self.prepare_batch(b)?;
        self.prepare_ple(b)?;
        self.note_stack(b);
        let live = Self::live_of(b);
        let key = WindowKey::for_batch_owed(
            b,
            count,
            AttnGrid::cover(live, self.opts.max_context),
            self.graph_features(),
            owed,
            self.window_par,
        );
        self.run_graph(Self::window_graphs, key, live, |m| m.window_body(b, count, owed))?;
        if owed {
            self.owed_pending = false;
        }
        // the completed window's record is now the one a future deferred commit owes; toggle the record parity (the
        // sets are fixed allocations and the graph key carries the parity, so replayed graphs keep consistent pointers)
        self.window_par = !self.window_par;
        self.mixed_rows = rows;
        self.sync()?;
        let mut ids = vec![0i32; rows * count];
        let mut vals = vec![0.0f32; rows * count];
        self.topk_ids.download(&mut ids)?;
        self.topk_vals.download(&mut vals)?;
        Ok(Candidates { rows, count, ids, vals })
    }

    /// The device-side greedy verification window: the same graph as [`FlashNextModel::window_candidates`]
    /// runs, but instead of downloading the whole `[rows, count]` candidate table, the argmax column is
    /// packed on the device (`gb_cuda::qfn_verify::greedy_gather`) and only `[rows]` ids + values come
    /// back: `Candidates { count: 1 }` whose single candidate of each row is the greedy winner (ties by
    /// lowest id, exactly the `glue::topk` order `try_choose` resolves). A row with a NaN candidate comes
    /// back with a NaN value, exactly like the full download would show it.
    ///
    /// The gather is always on: there is no switch, and the genuine readback syncs of the window stay
    /// (this only swaps a full candidate-table download for the packed argmax column). Device errors are
    /// surfaced the same way (the backend turns them into NaN rows).
    pub fn window_candidates_dv(&mut self, b: &RowBatch, count: usize) -> Result<Option<Candidates>, ModelError> {
        if count == 0 || count > MAX_CANDIDATES {
            return Err(ModelError::Request(format!("candidate count must be 1..={MAX_CANDIDATES}, got {count}")));
        }
        if b.rows == 0 || b.rows > WINDOW_ROWS {
            return Err(ModelError::Request(format!("a window takes 1..={WINDOW_ROWS} rows, got {}", b.rows)));
        }
        if b.parents.is_some() {
            return Err(ModelError::Request("a Flash-Next window of trees is not built".into()));
        }
        let rows = b.rows;
        // commit the previous window: deferred into this window's graph when the sequences match (gdn::window_owed),
        // eagerly otherwise
        let owed = self.prepare_owed_for_window(b)?;
        self.last_window = Some(b.clone());
        self.dflash_new_window();
        self.prepare_batch(b)?;
        self.prepare_ple(b)?;
        self.note_stack(b);
        let live = Self::live_of(b);
        let key = WindowKey::for_batch_owed(
            b,
            count,
            AttnGrid::cover(live, self.opts.max_context),
            self.graph_features(),
            owed,
            self.window_par,
        );
        self.run_graph(Self::window_graphs, key, live, |m| m.window_body(b, count, owed))?;
        if owed {
            self.owed_pending = false;
        }
        // the completed window's record is now the one a future deferred commit owes; toggle the record parity (the
        // sets are fixed allocations and the graph key carries the parity, so replayed graphs keep consistent pointers)
        self.window_par = !self.window_par;
        self.mixed_rows = rows;
        self.sync()?;
        // the window's top-k table is on the device: pack its argmax column and read back only that
        unsafe {
            qfn_verify::greedy_gather(
                &self.topk_ids,
                &self.topk_vals,
                count,
                rows,
                &mut self.dv_ids,
                &mut self.dv_vals,
                &self.stream,
            )
        }
        .map_err(ModelError::Cuda)?;
        // the gather is asynchronous on the stream: sync before the readback, exactly like the full-table
        // path syncs before its downloads (`window_candidates`). Without it the synchronous memcpys below
        // race the launch and read stale dv buffers.
        self.sync()?;
        let mut ids = vec![0i32; rows];
        let mut vals = vec![0.0f32; rows];
        self.dv_ids.download_range(0, &mut ids)?;
        self.dv_vals.download_range(0, &mut vals)?;
        static DV_FIRST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !DV_FIRST.swap(true, std::sync::atomic::Ordering::Relaxed) {
            eprintln!("[qfn-dv] device-side greedy gather engaged: rows={rows}, candidates_per_row={count}");
        }
        Ok(Some(Candidates { rows, count: 1, ids, vals }))
    }

    /// The raw bf16 LM-head logits `[n, vocab]` of rows `first..first + n` of the last prefill chunk or window, whose
    /// collapsed trunk rows are still on the device, into `out[..n * vocab]`. At most [`WINDOW_ROWS`] rows a call, so an
    /// all-position parity test reads a long chunk in slices with bounded host memory. Call it before the MTP head runs:
    /// the head overwrites those rows, and asking for them afterwards is refused. Reads no per-slot state, writes none.
    pub fn last_rows_logits(&mut self, first: usize, n: usize, out: &mut [u16]) -> Result<(), ModelError> {
        let (h, vocab) = (self.cfg.hidden, self.cfg.vocab);
        if n == 0 || n > WINDOW_ROWS || first + n > self.mixed_rows {
            return Err(ModelError::Request(format!(
                "rows {first}..{} of the last chunk: it left {} rows, and a call reads 1..={WINDOW_ROWS}",
                first + n,
                self.mixed_rows
            )));
        }
        if out.len() < n * vocab {
            return Err(ModelError::Request(format!("{} logits for {n} rows of {vocab}", out.len())));
        }
        let x = self.x_mixed.subview(first * h * 2, n * h * 2);
        self.w.lm_head.forward(&x, &mut self.logits, n, Dtype::BF16, Dtype::BF16, &mut self.ws, &self.stream)?;
        self.sync()?;
        self.logits.download_range(0, &mut out[..n * vocab])?;
        Ok(())
    }

    /// The log-probability records of the first `chosen.len()` rows of the last prefill chunk, appended to `out`: each row
    /// is reduced on the device to its log-sum-exp, the logit of token `chosen[r]` (-1: none) and its top `out.k` logits
    /// (`gb_cuda::logprob`), and only those are read back. The head runs in pieces of [`WINDOW_ROWS`] rows as in
    /// [`FlashNextModel::last_rows_logits`] (the decode head is row invariant, so the pieces do not matter), with the same
    /// rule: call it before the MTP head runs. Reads no per-slot state, writes none.
    pub fn chunk_row_records(&mut self, chosen: &[i32], out: &mut gb_engine::score::RowRecords) -> Result<(), ModelError> {
        let (h, vocab, k) = (self.cfg.hidden, self.cfg.vocab, out.k);
        if chosen.len() > self.mixed_rows || k == 0 || k > logprob::MAX_TOP || k > vocab {
            return Err(ModelError::Request(format!(
                "a readout of {} rows with the top {k} of {vocab}: the last chunk left {} rows",
                chosen.len(),
                self.mixed_rows
            )));
        }
        // the candidate buffers hold `MAX_CANDIDATES` entries a window row: the chosen ids go in front of the top ids, the
        // normalisers behind the top values
        const { assert!(logprob::MAX_TOP + 2 <= MAX_CANDIDATES) };
        let (ids_at, norm_at) = (WINDOW_ROWS * 4, WINDOW_ROWS * logprob::MAX_TOP * 4);
        let mut at = 0;
        while at < chosen.len() {
            let n = (chosen.len() - at).min(WINDOW_ROWS);
            put(&mut self.stage, &mut self.topk_ids, &chosen[at..at + n], &self.stream)?;
            let x = self.x_mixed.subview(at * h * 2, n * h * 2);
            self.w.lm_head.forward(&x, &mut self.logits, n, Dtype::BF16, Dtype::BF16, &mut self.ws, &self.stream)?;
            // SAFETY: bf16 logits `[n, vocab]`; i32 chosen `[n]` at the front of the ids buffer and the top ids behind it; the
            // top values at the front of the values buffer and the `[n, 2]` normalisers behind them; the top-k workspace.
            unsafe {
                logprob::rows(
                    self.logits.ptr().cast_const(),
                    n,
                    vocab,
                    vocab,
                    k,
                    self.topk_ids.ptr().cast_const(),
                    self.topk_vals.ptr_at(norm_at),
                    self.topk_ids.ptr_at(ids_at),
                    self.topk_vals.ptr(),
                    self.topk_ws.ptr(),
                    self.topk_ws.bytes(),
                    &self.stream,
                )
            }?;
            self.sync()?;
            let (mut norm, mut ids, mut vals) = (vec![0f32; n * 2], vec![0i32; n * k], vec![0f32; n * k]);
            self.topk_vals.download_range(norm_at, &mut norm)?;
            self.topk_ids.download_range(ids_at, &mut ids)?;
            self.topk_vals.download_range(0, &mut vals)?;
            out.lse.extend(norm.chunks_exact(2).map(|p| p[0]));
            out.chosen.extend(norm.chunks_exact(2).map(|p| p[1]));
            out.top_ids.extend(ids.iter().map(|&t| t as u32));
            out.top_logits.extend(vals);
            at += n;
        }
        Ok(())
    }

    /// The full-vocabulary logits of the last row of the last prefill chunk, widened to f32 ([`FlashNextModel::last_rows_logits`]).
    pub fn chunk_last_row_logits(&mut self) -> Result<Vec<f32>, ModelError> {
        let mut row = vec![0u16; self.cfg.vocab];
        self.last_rows_logits(self.mixed_rows.saturating_sub(1), 1, &mut row)?;
        Ok(row.into_iter().map(|v| f32::from_bits((v as u32) << 16)).collect())
    }

    /// Keep the first `keep` rows of `slot`'s last window.
    pub fn commit(&mut self, slot: usize, keep: usize) {
        self.pending.insert(slot, keep);
    }

    /// Apply pending commits now (before anything reads a slot's state). A deferred state commit (see
    /// [`FlashNextModel::prepare_owed_for_window`]) that no window consumed is applied eagerly first.
    pub fn flush(&mut self) -> Result<(), ModelError> {
        if self.owed_pending {
            self.apply_owed_state()?;
        }
        // the draft's context takes the kept rows before the window is consumed (once per window and slot)
        self.dflash_absorb_pending()?;
        if self.pending.is_empty() {
            return Ok(());
        }
        let Some(win) = self.last_window.take() else {
            self.pending.clear();
            return Ok(());
        };
        let keep: Vec<i32> =
            win.seq_slot.iter().map(|&sl| self.pending.get(&(sl as usize)).copied().unwrap_or(0) as i32).collect();
        self.pending.clear();
        put(&mut self.stage, &mut self.keep, &keep, &self.stream)?;
        // the window's own index arrays (a draft chain may have rewritten them since): the commit replays exactly its rows
        put(&mut self.stage, &mut self.seq_start, &win.seq_start, &self.stream)?;
        put(&mut self.stage, &mut self.seq_slot, &win.seq_slot, &self.stream)?;
        let batch = Batch {
            seq_start: &self.seq_start,
            slot: &self.seq_slot,
            n_seq: win.n_seq(),
            rows: win.rows,
            n_slots: self.pools.slots,
        };
        let prev = 1 - self.window_par as usize;
        for li in 0..self.recs_pool[prev].len() {
            gdn::commit(
                &self.stream,
                &self.recs_pool[prev][li],
                &self.win_qkv[li],
                &mut self.pools.s[li],
                &mut self.pools.conv[li],
                &batch,
                &self.keep,
            )?;
        }
        self.sync()?;
        Ok(())
    }

    /// Apply a deferred state commit now (the S half of the commit the previous window still owes), replaying the
    /// owed rows of each sequence from the previous window's record. Used when no window consumed the defer (a prefill
    /// or a window over a different batch) or when the defer is explicitly abandoned.
    fn apply_owed_state(&mut self) -> Result<(), ModelError> {
        if !self.owed_pending {
            return Ok(());
        }
        let batch = Batch {
            seq_start: &self.owed_row0,
            slot: &self.owed_seq_slot,
            n_seq: self.owed_n_seq,
            rows: self.owed_rows,
            n_slots: self.pools.slots,
        };
        let prev = 1 - self.window_par as usize;
        for li in 0..self.recs_pool[prev].len() {
            gdn::commit_state(&self.stream, &self.recs_pool[prev][li], &mut self.pools.s[li], &batch, &self.owed_keep)?;
        }
        self.owed_pending = false;
        Ok(())
    }

    /// The single place a window's commit is either deferred into the window's own graph (`gdn::window_owed`,
    /// which replays the accepted rows while it reads S for the window: S is read once and written once per round
    /// instead of read by the window and read and written again by a separate commit pass) or run eagerly.
    /// Returns whether the commit was deferred (the window must run with `owed = true`).
    ///
    /// The deferred commit is only safe when the new window's sequences are exactly the previous window's (same
    /// per-sequence slots and order; the row counts may differ). Otherwise the commit runs eagerly here.
    fn prepare_owed_for_window(&mut self, b: &RowBatch) -> Result<bool, ModelError> {
        if self.owed_pending {
            // a defer from an earlier round was never consumed: apply it before anything else
            self.apply_owed_state()?;
        }
        self.dflash_absorb_pending()?;
        if self.pending.is_empty() {
            return Ok(false);
        }
        let Some(win) = self.last_window.as_ref() else {
            self.pending.clear();
            return Ok(false);
        };
        if win.n_seq() != b.n_seq() || win.seq_slot != b.seq_slot {
            // the window batch differs from the committed window's: eager commit, no defer
            self.flush()?;
            return Ok(false);
        }
        let keep: Vec<i32> =
            win.seq_slot.iter().map(|&sl| self.pending.get(&(sl as usize)).copied().unwrap_or(0) as i32).collect();
        self.pending.clear();
        put(&mut self.stage, &mut self.owed_keep, &keep, &self.stream)?;
        put(&mut self.stage, &mut self.owed_row0, &win.seq_start, &self.stream)?;
        put(&mut self.stage, &mut self.owed_seq_slot, &win.seq_slot, &self.stream)?;
        let batch = Batch {
            seq_start: &self.owed_row0,
            slot: &self.owed_seq_slot,
            n_seq: win.n_seq(),
            rows: win.rows,
            n_slots: self.pools.slots,
        };
        // the conv half runs now: the next window's `pre` reads the conv pool before the window kernel starts
        for li in 0..self.win_qkv.len() {
            gdn::commit_conv_shaped(
                self.gdn_shape,
                &self.stream,
                &self.win_qkv[li],
                &mut self.pools.conv[li],
                &batch,
                &self.owed_keep,
            )?;
        }
        self.owed_pending = true;
        self.owed_n_seq = win.n_seq();
        self.owed_rows = win.rows;
        self.owed_slots = win.seq_slot.clone();
        Ok(true)
    }

    /// After a prefill chunk of `slot` at `first..first + chunk.len()`: the MTP head over every row whose next token is
    /// known (`next`: the token after the chunk, if the prompt continues). Updates `mtp_done`.
    pub fn mtp_after_prefill(
        &mut self,
        slot: usize,
        first: usize,
        chunk: &[u32],
        next: Option<u32>,
        path: PrefillPath,
    ) -> Result<(), ModelError> {
        if !self.has_mtp() || chunk.is_empty() {
            return Ok(());
        }
        let mut ids: Vec<u32> = chunk[1..].to_vec();
        if let Some(t) = next {
            ids.push(t);
        }
        let b = RowBatch::from_requests(&[RowRequest { slot, first_position: (first + 1) as u64, tokens: ids }]);
        self.mtp_after_prefill_batch(slot, first, b, path)
    }

    /// The MTP head over the rows of `b` (positions `first + 1 ..`), which must still be the trunk's last chunk in `slot`.
    fn mtp_after_prefill_batch(
        &mut self,
        slot: usize,
        first: usize,
        b: RowBatch,
        path: PrefillPath,
    ) -> Result<(), ModelError> {
        let rows = b.rows;
        // the head reads the trunk's stack, which must still hold exactly this chunk
        let Some(seg) = self.stack.iter().find(|s| s.slot == slot && s.pos0 == first && s.rows >= rows).copied().filter(|_| rows > 0)
        else {
            return Ok(());
        };
        if !self.mtp_done.contains_key(&slot) {
            self.zero_mtp_row0(slot)?;
        }
        self.prepare_batch(&b)?;
        let mode = Mode::Prefill(path);
        // The stateless prefill body is the only path for supported prefill calls: it writes the persistent MTP KV
        // and QSA indexer state, skipping the head's attention output / MoE / collapse / LM head, which the draft
        // chain re-derives from trunk rows (and falls back to the full `mtp_body` for unsupported mixer/mode).
        self.mtp_prefill_body(&b, StackSrc::Trunk(seg.row0), mode)?;
        self.sync()?;
        self.mtp_done.insert(slot, first + rows);
        Ok(())
    }

    /// [`FlashNextModel::mtp_after_prefill`] for a chunk with images: `rope` is the (rope triples, block triples) of the head's rows, whose
    /// blocks can start before them (the head runs one position into the chunk).
    pub fn mtp_after_prefill_mm(
        &mut self,
        slot: usize,
        first: usize,
        chunk: &[u32],
        next: Option<u32>,
        path: PrefillPath,
        rope: (&[i32], &[i32]),
    ) -> Result<(), ModelError> {
        if !self.has_mtp() || chunk.is_empty() {
            return Ok(());
        }
        let rows = chunk.len() - 1 + next.is_some() as usize;
        if rows == 0 {
            return Ok(());
        }
        self.blk3_lead = Some(rope.1.to_vec());
        let mut ids: Vec<u32> = chunk[1..].to_vec();
        if let Some(t) = next {
            ids.push(t);
        }
        let b = RowBatch { rope3: Some(rope.0.to_vec()), ..RowBatch::from_requests(&[RowRequest { slot, first_position: (first + 1) as u64, tokens: ids }]) };
        self.mtp_after_prefill_batch(slot, first, b, path)
    }

    /// Up to `k` MTP drafts for `slot`, whose history is `tokens` (the last one not yet run through the trunk): the one-sequence
    /// form of [`FlashNextModel::mtp_propose_batch`].
    pub fn mtp_propose(&mut self, slot: usize, tokens: &[u32], k: usize) -> Result<Vec<u32>, ModelError> {
        Ok(self.mtp_propose_batch(&[MtpAsk { slot, tokens, k }])?.pop().flatten().map(|d| d.0).unwrap_or_default())
    }

    /// Drafts for up to [`MTP_MAX_SEQS`] sequences in one chain, each with the head's probability of every draft it keeps (the first is
    /// always kept; the engine's budget reads the probabilities to decide how many ride the window). A sequence the chain does not
    /// carry (its trunk rows are not on the stack, it has no catch-up rows, it is past the window or the context, or it is the fifth)
    /// gets `None` and the engine's own drafter. The head first catches up on every trunk row still in `x_streams` it has not seen
    /// (each paired with the token that followed it), then chains on its own output with the token and position of every step staged
    /// on the device, so the whole chain is one replayable graph and one host read; every sequence runs the longest ask's steps and
    /// keeps its own first `k` drafts. Drafts after the first one below `REXL3_MTP_CONF` are dropped.
    pub fn mtp_propose_batch(&mut self, asks: &[MtpAsk<'_>]) -> Result<Vec<Option<(Vec<u32>, Vec<f32>)>>, ModelError> {
        let mut out: Vec<Option<(Vec<u32>, Vec<f32>)>> = vec![None; asks.len()];
        if !self.has_mtp() || self.stack.is_empty() {
            return Ok(out);
        }
        struct Lane {
            ask: usize,
            slot: usize,
            start: usize,
            end: usize,
            k: usize,
            src_row: usize,
            /// The multi-gram continuation this sequence's pre-chain short-circuit found (`None`: the full chain runs).
            pre: Option<Vec<u32>>,
        }
        let mut lanes: Vec<Lane> = Vec::new();
        let mut rows = 0;
        for (i, a) in asks.iter().enumerate() {
            let mut k = a.k.min(MAX_DRAFTS);
            if k == 0 || a.tokens.len() < 2 || lanes.len() == MTP_MAX_SEQS {
                continue;
            }
            // Per-stream pre-chain short-circuit: a repeated 4- or 5-gram means the chain would repeat the same
            // continuation, so only its first two steps run (every catch-up row still runs, d0 and usually d1 come out).
            let pre = if k >= 3 && a.tokens.len() >= 5 { pld_multigram_bounded(a.tokens, a.tokens.len(), k, 4) } else { None };
            if pre.is_some() {
                k = 2.min(k);
            }
            let Some(seg) = self.stack.iter().find(|s| s.slot == a.slot) else { continue };
            let end = a.tokens.len() - 1; // trunk positions [start, end) still need their MTP rows
            let start = self.mtp_done.get(&a.slot).copied().unwrap_or(0).max(seg.pos0);
            if end <= start
                || end > seg.pos0 + seg.rows
                || rows + (end - start) > WINDOW_ROWS
                || end + k > self.opts.max_context
            {
                continue;
            }
            rows += end - start;
            lanes.push(Lane { ask: i, slot: a.slot, start, end, k, src_row: seg.row0 + (start - seg.pos0), pre });
        }
        // every sequence runs the longest chain: its positions must fit the context too
        let k_max = lanes.iter().map(|l| l.k).max().unwrap_or(0);
        lanes.retain(|l| l.end + k_max <= self.opts.max_context);
        let n = lanes.len();
        if n == 0 {
            return Ok(out);
        }
        // the draft chain reads no recurrent state: a pending commit's conv history is made by the next window's
        // `prepare_owed_for_window`, and the chain never touches the recurrent state or the conv pool
        for l in &lanes {
            if !self.mtp_done.contains_key(&l.slot) {
                self.zero_mtp_row0(l.slot)?;
            }
        }
        let catch_up: Vec<RowRequest> = lanes
            .iter()
            .map(|l| RowRequest {
                slot: l.slot,
                first_position: (l.start + 1) as u64,
                tokens: asks[l.ask].tokens[l.start + 1..=l.end].to_vec(),
            })
            .collect();
        let b = RowBatch::from_requests(&catch_up);
        self.prepare_batch(&b)?;
        // pages for the whole chain, and every sequence's step positions
        let tail: Vec<RowRequest> =
            lanes.iter().map(|l| RowRequest { slot: l.slot, first_position: (l.end + k_max - 1) as u64, tokens: vec![0] }).collect();
        self.ensure_pages(&RowBatch::from_requests(&tail))?;
        let mut pos = vec![0i32; n * MAX_DRAFTS];
        for (s, l) in lanes.iter().enumerate() {
            for j in 0..k_max {
                pos[s * MAX_DRAFTS + j] = (l.end + j) as i32;
            }
        }
        put(&mut self.stage, &mut self.chain_pos, &pos, &self.stream)?;
        let live = lanes.iter().map(|l| l.end).max().unwrap_or(0) + k_max;
        // One sequence reads its catch-up rows from the trunk's stack where they lie. Several are gathered into the head's own stack
        // first (a few device copies ahead of the graph), so what the graph is keyed by does not include where each one's rows lie.
        let (src, src_row) = if n == 1 {
            (StackSrc::Trunk(lanes[0].src_row), lanes[0].src_row)
        } else {
            let row = self.cfg.hc_streams * self.cfg.hidden * 4;
            let mut at = 0;
            for l in &lanes {
                let c = l.end - l.start;
                self.mtp_streams.copy_range_from(at * row, &self.x_streams, l.src_row * row, c * row, &self.stream)?;
                at += c;
            }
            (StackSrc::Head(0), 0)
        };
        let key = ChainKey::for_chain(&b, src_row, k_max, AttnGrid::cover(live, self.opts.max_context), self.graph_features());
        let ends: Vec<usize> = lanes.iter().map(|l| l.end).collect();
        self.run_graph(Self::chain_graphs, key, live, |m| m.mtp_chain(&b, src, &ends, k_max))?;
        // `mtp_body` does this during capture/eager, but replay does not execute its host bookkeeping.
        self.mixed_rows = 0;
        for l in &lanes {
            self.mtp_done.insert(l.slot, l.end);
        }
        self.sync()?;
        let mut ids = vec![0i32; n * MAX_DRAFTS];
        let mut conf = vec![0f32; n * MAX_DRAFTS];
        self.drafts_dev.download_range(0, &mut ids)?;
        self.conf_dev.download_range(0, &mut conf)?;
        for (s, l) in lanes.iter().enumerate() {
            let (mut drafts, mut kept) = (Vec::with_capacity(l.k), Vec::with_capacity(l.k));
            for j in 0..l.k {
                if j > 0 && conf[s * MAX_DRAFTS + j] < self.mtp_conf {
                    break;
                }
                drafts.push(ids[s * MAX_DRAFTS + j] as u32);
                kept.push(conf[s * MAX_DRAFTS + j]);
            }
            // the pre-chain continuation this sequence's short-circuit found, whenever every GPU draft agrees with it
            let k_cap = l.k.max(drafts.len());
            if let Some(cont) = &l.pre {
                extend_pre_chain_continuation(&mut drafts, cont, k_cap);
            }
            // multi-gram prompt-lookup continuation (5-gram -> up to 4 tokens, 4-gram -> up to 3, a high-confidence lone
            // `d0` 3-gram -> up to 2), from the committed tokens only, never the unverified draft tail
            let tokens = asks[l.ask].tokens;
            if drafts.len() < k_cap && tokens.len() >= 4 && !drafts.is_empty() {
                let history: Vec<u32> = tokens.iter().copied().chain(drafts.iter().copied()).collect();
                let room = k_cap - drafts.len();
                let min_gram = if drafts.len() == 1 && kept[0] >= 0.80 { 3 } else { 4 };
                if let Some(cont) = pld_multigram_bounded(&history, tokens.len(), room, min_gram) {
                    drafts.extend(cont);
                }
            }
            // the engine keeps `accept` honest per stream: one probability per draft (the last one's while the continuation runs)
            let fill = kept.last().copied().unwrap_or(1.0);
            kept.resize(drafts.len(), fill);
            out[l.ask] = Some((drafts, kept));
        }
        Ok(out)
    }

    /// Upload the host page table (`kv_tab`) to the device table after a change made outside a forward.
    pub fn upload_table(&mut self) -> Result<(), ModelError> {
        let tables: Vec<Vec<u32>> = (0..self.opts.slots).map(|s| self.kv_tab.blocks_of(s).to_vec()).collect();
        put_table(&mut self.stage, &mut self.table, &tables, &self.stream)?;
        self.table_dirty = false;
        Ok(())
    }

    /// Waits for the model's stream; the host bytes of the uploads it has run are reused from here on.
    fn sync(&mut self) -> Result<(), ModelError> {
        self.stage.sync(&self.stream)?;
        Ok(())
    }

    /// Device bytes allocated per category, for the plan == allocations test: (weights, kv pages, per-slot state,
    /// scratch and workspaces).
    pub fn allocated_bytes(&self) -> (u64, u64, u64, u64) {
        (self.bytes_weights, self.bytes_kv, self.bytes_state, self.bytes_scratch)
    }

    // ---------------------------------------------------------------- private

    /// Every buffer that is neither a weight, a KV page nor per-slot state.
    fn scratch_bytes(&self) -> u64 {
        let mut n = 0u64;
        for b in [
            &self.rowidx.slot,
            &self.rowidx.pos,
            &self.ids,
            &self.positions,
            &self.seq_start,
            &self.seq_slot,
            &self.keep,
            &self.x_streams,
            &self.x_mixed,
            &self.x_normed,
            &self.low_buf,
            &self.inj_attn,
            &self.inj_mlp,
            &self.block_out,
            &self.mixer_out,
            &self.router_logits,
            &self.topk_indices,
            &self.topk_weights,
            &self.act_workspace,
            &self.moe_out,
            &self.sh_gate_scalar,
            &self.qkv,
            &self.z,
            &self.ga,
            &self.gb,
            &self.fk,
            &self.fv,
            &self.fq,
            &self.fk2,
            &self.fgate,
            &self.ws,
            &self.prefill_ws,
            &self.gdn_prefill_ws,
            &self.attn_ws,
            &self.fmoe_ws,
            &self.hcx_scratch,
            &self.logits,
            &self.topk_ws,
            &self.topk_ids,
            &self.topk_vals,
            &self.dv_ids,
            &self.dv_vals,
            &self.ple_packed,
            &self.ple_emb,
            &self.ple_key,
            &self.ple_value,
            &self.ple_sg,
            &self.ple_nb,
            &self.qsa_qk,
            &self.qsa_q,
            &self.qsa_kraw,
            &self.qsa_scores,
            &self.qsa_sel,
            &self.qsa_sel_n,
            &self.qsa_ws,
            &self.mtp_streams,
            &self.mtp_xs,
            &self.mtp_xe,
            &self.mtp_h,
            &self.mtp_e,
            &self.chain_pos,
            &self.drafts_dev,
            &self.conf_dev,
            &self.zero_kv,
            &self.one_row.slot,
            &self.one_row.pos,
            &self.table.buf,
            &self.owed_keep,
            &self.owed_row0,
            &self.owed_seq_slot,
        ] {
            n += b.bytes() as u64;
        }
        for pool in &self.recs_pool {
            for r in pool {
                n += (r.q.bytes() + r.k.bytes() + r.v.bytes() + r.g_decay.bytes() + r.beta.bytes()) as u64;
            }
        }
        for b in &self.win_qkv {
            n += b.bytes() as u64;
        }
        if let Some(p) = &self.moe_pf {
            n += p.bytes() as u64;
        }
        n += self.moe_out_f32.bytes() as u64 + self.shared_out_f32.bytes() as u64;
        if let Some(ss) = &self.moe_shared_scratch {
            n += ss.bytes() as u64;
        }
        for ex in &self.moe_experts {
            n += ex.as_ref().map_or(0, |e| e.device_bytes()) as u64;
        }
        if let Some(s) = &self.hcg_scratch {
            n += s.bytes() as u64;
        }
        n
    }

    /// The live context a batch needs: one past its highest position.
    fn live_of(b: &RowBatch) -> usize {
        b.positions.iter().map(|&p| p as usize + 1).max().unwrap_or(1)
    }

    fn ensure_pages(&mut self, b: &RowBatch) -> Result<(), ModelError> {
        let mut changed = false;
        for i in 0..b.n_seq() {
            let r = b.seq_rows(i);
            if r.is_empty() {
                return Err(ModelError::Request("a sequence of the batch has no rows".into()));
            }
            let last = b.positions[r.end - 1] as usize;
            if last >= self.opts.max_context {
                return Err(ModelError::Request(format!("position {last} is past the context of {}", self.opts.max_context)));
            }
            let slot = b.seq_slot[i] as usize;
            if slot >= self.opts.slots {
                return Err(ModelError::Request(format!("slot {slot} of {}", self.opts.slots)));
            }
            if (last + 1).div_ceil(BLOCK_TOKENS) > self.kv_tab.blocks_of(slot).len() {
                self.kv_tab.ensure(slot, last + 1).map_err(|e| ModelError::Request(format!("{e:?}")))?;
                changed = true;
            }
        }
        if changed || self.table_dirty {
            self.upload_table()?;
        }
        Ok(())
    }

    /// The full-attention prep of the rows in `qkv`/`fk`: the query/key RMS norms and the rope, then the gate split. A pack with a tower
    /// ropes through the interleaved M-RoPE kernel at the batch's triples (which are the identity on a one-position row, so a text chunk
    /// keeps the plain path's bits); a text-only pack keeps the single-position kernel.
    fn full_attn_prep(&self, m: &super::device::FullAttnWeights, rows: usize) -> Result<(), ModelError> {
        let pcfg = AttnPrepCfg {
            heads: self.cfg.heads,
            kv_heads: self.cfg.kv_heads,
            head_dim: self.cfg.head_dim,
            rotary_dim: self.cfg.rotary_dim,
            has_gate: true,
            eps: EPS,
            theta: self.cfg.rope_theta as f32,
        };
        if self.cfg.vision.is_some() {
            // SAFETY: the shapes `AttnPrepCfg` documents; `rope3` holds three i32 a row, checked when the batch was prepared.
            unsafe {
                glue::attn_prep_mrope(
                    &pcfg,
                    self.qkv.ptr().cast_const(),
                    self.fk.ptr().cast_const(),
                    self.rope3.ptr().cast_const(),
                    m.q_norm.ptr().cast_const(),
                    m.k_norm.ptr().cast_const(),
                    self.fq.ptr(),
                    self.fgate.ptr(),
                    self.fk2.ptr(),
                    rows,
                    &self.stream,
                )
            }?;
        } else {
            g_attn_prep(&pcfg, &self.qkv, &self.fk, &self.positions, &m.q_norm, &m.k_norm, &self.fq, &self.fgate, &self.fk2, rows, &self.stream)?;
        }
        Ok(())
    }

    /// The indexer's stage and pooled keys of the rows now in `qsa_qk`, on `plane`. A pack with a tower ropes both through the
    /// interleaved M-RoPE kernels at the batch's triples (bit-identical to the single-position ones where the three streams agree).
    fn qsa_stage_pool(
        &mut self,
        ix: &super::device::IndexerWeights,
        b: &RowBatch,
        plane: usize,
        pages: usize,
        rows: usize,
        mode: Mode,
    ) -> Result<(), ModelError> {
        let st = &self.stream;
        lin(&ix.qk_proj, &self.x_mixed, &mut self.qsa_qk, rows, mode, &mut self.ws, &mut self.prefill_ws, st)?;
        let theta = self.cfg.rope_theta as f32;
        if self.cfg.vision.is_some() {
            qsa::stage_mrope(&self.qsa_qk, &ix.q_norm, &self.rope3, &mut self.qsa_q, &mut self.qsa_kraw, rows, EPS, theta, st)?;
        } else {
            qsa::stage(&self.qsa_qk, &ix.q_norm, &self.positions, &mut self.qsa_q, &mut self.qsa_kraw, rows, EPS, theta, st)?;
        }
        let seqs = qsa::Seqs {
            positions: &self.positions,
            seq_start: &self.seq_start,
            seq_slot: &self.seq_slot,
            n_seq: b.n_seq(),
            rows,
        };
        let slots = self.pools.slots;
        if self.cfg.vision.is_some() {
            qsa::pool_mrope(
                &self.qsa_kraw,
                &self.qsa_ring[plane],
                &ix.k_norm,
                &seqs,
                &self.blk3,
                &self.table,
                &mut self.qsa_pool[plane],
                pages,
                slots,
                QSA_RING,
                EPS,
                theta,
                st,
            )?;
        } else {
            qsa::pool(
                &self.qsa_kraw,
                &self.qsa_ring[plane],
                &ix.k_norm,
                &seqs,
                &self.table,
                &mut self.qsa_pool[plane],
                pages,
                slots,
                QSA_RING,
                EPS,
                theta,
                st,
            )?;
        }
        qsa::ring_store(&self.qsa_kraw, &mut self.qsa_ring[plane], &seqs, slots, QSA_RING, st)?;
        Ok(())
    }

    /// The batch's rope triples and its block triples ([`FlashNextModel::rope3`], [`FlashNextModel::blk3`]). The batch's own triples are
    /// an image chunk's explicit ones (`RowBatch::rope3`); otherwise every row ropes at its cache index plus its slot's delta, which is
    /// the same bits a 1-D rotation of that position gives.
    fn prepare_rope(&mut self, b: &RowBatch) -> Result<(Vec<i32>, Vec<i32>), ModelError> {
        match self.blk3_lead.take() {
            Some(blk3) => {
                let rope3 = b.rope3.clone().ok_or_else(|| {
                    ModelError::Request("an explicit block plan needs the batch's own rope triples".into())
                })?;
                if rope3.len() != 3 * b.rows || blk3.len() != 3 * b.rows {
                    return Err(ModelError::Request(format!(
                        "an explicit rope plan holds {}/{} triples for {} rows",
                        rope3.len() / 3,
                        blk3.len() / 3,
                        b.rows
                    )));
                }
                Ok((rope3, blk3))
            }
            None => self.rope_plan(b),
        }
    }

    fn rope_plan(&self, b: &RowBatch) -> Result<(Vec<i32>, Vec<i32>), ModelError> {
        let n = b.rows;
        let explicit = match &b.rope3 {
            Some(r3) if r3.len() != 3 * n => {
                return Err(ModelError::Request(format!("rope3 holds {} positions for {} rows (three a row)", r3.len(), n)))
            }
            Some(r3) => Some(r3.as_slice()),
            None => None,
        };
        let mut triples = Vec::with_capacity(3 * n);
        match explicit {
            Some(r3) => triples.extend(r3.iter().copied()),
            None => {
                for (&p, &sl) in b.positions.iter().zip(&b.row_slot) {
                    let rp = p + self.rope_delta[sl as usize];
                    triples.extend([rp, rp, rp]);
                }
            }
        }
        let mut blocks = Vec::with_capacity(3 * n);
        for i in 0..b.n_seq() {
            let r = b.seq_rows(i);
            for at in r.clone() {
                if at >= r.start + 3 {
                    let o = (at - 3) * 3;
                    blocks.extend(triples[o..o + 3].iter().copied());
                } else {
                    // the block starts before this sequence's first row (a chunk after a restored prefix, or a window): its rows are text
                    // and rope at the uniform offset, which moves one per row
                    let o = at * 3;
                    blocks.extend([triples[o] - 3, triples[o + 1] - 3, triples[o + 2] - 3]);
                }
            }
        }
        Ok((triples, blocks))
    }

    fn prepare_batch(&mut self, b: &RowBatch) -> Result<(), ModelError> {
        if b.rows == 0 || b.rows > self.rows {
            return Err(ModelError::Request(format!("a step takes 1..={} rows, got {}", self.rows, b.rows)));
        }
        // in the stream's order (`put`): the first kernel that reads an array sees this step's bytes
        let (rope3, blk3) = self.prepare_rope(b)?;
        let (stage, st) = (&mut self.stage, &self.stream);
        put(stage, &mut self.ids, &b.ids, st)?;
        put(stage, &mut self.positions, &b.positions, st)?;
        put(stage, &mut self.rope3, &rope3, st)?;
        put(stage, &mut self.blk3, &blk3, st)?;
        put(stage, &mut self.seq_start, &b.seq_start, st)?;
        put(stage, &mut self.seq_slot, &b.seq_slot, st)?;
        put(stage, &mut self.rowidx.slot, &b.row_slot, st)?;
        put(stage, &mut self.rowidx.pos, &b.positions, st)?;
        self.ensure_pages(b)
    }

    /// Names the tokens of the prompt chunk after the next one prefilled (`history`: its two context tokens, then its
    /// positions), so their n-gram table pages are read while that chunk runs. A no-op without the PLE stage.
    pub fn ple_readahead(&mut self, history: &[u32]) {
        self.ple_ahead = self.w.ple.is_some().then(|| history.to_vec());
    }

    /// The PLE stage's host work for a trunk batch: hash every row's n-grams, gather their table rows and upload them
    /// (packed words for the decoder, or the embedding itself for a BF16 table), and record the rows' tokens as context
    /// for later batches.
    fn prepare_ple(&mut self, b: &RowBatch) -> Result<(), ModelError> {
        let w = Arc::clone(&self.w);
        let Some(p) = &w.ple else { return Ok(()) };
        let t = &p.table;
        let per = t.heads * t.words;
        if self.ple_host.len() < b.rows * per {
            self.ple_host.resize(b.rows * per, 0);
        }
        for i in 0..b.n_seq() {
            let r = b.seq_rows(i);
            let slot = b.seq_slot[i] as usize;
            let first = b.positions[r.start] as usize;
            let hist = self.ple_tok.history(slot, first, &b.ids[r.clone()], t.eos);
            t.gather(&hist, 2, &mut self.ple_host[r.start * per..r.end * per]).map_err(ModelError::Request)?;
            self.ple_tok.store(slot, first, &b.ids[r.clone()]);
        }
        // a BF16 table's gathered rows are the embedding itself: upload them there and skip the codec
        match t.format {
            RowFormat::Trellis => put(&mut self.stage, &mut self.ple_packed, &self.ple_host[..b.rows * per], &self.stream)?,
            RowFormat::Bf16 => put(&mut self.stage, &mut self.ple_emb, &self.ple_host[..b.rows * per], &self.stream)?,
        }
        // this chunk's rows are read: the disk is free for the next chunk's while the GPU runs this one
        if let Some(history) = self.ple_ahead.take() {
            t.readahead(history);
        }
        Ok(())
    }

    /// The PLE stage on the device: `x_streams += gate * value + silu(conv(rms(gate * value)))` for every row.
    fn run_ple(&mut self, p: &PleWeights, b: &RowBatch, mode: Mode) -> Result<(), ModelError> {
        let (rows, d, hc, pd) = (b.rows, self.cfg.hidden, self.cfg.hc_streams, self.cfg.ple_embed_dim);
        let (ch, slots, t) = (hc * d, self.pools.slots, &p.table);
        let st = &self.stream;
        // a packed table's rows are decoded here; a BF16 table's rows were uploaded as the embedding already
        if t.format == RowFormat::Trellis {
            ple::rows_for(t.row, &self.ple_packed, &p.head_bias, &mut self.ple_emb, rows, t.heads, t.k, st)?;
        }
        // a window and a prefill chunk each keep their own bits whatever their size (a short last chunk included)
        let proj = match mode {
            Mode::Window => ple::proj_window,
            Mode::Prefill(_) => ple::proj_prefill,
        };
        proj(&self.ple_emb, &p.key_proj, &mut self.ple_key, rows, pd, ch, st)?;
        proj(&self.ple_emb, &p.value_proj, &mut self.ple_value, rows, pd, d, st)?;
        let norms = ple::GateNorms { key: &p.norm_key, query: &p.norm_query, conv: &p.norm_conv };
        let scale = 1.0 / (d as f32).sqrt();
        ple::gate(
            &self.x_streams,
            &self.ple_key,
            &self.ple_value,
            &norms,
            &mut self.ple_sg,
            &mut self.ple_nb,
            rows,
            d,
            hc,
            self.cfg.rms_norm_eps as f32,
            scale,
            st,
        )?;
        let br = ple::BatchRows {
            positions: &self.positions,
            seq_start: &self.seq_start,
            seq_slot: &self.seq_slot,
            n_seq: b.n_seq(),
            rows,
        };
        ple::conv(
            &mut self.x_streams,
            &self.ple_sg,
            &self.ple_value,
            &self.ple_nb,
            &self.ple_ring,
            &p.conv_w,
            &br,
            d,
            hc,
            slots,
            PLE_RING,
            st,
        )?;
        ple::ring_store(&self.ple_nb, &mut self.ple_ring, &br, ch, slots, PLE_RING, st)?;
        Ok(())
    }

    fn forward(&mut self, b: &RowBatch, mode: Mode, splice: &[ChunkSplice<'_>]) -> Result<(), ModelError> {
        self.flush()?;
        if mode == Mode::Window {
            self.last_window = Some(b.clone());
            self.dflash_new_window();
        }
        self.prepare_batch(b)?;
        self.prepare_ple(b)?;
        self.compute_layers(b, mode, false, splice)?;
        self.sync()?;
        Ok(())
    }

    /// The hyper-connection pre-mix of one stage. Both arms are per row (`REXL3_FAST=0` takes the reference kernels the
    /// fused one is checked against), so neither can make a chunk's bits depend on its row count; the arm is fixed for
    /// the whole process, never chosen per call. For tiled prefill with the hcg switch on (`hcx::pre_gemm`), the two
    /// low-rank products run as tensor-core GEMMs on fp16 operands; everything else keeps the fp32 `hcx::pre`.
    fn pre_mix(&mut self, mix: &Mixer<'_>, attn: bool, mode: Mode, rows: usize) -> Result<(), ModelError> {
        let (h, hc, rank) = (self.cfg.hidden, self.cfg.hc_streams, self.cfg.hc_lowrank);
        if self.fast {
            let inj = if attn { &mut self.inj_attn } else { &mut self.inj_mlp };
            if hcg_for_mode(self.hcg && self.hcg_scratch.is_some(), mode) {
                let s = self.hcg_scratch.as_mut().expect("hcg on: scratch allocated");
                hcx::pre_gemm(&self.x_streams, mix, &mut self.x_mixed, Some(inj), s, h, hc, rank, EPS, rows, &self.stream)?;
            } else {
                let s = &mut self.hcx_scratch;
                hcx::pre(&self.x_streams, mix, &mut self.x_mixed, Some(inj), s, h, hc, rank, EPS, rows, &self.stream)?;
            }
        } else {
            let scratch = PreScratch { normed: &mut self.x_normed, low: &mut self.low_buf };
            let inj = if attn { &mut self.inj_attn } else { &mut self.inj_mlp };
            fn_mhc::hc_pre(&self.x_streams, mix, scratch, &mut self.x_mixed, inj, h, hc, rank, EPS, rows, &self.stream)?;
        }
        Ok(())
    }

    /// Collapse the stream stack into `x_mixed` through `mix` (no inject rows).
    fn collapse(&mut self, mix: &Mixer<'_>, mode: Mode, rows: usize) -> Result<(), ModelError> {
        let (h, hc, rank) = (self.cfg.hidden, self.cfg.hc_streams, self.cfg.hc_lowrank);
        if self.fast {
            if hcg_for_mode(self.hcg && self.hcg_scratch.is_some(), mode) {
                let s = self.hcg_scratch.as_mut().expect("hcg on: scratch allocated");
                hcx::pre_gemm(&self.x_streams, mix, &mut self.x_mixed, None, s, h, hc, rank, EPS, rows, &self.stream)?;
            } else {
                let s = &mut self.hcx_scratch;
                hcx::pre(&self.x_streams, mix, &mut self.x_mixed, None, s, h, hc, rank, EPS, rows, &self.stream)?;
            }
        } else {
            let scratch = PreScratch { normed: &mut self.x_normed, low: &mut self.low_buf };
            fn_mhc::hc_head(&self.x_streams, mix, scratch, &mut self.x_mixed, h, hc, rank, EPS, rows, &self.stream)?;
        }
        Ok(())
    }

    /// One decoder layer on `self.x_streams`: `li` indexes the GDN pools / records of a linear layer, `fi` the KV cache of
    /// a full-attention layer (`None`: the MTP layer's own cache).
    fn run_layer(
        &mut self,
        layer: &FlashNextLayer,
        li: usize,
        fi: Option<usize>,
        b: &RowBatch,
        mode: Mode,
        moe_layer: Option<usize>,
        owed: bool,
    ) -> Result<(), ModelError> {
        let rows = b.rows;
        let h = self.cfg.hidden;
        let hc = self.cfg.hc_streams;
        let top_k = self.cfg.experts_per_tok;
        let num_experts = self.cfg.experts;
        let interm = self.cfg.moe_intermediate;
        let window = mode == Mode::Window;

        // 1. attention hyper-connection pre-mix
        self.pre_mix(&layer.attn_hc.mixer(), true, mode, rows)?;

        // 2. the mixer: a gated delta net or grouped-query attention
        match &layer.mixer {
            MixerWeights::Linear(m) => {
                let st = &self.stream;
                let qkv_buf = if window { &mut self.win_qkv[li] } else { &mut self.qkv };
                lin(&m.in_proj_qkv, &self.x_mixed, qkv_buf, rows, mode, &mut self.ws, &mut self.prefill_ws, st)?;
                lin(&m.in_proj_z, &self.x_mixed, &mut self.z, rows, mode, &mut self.ws, &mut self.prefill_ws, st)?;
                g_small_linear_pair(
                    &self.x_mixed,
                    &m.in_proj_a,
                    &self.ga,
                    &m.in_proj_b,
                    &self.gb,
                    rows,
                    h,
                    self.gdn_shape.value_heads(),
                    self.gdn_shape.value_heads(),
                    st,
                )?;

                let batch =
                    Batch { seq_start: &self.seq_start, slot: &self.seq_slot, n_seq: b.n_seq(), rows, n_slots: self.pools.slots };
                let wts = PreWeights { conv_w: &m.conv_w, a_log: &m.a_log, dt_bias: &m.dt_bias };
                if window {
                    let inp = PreInputs { qkv: &self.win_qkv[li], a: &self.ga, b: &self.gb };
                    let cur = self.window_par as usize;
                    gdn::pre(st, &inp, &wts, &self.pools.conv[li], &batch, &mut self.recs_pool[cur][li])?;
                    if owed {
                        let ow = gdn::Owed { rec: &self.recs_pool[1 - cur][li], row0: &self.owed_row0, keep: &self.owed_keep };
                        gdn::window_owed(st, &self.recs_pool[cur][li], &ow, &mut self.pools.s[li], &batch, &mut self.mixer_out)?;
                    } else {
                        gdn::window(st, &self.recs_pool[cur][li], &self.pools.s[li], &batch, &mut self.mixer_out)?;
                    }
                } else {
                    let inp = PreInputs { qkv: &self.qkv, a: &self.ga, b: &self.gb };
                    gdn::prefill_shaped(
                        self.gdn_shape,
                        st,
                        &inp,
                        &wts,
                        &mut self.pools.s[li],
                        &mut self.pools.conv[li],
                        &batch,
                        &mut self.gdn_prefill_ws,
                        &mut self.mixer_out,
                    )?;
                }
                fn_glue::gated_rmsnorm_sigmoid(
                    None,
                    &self.z,
                    &m.norm,
                    &mut self.mixer_out,
                    rows,
                    self.gdn_shape.value_heads(),
                    self.gdn_shape.head_dim(),
                    EPS,
                    st,
                )?;
                lin(&m.out_proj, &self.mixer_out, &mut self.block_out, rows, mode, &mut self.ws, &mut self.prefill_ws, st)?;
            }
            MixerWeights::Full(m) => {
                lin(&m.q_proj, &self.x_mixed, &mut self.qkv, rows, mode, &mut self.ws, &mut self.prefill_ws, &self.stream)?;
                lin(&m.k_proj, &self.x_mixed, &mut self.fk, rows, mode, &mut self.ws, &mut self.prefill_ws, &self.stream)?;
                lin(&m.v_proj, &self.x_mixed, &mut self.fv, rows, mode, &mut self.ws, &mut self.prefill_ws, &self.stream)?;
                self.full_attn_prep(m, rows)?;

                let n_planes = if self.qsa { self.qsa_pool.len() } else { 0 };
                let pages = match fi {
                    Some(i) => self.kv[i].n_blocks,
                    None => self.mtp_kv.as_ref().ok_or_else(|| ModelError::Request("this pack has no MTP head".into()))?.n_blocks,
                };
                // QSA: the indexer planes are kept current on every forward, and selection takes over for a row once
                // its own position is past the dense range (below it every block would be selected, so it is the same
                // function). The threshold is the ROW's position, never the batch's size or last position, so no chunk
                // grid and no window shape can move a row's arithmetic.
                let plane = m.indexer.as_ref().filter(|_| n_planes > 0).map(|_| fi.unwrap_or(n_planes - 1));
                if let (Some(ix), Some(plane)) = (m.indexer.as_ref(), plane) {
                    self.qsa_stage_pool(ix, b, plane, pages, rows, mode)?;
                }
                let st = &self.stream;
                let kv = match fi {
                    Some(i) => &mut self.kv[i],
                    None => self.mtp_kv.as_mut().ok_or_else(|| ModelError::Request("this pack has no MTP head".into()))?,
                };
                attention::kv_write(&self.fk2, &self.fv, &self.rowidx, &self.table, kv, rows, st)?;
                let live = self.attn_ctx.unwrap_or_else(|| Self::live_of(b));
                let qrow = self.attn_shape.q_row_elems() * 2;
                let qd = qsa::N_HEADS * qsa::DK * 2;
                let nb_cap = live.div_ceil(qsa::CR);
                let is_sparse = |r: usize| plane.is_some() && b.positions[r] as usize >= QSA_DENSE_CTX;
                let mut r0 = 0;
                while r0 < rows {
                    let sp = is_sparse(r0);
                    let mut r1 = r0 + 1;
                    while r1 < rows && is_sparse(r1) == sp {
                        r1 += 1;
                    }
                    let n = r1 - r0;
                    match (sp, plane) {
                        (true, Some(plane)) => {
                            // scores and selection of this run, in slabs; both are per row and causally bounded by the
                            // row's absolute position, so the slab size is not part of the arithmetic
                            let slab = if window { n } else { QSA_SLAB.min(n) };
                            let mut s0 = r0;
                            while s0 < r1 {
                                let sn = slab.min(r1 - s0);
                                let sl = self.rowidx.slot.subview(s0 * 4, sn * 4);
                                let ps = self.rowidx.pos.subview(s0 * 4, sn * 4);
                                let rr = qsa::Rows { slot: &sl, pos: &ps, rows: sn };
                                qsa::scores(
                                    &self.qsa_q.subview(s0 * qd, sn * qd),
                                    &self.qsa_pool[plane],
                                    pages,
                                    &self.table,
                                    &rr,
                                    &mut self.qsa_scores,
                                    nb_cap,
                                    st,
                                )?;
                                let mut sel = self.qsa_sel.subview(s0 * qsa::TOPK * 4, sn * qsa::TOPK * 4);
                                let mut sel_n = self.qsa_sel_n.subview(s0 * 4, sn * 4);
                                qsa::topk(&self.qsa_scores, &rr, nb_cap, &mut sel, &mut sel_n, st)?;
                                s0 += sn;
                            }
                            let sl = self.rowidx.slot.subview(r0 * 4, n * 4);
                            let ps = self.rowidx.pos.subview(r0 * 4, n * 4);
                            let rr = qsa::Rows { slot: &sl, pos: &ps, rows: n };
                            // a prefill chunk always attends in one part, a window in the fixed 32
                            let parts = if window { qsa::WINDOW_PARTS } else { 1 };
                            let q = self.fq.subview(r0 * qrow, n * qrow);
                            let sel = self.qsa_sel.subview(r0 * qsa::TOPK * 4, n * qsa::TOPK * 4);
                            let sel_n = self.qsa_sel_n.subview(r0 * 4, n * 4);
                            let mut out = self.mixer_out.subview(r0 * qrow, n * qrow);
                            qsa::attend(&q, kv, &self.table, &rr, &sel, &sel_n, parts, &mut self.qsa_ws, &mut out, st)?;
                        }
                        _ if window => {
                            let sl = self.rowidx.slot.subview(r0 * 4, n * 4);
                            let ps = self.rowidx.pos.subview(r0 * 4, n * 4);
                            let ri = RowIndex { slot: sl, pos: ps, rows: n };
                            let q = self.fq.subview(r0 * qrow, n * qrow);
                            let mut out = self.mixer_out.subview(r0 * qrow, n * qrow);
                            attention::attn_decode(&q, kv, &self.table, &ri, n, &mut out, live, &mut self.attn_ws, st)?;
                        }
                        _ => attention::attn_prefill_rows(
                            &self.fq,
                            kv,
                            &self.table,
                            b.seq_slot[0] as usize,
                            b.positions[r0] as usize,
                            r0,
                            n,
                            &mut self.mixer_out,
                            0,
                            st,
                        )?,
                    }
                    r0 = r1;
                }
                g_gate_mul(&self.mixer_out, &self.fgate, rows * self.cfg.heads * self.cfg.head_dim, st)?;
                lin(&m.o_proj, &self.mixer_out, &mut self.block_out, rows, mode, &mut self.ws, &mut self.prefill_ws, st)?;
            }
        }

        // 3. attention hyper-connection post-inject (the streams are updated in place)
        fn_mhc::hc_post(&self.block_out, None, &self.inj_attn, &mut self.x_streams, h, hc, rows, &self.stream)?;

        // 4. MLP hyper-connection pre-mix
        self.pre_mix(&layer.mlp_hc.mixer(), false, mode, rows)?;

        // 5. router and shared-expert gate: per row on every path, so a chunk's routing never depends on its row count
        let st = &self.stream;
        g_small_linear_pair(
            &self.x_mixed,
            &layer.moe.router,
            &self.router_logits,
            &layer.moe.shared_gate,
            &self.sh_gate_scalar,
            rows,
            h,
            num_experts,
            1,
            st,
        )?;

        // 6. the experts. A window groups them across its rows (FrostMoE, its gate/up staging only the window's rows at one to
        // four rows: the same bits); a prefill chunk always routes on the device and runs the CoopMK decode, the shared expert
        // riding along as slot `num_experts`.
        let tables = layer.moe.tables();
        if window {
            let shape = fmoe::Shape { t: rows, ne: num_experts, top_k, h, i: interm, kc: self.fmoe_kc, max_tokens: WINDOW_ROWS };
            fmoe::forward_row_staged(
                &self.x_mixed,
                &self.router_logits,
                fmoe::LogitsDtype::Bf16,
                &self.sh_gate_scalar,
                &tables,
                &mut self.moe_out,
                shape,
                None,
                fmoe::SwigluLimit::default(),
                &mut self.fmoe_ws,
                st,
            )?;
        } else if let (Some(pf), Some(ex)) = (self.moe_pf.as_mut(), moe_layer.and_then(|i| self.moe_experts[i].as_ref())) {
            // The grouped MoE prefill (`REXL3_FLASH_NEXT_GROUPED_MOE_PREFILL=1` and a supported shape): the SAME router
            // kernel as CoopMK (softmax over the gate logits, top-k, no shared slot), then the routed experts through the
            // grouped GEMMs, the shared expert separately (`SharedExpert::forward_big_refs` + its sigmoid gate, fp32), and
            // one fp32 -> bf16 finish: the CoopMK slot combine's arithmetic, in one cast.
            let st = &self.stream;
            // route: picks straight into the scratch (the router's u32 ids are the i32 picks' bits), weights f32, kept
            // f32 end-to-end (the f32 combine reads them as the router wrote them; no f32 -> fp16 rounding)
            fn_moe::moe_topk_softmax(&self.router_logits, None, &mut pf.pick, &mut pf.wts_f32, num_experts, top_k, rows, st)?;
            // the shared expert: the MLP (gate/up/down, unclamped SwiGLU as CoopMK runs it), then the sigmoid of the
            // shared-gate scalar in fp32 (CoopMK rides the shared expert as the last slot with exactly that weight)
            let se = &layer.moe.shared_expert;
            let ss = self.moe_shared_scratch.as_mut().expect("grouped prefill on: shared scratch allocated");
            SharedExpert::forward_big_refs(
                &se.gate,
                &se.up,
                &se.down,
                se.gate.k,
                se.gate.n,
                0.0,
                &self.x_mixed,
                Dtype::BF16,
                rows,
                &mut self.shared_out_f32,
                ss,
                st,
            )?;
            // One node: the two expert GEMMs as ring-fed launches over slices of one expert (`gb_cuda::fn_moe_prefill`), the same
            // bits as the per-item launches, which a layer they do not take keeps (fp32 out, f32 weights; no shared slot here).
            if ex.ring_prefill(pf) {
                ex.run_prefill_ring_f32_wts(&self.x_mixed, Dtype::BF16, rows, None, &mut self.moe_out_f32, pf, st)?;
            } else {
                ex.run_prefill_f32_wts(&self.x_mixed, Dtype::BF16, rows, None, &mut self.moe_out_f32, pf, st)?;
            }
            // finish: bf16 out = bf16(routed + sigmoid(gate) * shared), the one cast
            finish_shared(&self.moe_out_f32, &self.shared_out_f32, &self.sh_gate_scalar, &mut self.moe_out, rows, h, st)?;
        } else {
            fn_moe::moe_topk_softmax(
                &self.router_logits,
                Some(&self.sh_gate_scalar),
                &mut self.topk_indices,
                &mut self.topk_weights,
                num_experts,
                top_k,
                rows,
                st,
            )?;
            fn_moe::coopmk_decode(
                &self.x_mixed,
                &self.topk_indices,
                &self.topk_weights,
                &tables,
                &mut self.act_workspace,
                &mut self.moe_out,
                h,
                interm,
                top_k + 1,
                rows,
                st,
            )?;
        }

        // 7. MLP hyper-connection post-inject
        fn_mhc::hc_post(&self.moe_out, None, &self.inj_mlp, &mut self.x_streams, h, hc, rows, &self.stream)?;
        Ok(())
    }

    fn compute_layers(&mut self, b: &RowBatch, mode: Mode, owed: bool, splice: &[ChunkSplice<'_>]) -> Result<(), ModelError> {
        let rows = b.rows;
        let (h, hc) = (self.cfg.hidden, self.cfg.hc_streams);
        let w = Arc::clone(&self.w);

        g_embed(&w.embed, &self.ids, &self.block_out, rows, h, self.cfg.vocab, &self.stream)?;
        // an image's tokens hold the tower's rows, not their placeholder embedding: over the embedded chunk, before the streams expand
        for op in splice {
            let f = crate::serve::feature_ref::<super::vision::FlashNextFeatures>(op.features)
                .ok_or_else(|| ModelError::Request("image features were not produced by this pack's tower".into()))?;
            if op.src_row + op.n > f.tokens || f.buf.bytes() < (op.src_row + op.n) * h * 2 {
                return Err(ModelError::Request("a feature splice outside the encoder's output".into()));
            }
            // SAFETY: bf16 rows of `h` elements; both ranges were checked against their buffers.
            unsafe {
                glue::copy_rows(
                    f.buf.ptr_at(op.src_row * h * 2).cast_const(),
                    h,
                    self.block_out.ptr_at(op.dst_row * h * 2),
                    h,
                    op.n,
                    h,
                    &self.stream,
                )?
            };
        }
        fn_mhc::hc_expand(&self.block_out, &mut self.x_streams, h, hc, rows, &self.stream)?;

        let (mut li, mut fi) = (0usize, 0usize);
        for (i, layer) in w.layers.iter().enumerate() {
            if let Some(p) = w.ple.as_ref().filter(|p| p.before_layer == i) {
                self.run_ple(p, b, mode)?;
            }
            let moe_layer = self.moe_pf.as_ref().map(|_| i);
            match layer.mixer {
                MixerWeights::Linear(_) => {
                    self.run_layer(layer, li, None, b, mode, moe_layer, owed)?;
                    li += 1;
                }
                MixerWeights::Full(_) => {
                    self.run_layer(layer, 0, Some(fi), b, mode, moe_layer, owed)?;
                    fi += 1;
                }
            }
            // the DFlash2 draft's tap of this layer's output (nothing without a draft)
            self.dflash_tap(i, rows)?;
        }
        self.collapse(&w.head_hc.mixer(), mode, rows)
    }

    /// The device work of one window: every layer, the full LM head, top-`count` per row. No host sync, no upload.
    /// `owed` folds the previous window's accepted rows into the window kernel (`gdn::window_owed`) instead of a
    /// separate eager commit pass.
    fn window_body(&mut self, b: &RowBatch, count: usize, owed: bool) -> Result<(), ModelError> {
        let rows = b.rows;
        self.compute_layers(b, Mode::Window, owed, &[])?;
        self.w.lm_head.forward(&self.x_mixed, &mut self.logits, rows, Dtype::BF16, Dtype::BF16, &mut self.ws, &self.stream)?;
        g_topk(&self.logits, rows, self.cfg.vocab, count, &self.topk_ids, &self.topk_vals, &self.topk_ws, &self.stream)
    }

    /// The LM head and top-`count` of the last row of the chunk now in `x_mixed`, always on exactly one row.
    fn candidates_of_last_row(&mut self, rows: usize, count: usize) -> Result<Option<Candidates>, ModelError> {
        if count == 0 || count > MAX_CANDIDATES {
            return Err(ModelError::Request(format!("candidate count must be 1..={MAX_CANDIDATES}, got {count}")));
        }
        let h = self.cfg.hidden;
        let last = self.x_mixed.subview((rows - 1) * h * 2, h * 2);
        self.w.lm_head.forward(&last, &mut self.logits, 1, Dtype::BF16, Dtype::BF16, &mut self.ws, &self.stream)?;
        g_topk(&self.logits, 1, self.cfg.vocab, count, &self.topk_ids, &self.topk_vals, &self.topk_ws, &self.stream)?;
        self.sync()?;
        let mut ids = vec![0i32; count];
        let mut vals = vec![0.0f32; count];
        self.topk_ids.download(&mut ids)?;
        self.topk_vals.download(&mut vals)?;
        Ok(Some(Candidates { rows: 1, count, ids, vals }))
    }

    /// The MTP cache's row at position 0 is never produced by the head: its first row pairs trunk position 0 with the
    /// token that follows it, which sits at position 1. Attention over positions `0..=p` reads that row, so write it as
    /// zeros before the head's first batch of a sequence instead of letting a recycled page decide a draft.
    fn zero_mtp_row0(&mut self, slot: usize) -> Result<(), ModelError> {
        if self.mtp_kv.is_none() {
            return Ok(());
        }
        put(&mut self.stage, &mut self.one_row.slot, &[slot as i32], &self.stream)?;
        put(&mut self.stage, &mut self.one_row.pos, &[0i32], &self.stream)?;
        let kv = self.mtp_kv.as_mut().expect("checked just above");
        attention::kv_write(&self.zero_kv, &self.zero_kv, &self.one_row, &self.table, kv, 1, &self.stream)?;
        Ok(())
    }

    fn note_stack(&mut self, b: &RowBatch) {
        self.stack.clear();
        for i in 0..b.n_seq() {
            let r = b.seq_rows(i);
            self.stack.push(StackSeg {
                slot: b.seq_slot[i] as usize,
                pos0: b.positions[r.start] as usize,
                row0: r.start,
                rows: r.len(),
            });
        }
    }

    /// The MTP head on `b` (tokens = the next tokens, positions = their positions) with input stacks read from `src`
    /// (`[rows][hc][h]` f32). Leaves the head's output stack in `mtp_streams` and, for each sequence, the draft (argmax over the
    /// first [`MTP_HEAD_N`] ids of the shared LM head) and its probability of its last row (`last[s]`, a row of `b`) in slot
    /// `s * MAX_DRAFTS + j` of the draft arrays. Device work only.
    fn mtp_body(&mut self, b: &RowBatch, src: StackSrc, mode: Mode, j: usize, last: &[usize]) -> Result<(), ModelError> {
        let rows = b.rows;
        let (h, hc) = (self.cfg.hidden, self.cfg.hc_streams);
        let w = Arc::clone(&self.w);
        let Some(mtp) = w.mtp.as_ref() else {
            return Err(ModelError::Request("this pack has no MTP head".into()));
        };
        // the head's collapse below overwrites the trunk rows in x_mixed
        self.mixed_rows = 0;
        g_embed(&w.embed, &self.ids, &self.block_out, rows, h, self.cfg.vocab, &self.stream)?;
        {
            let row = hc * h * 4;
            let stack = match src {
                StackSrc::Trunk(r) => self.x_streams.subview(r * row, rows * row),
                StackSrc::Head(r) => self.mtp_streams.subview(r * row, rows * row),
            };
            mtpk::input(
                &stack,
                &mtp.norm_hidden,
                &self.block_out,
                &mtp.norm_emb,
                &mut self.mtp_xs,
                &mut self.mtp_xe,
                rows,
                hc,
                h,
                EPS,
                &self.stream,
            )?;
        }
        lin_f16(
            &mtp.fc_hidden,
            &self.mtp_xs,
            &mut self.mtp_h,
            rows * hc,
            mode,
            &mut self.ws,
            &mut self.prefill_ws,
            &self.stream,
        )?;
        lin_f16(&mtp.fc_embedding, &self.mtp_xe, &mut self.mtp_e, rows, mode, &mut self.ws, &mut self.prefill_ws, &self.stream)?;
        mtpk::combine(&self.mtp_h, &self.mtp_e, &mut self.mtp_streams, rows, hc, h, &self.stream)?;
        // the decoder layer and the collapse run on the head's stack, swapped into x_streams
        std::mem::swap(&mut self.x_streams, &mut self.mtp_streams);
        let mix = mtp.mixer.as_ref().unwrap_or(&w.head_hc).mixer();
        let r = self.run_layer(&mtp.layer, 0, None, b, mode, None, false).and_then(|_| self.collapse(&mix, mode, rows));
        std::mem::swap(&mut self.x_streams, &mut self.mtp_streams);
        r?;
        // The draft reads only the first MTP_HEAD_N columns; the model's exact draft-head copy evaluates exactly those
        // 128-column strips, so it is the same function as the full head for the columns `pick` reads (the full head is
        // still the one used for target verification). The strip copy is a device copy of the same packed weights, so the
        // retained logits are bit-identical.
        let nv = draft_head_nv(self.cfg.vocab);
        // the head's logits are `[rows][width]`: the strip copy's width is the pick domain, the full head's the vocabulary
        let width = if self.draft_lm_head.is_some() { nv } else { self.cfg.vocab };
        let head = self.draft_lm_head.as_ref().unwrap_or(&self.w.lm_head);
        // the last row of each sequence, side by side: consecutive rows are read where they lie, scattered ones are copied together
        let n = last.len();
        let rows_in = if last.iter().enumerate().all(|(s, &r)| r == last[0] + s) {
            self.x_mixed.subview(last[0] * h * 2, n * h * 2)
        } else {
            for (s, &r) in last.iter().enumerate() {
                self.mtp_e.copy_range_from(s * h * 2, &self.x_mixed, r * h * 2, h * 2, &self.stream)?;
            }
            self.mtp_e.subview(0, n * h * 2)
        };
        head.forward(&rows_in, &mut self.logits, n, Dtype::BF16, Dtype::BF16, &mut self.ws, &self.stream)?;
        for s in 0..n {
            mtpk::pick(&self.logits, s * width, nv, &mut self.drafts_dev, &mut self.conf_dev, s * MAX_DRAFTS + j, &self.stream)?;
        }
        Ok(())
    }

    /// The MTP head on a prefill chunk (`mtp_after_prefill`): populates only the persistent MTP KV cache and QSA
    /// indexer state, skipping the stateless attention output, MoE, stream collapse, and LM head that
    /// `mtp_propose` does not read (its chain re-derives the head's row states from the trunk rows still on the
    /// stack). Falls back to the full `mtp_body` when the head's mixer is not the full attention one the skip is
    /// written for.
    fn mtp_prefill_body(&mut self, b: &RowBatch, src: StackSrc, mode: Mode) -> Result<(), ModelError> {
        if !matches!(self.w.mtp.as_ref().map(|m| &m.layer.mixer), Some(MixerWeights::Full(_))) {
            return self.mtp_body(b, src, mode, 0, &[b.rows - 1]);
        }
        let rows = b.rows;
        let (h, hc) = (self.cfg.hidden, self.cfg.hc_streams);
        let w = Arc::clone(&self.w);
        let Some(mtp) = w.mtp.as_ref() else {
            return Err(ModelError::Request("this pack has no MTP head".into()));
        };
        self.mixed_rows = 0;
        g_embed(&w.embed, &self.ids, &self.block_out, rows, h, self.cfg.vocab, &self.stream)?;
        {
            let row = hc * h * 4;
            let stack = match src {
                StackSrc::Trunk(r) => self.x_streams.subview(r * row, rows * row),
                StackSrc::Head(r) => self.mtp_streams.subview(r * row, rows * row),
            };
            mtpk::input(
                &stack,
                &mtp.norm_hidden,
                &self.block_out,
                &mtp.norm_emb,
                &mut self.mtp_xs,
                &mut self.mtp_xe,
                rows,
                hc,
                h,
                EPS,
                &self.stream,
            )?;
        }
        lin_f16(
            &mtp.fc_hidden,
            &self.mtp_xs,
            &mut self.mtp_h,
            rows * hc,
            mode,
            &mut self.ws,
            &mut self.prefill_ws,
            &self.stream,
        )?;
        lin_f16(&mtp.fc_embedding, &self.mtp_xe, &mut self.mtp_e, rows, mode, &mut self.ws, &mut self.prefill_ws, &self.stream)?;
        mtpk::combine(&self.mtp_h, &self.mtp_e, &mut self.mtp_streams, rows, hc, h, &self.stream)?;
        std::mem::swap(&mut self.x_streams, &mut self.mtp_streams);
        let r = (|| -> Result<(), ModelError> {
            self.pre_mix(&mtp.layer.attn_hc.mixer(), true, mode, rows)?;
            let MixerWeights::Full(m) = &mtp.layer.mixer else { unreachable!() };
            lin(&m.k_proj, &self.x_mixed, &mut self.fk, rows, mode, &mut self.ws, &mut self.prefill_ws, &self.stream)?;
            lin(&m.v_proj, &self.x_mixed, &mut self.fv, rows, mode, &mut self.ws, &mut self.prefill_ws, &self.stream)?;
            self.full_attn_prep(m, rows)?;
            let pages = self.mtp_kv.as_ref().ok_or_else(|| ModelError::Request("this pack has no MTP head".into()))?.n_blocks;
            let n_planes = if self.qsa { self.qsa_pool.len() } else { 0 };
            let plane = m.indexer.as_ref().filter(|_| n_planes > 0).map(|_| n_planes - 1);
            if let (Some(ix), Some(plane)) = (m.indexer.as_ref(), plane) {
                self.qsa_stage_pool(ix, b, plane, pages, rows, mode)?;
            }
            let st = &self.stream;
            let kv = self.mtp_kv.as_mut().ok_or_else(|| ModelError::Request("this pack has no MTP head".into()))?;
            attention::kv_write(&self.fk2, &self.fv, &self.rowidx, &self.table, kv, rows, st)?;
            Ok(())
        })();
        std::mem::swap(&mut self.x_streams, &mut self.mtp_streams);
        r
    }

    /// Device work of a draft chain over the sequences of `b` (`ends[s]`: the position of sequence `s`'s last catch-up row): the
    /// catch-up rows (draft 0 of each sequence from the last of its rows), then `k - 1` steps of one row per sequence whose tokens
    /// and positions are staged on the device from the previous step.
    fn mtp_chain(&mut self, b: &RowBatch, src: StackSrc, ends: &[usize], k: usize) -> Result<(), ModelError> {
        let n = b.n_seq();
        let last: Vec<usize> = (0..n).map(|s| b.seq_rows(s).end - 1).collect();
        self.mtp_body(b, src, Mode::Window, 0, &last)?;
        // step 1 reads the last row of each sequence's catch-up, which lie apart: side by side first, in place (row `s` is
        // written before any row after it is read, and `last[s] >= s`)
        let row = self.cfg.hc_streams * self.cfg.hidden * 4;
        let first = if last.iter().enumerate().all(|(s, &r)| r == last[0] + s) {
            last[0]
        } else {
            for (s, &r) in last.iter().enumerate().filter(|&(s, &r)| s != r) {
                self.mtp_streams.copy_within(s * row, r * row, row, &self.stream)?;
            }
            0
        };
        let rows: Vec<usize> = (0..n).collect();
        for j in 1..k {
            let io = mtpk::StepInputs {
                ids: &mut self.ids,
                positions: &mut self.positions,
                row_pos: &mut self.rowidx.pos,
                row_slot: &mut self.rowidx.slot,
                seq_start: &mut self.seq_start,
            };
            mtpk::stage(io, &self.seq_slot, &self.drafts_dev, &self.chain_pos, n, MAX_DRAFTS, j, &self.stream)?;
            // the host-side view of the step: only its shape and positions are read on the host
            let step: Vec<RowRequest> = (0..n)
                .map(|s| RowRequest { slot: b.seq_slot[s] as usize, first_position: (ends[s] + j) as u64, tokens: vec![0] })
                .collect();
            let b1 = RowBatch::from_requests(&step);
            // step 1 reads the rows gathered above, the later ones the previous step's, side by side
            let from = if j == 1 { StackSrc::Head(first) } else { StackSrc::Head(0) };
            self.mtp_body(&b1, from, Mode::Window, j, &rows)?;
        }
        Ok(())
    }

    /// Snapshot the load-time kernel branches in a graph key. Layer order, weight shapes and indexer placement are
    /// immutable for this model, and its graph caches are never shared with another model instance.
    fn graph_features(&self) -> GraphFeatures {
        let indexed = |layer: &FlashNextLayer| match &layer.mixer {
            MixerWeights::Full(m) => m.indexer.is_some(),
            MixerWeights::Linear(_) => false,
        };
        GraphFeatures {
            qsa_trunk: self.qsa && self.w.layers.iter().any(indexed),
            qsa_mtp: self.qsa && self.w.mtp.as_ref().is_some_and(|m| indexed(&m.layer)),
            ple: self.w.ple.is_some(),
            mtp: self.has_mtp(),
            fast: self.fast,
        }
    }

    fn window_graphs(&mut self) -> &mut GraphLru<WindowKey, Graph> {
        &mut self.graphs
    }

    fn chain_graphs(&mut self) -> &mut GraphLru<ChainKey, Graph> {
        &mut self.mtp_graphs
    }

    /// What the window and chain graph caches have done so far (`/metrics` through the backend's `graph_counters`).
    pub fn graph_stats(&self) -> GraphStats {
        GraphStats {
            window: self.graphs.stats,
            chain: self.mtp_graphs.stats,
            eager: self.graph_eager,
            capture_failures: self.graph_capture_failures,
        }
    }

    /// Run `body` for a window of live context `live` under the graph recorded for `key`: captured on first use, then
    /// replayed. The key's attention grid must cover the window (a graph sized for less context would read a stale grid),
    /// and the grid is what attention launches with while `body` runs, graphs on or off.
    fn run_graph<K: GraphKey>(
        &mut self,
        graphs: fn(&mut Self) -> &mut GraphLru<K, Graph>,
        key: K,
        live: usize,
        body: impl Fn(&mut Self) -> Result<(), ModelError>,
    ) -> Result<(), ModelError> {
        let grid = key.grid();
        if !grid.covers(live) {
            return Err(ModelError::Request(format!(
                "graph {key:?} covers {} tokens of context, the window needs {live}",
                grid.ctx()
            )));
        }
        self.attn_ctx = Some(grid.ctx());
        let r = if self.use_graphs {
            let mut map = graphs(self).take();
            let r = self.capture_and_launch(&mut map, key, body);
            *graphs(self) = map;
            r
        } else {
            self.graph_eager += 1;
            body(self)
        };
        self.attn_ctx = None;
        r
    }

    /// Replay the graph of `key`, capturing it first when it is not resident. A capture the runtime refuses leaves the cache
    /// untouched and runs the work eagerly instead. A new graph that finds the cache full evicts the least recently used one, after
    /// the stream has drained: the victim's last replay may still be executing, and the new graph has not been launched yet. The
    /// wait and the eviction issue no kernel, so the launches of a window are the same whatever is resident.
    fn capture_and_launch<K: GraphKey>(
        &mut self,
        map: &mut GraphLru<K, Graph>,
        key: K,
        body: impl Fn(&mut Self) -> Result<(), ModelError>,
    ) -> Result<(), ModelError> {
        if map.contains(&key) {
            map.stats.replays += 1;
        } else {
            let t0 = std::time::Instant::now();
            let cap = match Graph::begin(&self.stream) {
                Ok(c) => c,
                Err(e) if e.is_fatal() => return Err(ModelError::Cuda(e)),
                Err(e) => {
                    eprintln!("rexl3 level=warn graph capture refused ({e}): running Flash-Next windows eagerly");
                    self.use_graphs = false;
                    self.graph_capture_failures += 1;
                    self.graph_eager += 1;
                    return body(self);
                }
            };
            let ran = body(self);
            match cap.finish(ran) {
                Ok(g) => {
                    map.stats.captures += 1;
                    map.stats.capture_ms += t0.elapsed().as_secs_f64() * 1e3;
                    // `sync` (the stream, then the host stage it released), as every wait of the model is
                    let before = map.stats.evictions;
                    map.make_room(|| self.sync())?;
                    if logs_evictions(before, map.stats.evictions) {
                        eprintln!(
                            "rexl3 event=flash_next_graph_evicted kind={} evictions={} cap={}",
                            K::KIND,
                            map.stats.evictions,
                            map.cap()
                        );
                    }
                    map.insert(key, g);
                }
                Err(CaptureError::Closure(e)) => return Err(e),
                Err(e) => {
                    if let Some(f) = e.fatal() {
                        return Err(ModelError::Cuda(gb_cuda::CudaError(f.0)));
                    }
                    eprintln!("rexl3 level=warn {e}: running Flash-Next windows eagerly");
                    self.use_graphs = false;
                    self.graph_capture_failures += 1;
                    self.graph_eager += 1;
                    return body(self);
                }
            }
        }
        map.get(&key).expect("resident or just inserted").launch(&self.stream)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The model's stream is non-blocking, so a write on the legacy default stream (`DevBuf::upload`, `BlockTable::upload`,
    /// `RowIndex::upload`: a pageable `cudaMemcpy` that can return before its DMA lands; `DevBuf::zeroed`: an asynchronous
    /// `cudaMemset`) is not ordered before the kernels that read it. Every per-step input must go through `put` / `put_table`
    /// (queued on the model's stream from bytes the stage keeps), buffers are made only while the model is built, the build
    /// settles their zeroing before the first step, and every stream sync also releases the stage.
    #[test]
    fn every_per_step_upload_is_queued_on_the_models_stream() {
        let code = include_str!("model.rs").split("#[cfg(test)]").next().unwrap();
        let code_of = |line: &'static str| line.split("//").next().unwrap();
        // the receiver of every plain upload: only the stage, and the legacy arms of the test hook inside `put` / `put_table`
        let call = [".up", "load("].concat();
        let mut receivers: Vec<(usize, String)> = Vec::new();
        for (i, line) in code.lines().enumerate() {
            let c = code_of(line);
            if let Some(at) = c.find(&call) {
                let recv = c[..at].rsplit(|ch: char| !(ch.is_alphanumeric() || ch == '_' || ch == '.')).next().unwrap();
                receivers.push((i + 1, recv.to_string()));
            }
        }
        let bad: Vec<_> = receivers.iter().filter(|(_, r)| !matches!(r.as_str(), "stage" | "dst" | "table")).collect();
        assert!(bad.is_empty(), "a model buffer is written on the legacy default stream (line, receiver): {bad:?}");
        assert_eq!(receivers.len(), 5, "put: stage + two legacy arms; put_table: two legacy arms; got {receivers:?}");
        // no buffer is made (zeroed or uploaded on the legacy stream) after the model is built
        let built = code.find("    pub fn vocab_size(").expect("the first method after `new`");
        for pat in ["zeroed(", "zeroed_view(", "from_slice(", "from_host("] {
            if let Some(at) = code[built..].find(pat) {
                let line = code[..built + at].lines().count();
                panic!("`{pat}` at line {line}: a buffer made after the build is written on the legacy default stream");
            }
        }
        // `new` settles the legacy-stream work of the build before it returns
        let new = &code[code.find("    pub fn new(cfg: FlashNextConfig").expect("FlashNextModel::new")..built];
        let tail = &new[new.rfind("m.bytes_scratch = m.scratch_bytes();").expect("the end of new")..];
        assert!(tail.contains("gb_cuda::rt::device_sync()?;"), "`new` returns before its legacy-stream zeroing has landed");
        // the stage's buffers are released only after the stream they were queued on has been waited for
        assert!(!code.contains(&["self.stream", ".sync()"].concat()), "a stream sync that does not release the stage");
        // and the engine's mode is the ordered one (only the GPU race test switches it)
        assert_eq!(upload_mode(), UploadMode::Ordered);
    }

    #[test]
    fn draft_head_nv_is_the_capped_pick_domain() {
        assert_eq!(draft_head_nv(248_320), MTP_HEAD_N);
        assert_eq!(draft_head_nv(MTP_HEAD_N), MTP_HEAD_N);
        assert_eq!(draft_head_nv(10_000), 10_000, "smaller vocabs are the whole domain");
        assert_eq!(draft_head_nv(0), 0);
    }

    #[test]
    fn draft_head_shape_checks_fail_closed() {
        // aligned width >= 8192, and the checkpoint head must cover the candidate domain
        assert!(check_draft_head_shapes(MTP_HEAD_N, 248_320).is_ok());
        assert!(check_draft_head_shapes(8192, 8192).is_ok());
        assert!(check_draft_head_shapes(8191, 248_320).is_err(), "< 8192 refused");
        assert!(check_draft_head_shapes(8192 + 64, 248_320).is_err(), "unaligned refused");
        assert!(check_draft_head_shapes(MTP_HEAD_N, 65535).is_err(), "head narrower than the domain refused");
    }

    #[test]
    fn draft_head_prefix_bytes_match_the_strip_copy_layout() {
        // The real Qwen3.8-Flash-Next LM head: k=2560, 5-bit EXL3, nv=65536 (MTP_HEAD_N).
        let (k, nv, bits) = (2560usize, MTP_HEAD_N, 5usize);
        let bytes = draft_head_prefix_bytes(k, nv, bits);
        // stored trellis [K/16, N/16, 16*bits] int16 + fp16 suh [K] + svh [N]
        let trellis = (k / 16) * (nv / 128) * 64 * bits * 4;
        assert_eq!(bytes, trellis + k * 2 + nv * 2);
        assert_eq!(bytes, 104_993_792, "the plan's +100.13 MiB for the 262K contract");
        let mib = bytes as f64 / (1024.0 * 1024.0);
        assert!((mib - 100.13).abs() < 0.01, "the +100.13 MiB the experiment measured (got {mib})");
    }

    #[test]
    fn pinned_prefill_boot_checks_every_trunk_and_mtp_row_shape() {
        let trunk = [(128, 256)];
        let mtp_hidden = [(512, 512)];
        let mtp_embedding = [(512, 128)];
        let shapes = pinned_prefill_shapes(&trunk, &mtp_hidden, &mtp_embedding, 2, 8);
        for (m, k, n, dtype) in [
            (1, 128, 256, Dtype::BF16),
            (8, 128, 256, Dtype::BF16),
            (7, 128, 256, Dtype::BF16),
            (2, 512, 512, Dtype::F16),
            (16, 512, 512, Dtype::F16),
            (14, 512, 512, Dtype::F16),
            (1, 512, 128, Dtype::F16),
            (8, 512, 128, Dtype::F16),
            (7, 512, 128, Dtype::F16),
        ] {
            assert!(shapes.contains(&(m, k, n, dtype)), "missing {m} x {k} x {n} {dtype:?}");
        }
        assert_eq!(shapes.len(), 8 + 8 + 8, "one check per reachable m and unique (k,n,dtype)");
    }

    #[test]
    fn pinned_prefill_boot_seam_initializes_then_checks_each_shape_fail_closed() {
        let shapes = [(1, 128, 256, Dtype::BF16), (8, 128, 256, Dtype::BF16), (7, 128, 256, Dtype::BF16)];
        use std::cell::RefCell;
        let calls = RefCell::new(Vec::new());
        let result = run_pinned_prefill_boot(
            &shapes,
            || {
                calls.borrow_mut().push((0, 0, 0, Dtype::BF16));
                Ok(())
            },
            |m, k, n, dtype| {
                calls.borrow_mut().push((m, k, n, dtype));
                if m == 7 {
                    Err("unsupported tail".to_owned())
                } else {
                    Ok(())
                }
            },
        );
        assert!(result.unwrap_err().contains("unsupported tail"));
        let calls = calls.into_inner();
        assert_eq!(calls[0], (0, 0, 0, Dtype::BF16), "initialization must precede validation");
        assert_eq!(&calls[1..], &shapes[..]);
    }

    #[test]
    fn attention_grid_buckets_cover_their_window_and_nothing_larger() {
        // power-of-two buckets of 512-token chunks, capped at the context and never below the live window
        assert_eq!(AttnGrid::cover(1, 8192).ctx(), 512);
        assert_eq!(AttnGrid::cover(512, 8192).ctx(), 512);
        assert_eq!(AttnGrid::cover(513, 8192).ctx(), 1024);
        assert_eq!(AttnGrid::cover(1537, 8192).ctx(), 2048);
        assert_eq!(AttnGrid::cover(5000, 6000).ctx(), 6000);
        assert_eq!(AttnGrid::cover(7000, 6000).ctx(), 7000);
        let g = AttnGrid::cover(700, 8192);
        assert!(g.covers(700) && g.covers(1024) && !g.covers(1025));
        // the grid is part of the key: the same window shape in another bucket is another graph
        let features = GraphFeatures { qsa_trunk: true, qsa_mtp: true, ple: true, mtp: true, fast: true };
        let k = |live| {
            let b = RowBatch::from_requests(&[RowRequest { slot: 0, first_position: 100, tokens: vec![1; 4] }]);
            WindowKey::for_batch(&b, 1, AttnGrid::cover(live, 8192), features)
        };
        assert_eq!(k(600), k(1000));
        assert_ne!(k(1000), k(1100));
    }

    #[test]
    fn window_keys_separate_qsa_splits_inside_one_grid_bucket() {
        let f = GraphFeatures { qsa_trunk: true, qsa_mtp: true, ple: true, mtp: true, fast: true };
        let batch = |first| RowBatch::from_requests(&[RowRequest { slot: 0, first_position: first, tokens: vec![1; 4] }]);
        let key = |first| {
            let b = batch(first);
            WindowKey::for_batch(&b, 1, AttnGrid::cover(first as usize + 4, 8192), f)
        };
        assert_ne!(key(2046), key(2048), "dense/dense/sparse/sparse and all sparse share a grid");
        assert_eq!(key(2046), key(2046));
        assert_eq!(key(2048), key(2200), "positions inside one stable sparse pattern reuse a graph");
    }

    #[test]
    fn graph_keys_cover_host_dispatch_decisions() {
        let f = GraphFeatures { qsa_trunk: true, qsa_mtp: true, ple: true, mtp: true, fast: true };
        let b = |first, sizes: &[usize]| {
            RowBatch::from_requests(
                &sizes
                    .iter()
                    .enumerate()
                    .map(|(slot, &n)| RowRequest { slot, first_position: first, tokens: vec![1; n] })
                    .collect::<Vec<_>>(),
            )
        };
        let g = AttnGrid::cover(2054, 8192);
        let base = WindowKey::for_batch(&b(2046, &[2, 2]), 2, g, f);
        let cases = [
            ("QSA row run mask", WindowKey::for_batch(&b(2048, &[2, 2]), 2, g, f)),
            ("row count", WindowKey::for_batch(&b(2046, &[2, 2, 1]), 2, g, f)),
            ("sequence count", WindowKey::for_batch(&b(2046, &[4]), 2, g, f)),
            ("rows per sequence / boundaries", WindowKey::for_batch(&b(2046, &[1, 3]), 2, g, f)),
            ("candidate count", WindowKey::for_batch(&b(2046, &[2, 2]), 3, g, f)),
            ("attention grid", WindowKey::for_batch(&b(2046, &[2, 2]), 2, AttnGrid::cover(4100, 8192), f)),
            ("QSA indexer", WindowKey::for_batch(&b(2046, &[2, 2]), 2, g, GraphFeatures { qsa_trunk: false, ..f })),
            ("PLE stage", WindowKey::for_batch(&b(2046, &[2, 2]), 2, g, GraphFeatures { ple: false, ..f })),
            ("MTP presence", WindowKey::for_batch(&b(2046, &[2, 2]), 2, g, GraphFeatures { mtp: false, ..f })),
            ("fast HC dispatch", WindowKey::for_batch(&b(2046, &[2, 2]), 2, g, GraphFeatures { fast: false, ..f })),
        ];
        for (branch, key) in cases {
            assert_ne!(base, key, "{branch}");
        }

        let catchup = b(2046, &[4]);
        let chain =
            |first, rows, src, drafts, grid, features| ChainKey::for_chain(&b(first, &[rows]), src, drafts, grid, features);
        let base = ChainKey::for_chain(&catchup, 0, 3, g, f);
        let cases = [
            ("catch-up QSA split", chain(2048, 4, 0, 3, g, f)),
            ("step QSA split", chain(2045, 4, 0, 3, g, f)),
            ("catch-up rows", chain(2046, 3, 0, 3, g, f)),
            ("source trunk row", chain(2046, 4, 1, 3, g, f)),
            ("draft count", chain(2046, 4, 0, 2, g, f)),
            ("attention grid", chain(2046, 4, 0, 3, AttnGrid::cover(4100, 8192), f)),
            ("MTP QSA indexer", chain(2046, 4, 0, 3, g, GraphFeatures { qsa_mtp: false, ..f })),
            ("MTP presence", chain(2046, 4, 0, 3, g, GraphFeatures { mtp: false, ..f })),
            ("PLE stage", chain(2046, 4, 0, 3, g, GraphFeatures { ple: false, ..f })),
            ("fast HC dispatch", chain(2046, 4, 0, 3, g, GraphFeatures { fast: false, ..f })),
        ];
        for (branch, key) in cases {
            assert_ne!(base, key, "{branch}");
        }
        assert_eq!(base, ChainKey::for_chain(&catchup, 0, 3, g, f));
        let before = chain(2043, 4, 0, 3, g, f);
        let across = chain(2044, 4, 0, 3, g, f);
        assert_eq!(before.sparse_catchup, across.sparse_catchup, "both catch-up runs are dense");
        assert_ne!(before.sparse_steps, across.sparse_steps, "the second draft crosses the QSA threshold");
        assert_ne!(before, across);
    }

    /// One drafted, verified pass over a prompt of `n` synthetic tokens from an empty slot 0: the MTP drafts, a five-row window
    /// and a four-row window (ids and value bits). 2046 / 2047 straddle the row-2048 QSA switch inside a window and between
    /// catch-up and chained MTP steps; 2051 is sparse throughout.
    type ScriptOut = (Vec<u32>, (Vec<i32>, Vec<u32>), (Vec<i32>, Vec<u32>));
    fn qsa_threshold_script(m: &mut FlashNextModel, n: usize) -> ScriptOut {
        m.begin_slot(0).unwrap();
        let vocab = m.vocab_size() as u64;
        let prompt: Vec<u32> = (0..n).map(|i| ((i as u64 * 2_654_435_761) % (vocab - 16) + 8) as u32).collect();
        let path = PrefillPath::for_prompt(n);
        let mut last = None;
        for first in (0..n).step_by(m.opts.prefill_rows) {
            let end = (first + m.opts.prefill_rows).min(n);
            let chunk = &prompt[first..end];
            let b = RowBatch::from_requests(&[RowRequest { slot: 0, first_position: first as u64, tokens: chunk.to_vec() }]);
            last = m.prefill_chunk(&b, path, (end == n).then_some(1)).unwrap();
            m.mtp_after_prefill(0, first, chunk, prompt.get(end).copied(), path).unwrap();
        }
        let next = last.unwrap().ids[0] as u32;
        let mut history = prompt;
        history.push(next);
        let drafts = m.mtp_propose(0, &history, 4).unwrap();
        assert!(!drafts.is_empty());
        let window = |m: &mut FlashNextModel, first, tokens: Vec<u32>| {
            let b = RowBatch::from_requests(&[RowRequest { slot: 0, first_position: first as u64, tokens }]);
            let out = m.window_candidates(&b, 4).unwrap();
            m.commit(0, b.rows);
            m.flush().unwrap();
            (out.ids, out.vals.iter().map(|v| v.to_bits()).collect::<Vec<_>>())
        };
        let crossing = window(m, n, vec![next; 5]);
        let sparse = window(m, n + 5, vec![next; 4]);
        (drafts, crossing, sparse)
    }

    /// Real-pack gate: no model load or CUDA context on the CPU test path. Run only on an idle GPU after the pause.
    #[test]
    fn real_pack_graph_replay_equals_eager_across_qsa_threshold() {
        use std::path::PathBuf;
        if std::env::var("REXL3_FN_REAL").ok().as_deref() != Some("1") {
            eprintln!("not run: REXL3_FN_REAL=1 and REXL3_FLASH_NEXT_DIR are required for graph parity");
            return;
        }
        let dir = PathBuf::from(std::env::var("REXL3_FLASH_NEXT_DIR").expect("set the real-pack directory"));
        assert!(dir.join("config.json").exists(), "missing real-pack config.json");
        assert_ne!(std::env::var("REXL3_QSA").ok().as_deref(), Some("0"), "graph threshold parity requires QSA");
        assert!(gb_cuda::device_available(), "real-pack graph parity needs an idle CUDA device");
        let opts = ModelOptions { slots: 1, kv_pages: 64, max_context: 8192, prefill_rows: 1024, warm: false };
        let mut m = FlashNextModel::load(&dir, opts).unwrap();
        assert!(m.graph_features().qsa_trunk && m.graph_features().qsa_mtp, "pack needs both QSA indexers");
        assert!(m.has_mtp(), "pack needs the MTP head");

        let run = qsa_threshold_script;

        m.use_graphs = false;
        let eager: Vec<_> = [2046, 2047, 2051].map(|n| run(&mut m, n)).into();
        m.use_graphs = true;
        let captured: Vec<_> = [2046, 2047, 2051].map(|n| run(&mut m, n)).into();
        assert!(m.use_graphs && !m.graphs.is_empty() && !m.mtp_graphs.is_empty(), "capture refused; parity would be vacuous");
        assert_eq!(captured, eager, "capture differs bit for bit from eager");
        let sizes = (m.graphs.len(), m.mtp_graphs.len());
        let replayed: Vec<_> = [2046, 2047, 2051].map(|n| run(&mut m, n)).into();
        assert_eq!((m.graphs.len(), m.mtp_graphs.len()), sizes, "expected replay, not new captures");
        assert_eq!(replayed, eager, "replayed windows / MTP chains differ bit for bit from eager");
    }

    /// Real-pack gate: the bound never reaches a bit. With room for two window graphs and one chain graph the script below needs
    /// more shapes than fit (three five-row windows that differ by their QSA split, one four-row window they share, a chain per
    /// prompt length), so every pass evicts graphs and captures them again: the first prompt's shapes are captured, evicted and
    /// captured again when the script returns to it. Each pass must equal the eager run bit for bit, the caches must stay at their
    /// caps, and the counters must show the evictions, the re-captures and the replays of the shared shape.
    #[test]
    fn real_pack_evicted_graphs_are_recaptured_to_the_same_bits() {
        use std::path::PathBuf;
        if std::env::var("REXL3_FN_REAL").ok().as_deref() != Some("1") {
            eprintln!("not run: REXL3_FN_REAL=1 and REXL3_FLASH_NEXT_DIR are required for graph eviction parity");
            return;
        }
        let dir = PathBuf::from(std::env::var("REXL3_FLASH_NEXT_DIR").expect("set the real-pack directory"));
        assert_ne!(std::env::var("REXL3_QSA").ok().as_deref(), Some("0"), "the script's shapes differ by their QSA split");
        assert!(gb_cuda::device_available(), "graph eviction parity needs an idle CUDA device");
        let opts = ModelOptions { slots: 1, kv_pages: 64, max_context: 8192, prefill_rows: 1024, warm: false };
        let mut m = FlashNextModel::load(&dir, opts).unwrap();
        assert!(m.has_mtp(), "pack needs the MTP head");
        const SCRIPT: [usize; 4] = [2046, 2047, 2051, 2046];
        const CAPS: (usize, usize) = (2, 1);

        m.use_graphs = false;
        let eager: Vec<_> = SCRIPT.map(|n| qsa_threshold_script(&mut m, n)).into();
        assert_eq!(eager[0], eager[3], "the script is a function of the prompt alone");
        assert!(m.graphs.is_empty() && m.mtp_graphs.is_empty(), "the eager pass captured nothing");

        m.use_graphs = true;
        m.graphs.set_cap(CAPS.0);
        m.mtp_graphs.set_cap(CAPS.1);
        for pass in 0..2 {
            let before = m.graph_stats();
            let bounded: Vec<_> = SCRIPT.map(|n| qsa_threshold_script(&mut m, n)).into();
            let after = m.graph_stats();
            assert!(m.use_graphs, "a capture was refused; the pass ran eagerly");
            assert_eq!(after.eager, before.eager, "pass {pass}: nothing ran eagerly");
            assert_eq!(bounded, eager, "pass {pass}: an evicted and re-captured graph differs bit for bit from eager");
            assert_eq!((m.graphs.len(), m.mtp_graphs.len()), CAPS, "pass {pass}: the caches sit at their caps");
            let (w, c) = (after.window, after.chain);
            assert_eq!(w.captures - w.evictions, CAPS.0 as u64, "pass {pass}: window residents are captures less evictions");
            assert_eq!(c.captures - c.evictions, CAPS.1 as u64, "pass {pass}: chain residents are captures less evictions");
            // more captures than the cache holds: the script's shapes do not fit, and returning to the first prompt re-captures
            assert!(w.captures - before.window.captures > CAPS.0 as u64, "pass {pass}: windows {before:?} -> {after:?}");
            assert!(c.captures - before.chain.captures > CAPS.1 as u64, "pass {pass}: chains {before:?} -> {after:?}");
            assert!(w.evictions > before.window.evictions && c.evictions > before.chain.evictions, "pass {pass}: no eviction");
            assert!(w.replays > before.window.replays, "pass {pass}: the shared window shape replays");
            assert!(w.capture_ms > before.window.capture_ms && c.capture_ms > before.chain.capture_ms);
        }
        eprintln!("graph eviction parity: {:?}", m.graph_stats());
    }

    /// Real-pack gate: Finding 5 of the P0-A adversarial review. Consecutive
    /// `window_candidates_dv` + `commit` + `mtp_propose` rounds: the second window on (and every
    /// window after it) defers the previous window's commit into its own in-graph `gdn::window_owed`
    /// fold (`prepare_owed_for_window` returns owed when the pending commit's sequences match the new
    /// window), so the S-half commit never runs as a standalone pass. `window_par` flips on every
    /// window, so two deferred windows cover both record parities. The deferred stream must match an
    /// eager `flush()`-per-round reference bit for bit, across capture and replay, with a stable
    /// graph count (replay really happens).
    #[test]
    fn real_pack_deferred_commit_replay_equals_eager_mtp_rounds() {
        use std::path::PathBuf;
        if std::env::var("REXL3_FN_REAL").ok().as_deref() != Some("1") {
            eprintln!("not run: REXL3_FN_REAL=1 and REXL3_FLASH_NEXT_DIR are required for deferred-commit parity");
            return;
        }
        let dir = PathBuf::from(std::env::var("REXL3_FLASH_NEXT_DIR").expect("set the real-pack directory"));
        assert!(dir.join("config.json").exists(), "missing real-pack config.json");
        assert_ne!(std::env::var("REXL3_QSA").ok().as_deref(), Some("0"), "graph threshold parity requires QSA");
        assert!(gb_cuda::device_available(), "real-pack graph parity needs an idle CUDA device");
        let opts = ModelOptions { slots: 1, kv_pages: 64, max_context: 8192, prefill_rows: 1024, warm: false };

        // One round = verify window (device-side greedy gather) + commit + MTP propose.
        // `eager_flush`: run `flush()` between rounds so each window's commit runs eagerly
        // (`owed=false`); without it the next window defers the commit in-graph (`owed=true`).
        // Each run loads a fresh model so the record parity (`window_par`) and the deferred-commit
        // bookkeeping start from the same state, like separate processes would.
        const N: usize = 128;
        const ROWS: usize = 3;
        const KEEP: usize = 2;
        const CNT: usize = 4;
        let run = |dir: &PathBuf, graphs: bool, eager_flush: bool| {
            let mut m = FlashNextModel::load(dir, opts).unwrap();
            m.use_graphs = graphs;
            m.begin_slot(0).unwrap();
            let vocab = m.vocab_size() as u64;
            let prompt: Vec<u32> = (0..N).map(|i| ((i as u64 * 2_654_435_761) % (vocab - 16) + 8) as u32).collect();
            let path = PrefillPath::for_prompt(N);
            let mut last = None;
            for first in (0..N).step_by(m.opts.prefill_rows) {
                let end = (first + m.opts.prefill_rows).min(N);
                let chunk = &prompt[first..end];
                let b = RowBatch::from_requests(&[RowRequest { slot: 0, first_position: first as u64, tokens: chunk.to_vec() }]);
                last = m.prefill_chunk(&b, path, (end == N).then_some(1)).unwrap();
                m.mtp_after_prefill(0, first, chunk, prompt.get(end).copied(), path).unwrap();
            }
            let next = last.unwrap().ids[0] as u32;
            let mut history = prompt;
            history.push(next);
            let _first = m.mtp_propose(0, &history, 4).unwrap();
            let mut outs: Vec<Vec<(u32, u32)>> = Vec::new();
            let mut pos = N;
            for _round in 0..3 {
                if eager_flush {
                    m.flush().unwrap(); // consume the pending commit eagerly before the next window
                }
                let b = RowBatch::from_requests(&[RowRequest { slot: 0, first_position: pos as u64, tokens: vec![next; ROWS] }]);
                let c = m.window_candidates_dv(&b, CNT).unwrap().expect("dv window returns candidates");
                m.commit(0, KEEP);
                outs.push(c.ids.iter().zip(&c.vals).map(|(&i, &v)| (i as u32, v.to_bits())).collect());
                history.extend(vec![next; ROWS]);
                m.mtp_propose(0, &history, 4).unwrap();
                pos += ROWS;
            }
            (outs, m.graphs.len(), m.mtp_graphs.len())
        };

        let eager = run(&dir, false, true).0;
        let captured = run(&dir, true, false);
        let (gcap, mgcap) = (captured.1, captured.2);
        assert!(gcap > 0 && mgcap > 0, "capture refused; parity would be vacuous");
        assert_eq!(captured.0, eager, "deferred commit differs bit for bit from eager flush across MTP rounds");
        let replayed = run(&dir, true, false);
        assert_eq!((replayed.1, replayed.2), (gcap, mgcap), "expected replay, not new captures");
        assert_eq!(replayed.0, eager, "replayed deferred windows differ bit for bit from eager flush");
    }

    /// The one switch a prefill chunk is allowed to make, and the row counts that must not change it.
    #[test]
    fn the_prefill_path_follows_the_prompt_total_and_not_the_chunk() {
        assert_eq!(PrefillPath::GEMV_MAX_PROMPT, MAX_DECODE_ROWS);
        for total in [1, 2, 64, 127, 128] {
            assert_eq!(PrefillPath::for_prompt(total), PrefillPath::Gemv, "total {total}");
        }
        for total in [129, 256, 1000, 4096] {
            assert_eq!(PrefillPath::for_prompt(total), PrefillPath::Tiled, "total {total}");
        }
        // a 1-row tail of a long prompt is Tiled, like every other chunk of it
        assert_eq!(PrefillPath::for_prompt(4096), PrefillPath::for_prompt(129));
    }

    // ---- grouped MoE prefill switch (REXL3_FLASH_NEXT_GROUPED_MOE_PREFILL) ----

    #[test]
    fn the_grouped_moe_switch_is_on_by_default_and_only_zero_turns_it_off() {
        // unset means on: the shipped default. Only an explicit "0" opts out (debugging).
        std::env::remove_var("REXL3_FLASH_NEXT_GROUPED_MOE_PREFILL");
        assert!(grouped_moe_switch());
        std::env::set_var("REXL3_FLASH_NEXT_GROUPED_MOE_PREFILL", "0");
        assert!(!grouped_moe_switch());
        std::env::set_var("REXL3_FLASH_NEXT_GROUPED_MOE_PREFILL", "1");
        assert!(grouped_moe_switch());
        std::env::set_var("REXL3_FLASH_NEXT_GROUPED_MOE_PREFILL", "on");
        assert!(grouped_moe_switch());
        std::env::set_var("REXL3_FLASH_NEXT_GROUPED_MOE_PREFILL", "true");
        assert!(grouped_moe_switch());
        std::env::remove_var("REXL3_FLASH_NEXT_GROUPED_MOE_PREFILL");
    }

    // ---- hcg pre-mix: the declared prefill contract, no switch ----

    #[test]
    fn the_hcg_pre_mix_is_unconditional_on_the_family_shapes() {
        // The compensated-fp16 hcg pre-mix is the declared prefill contract: it engages for every qualifying
        // shape (H % 4 == 0, hc >= 1, rank >= 1 — the exact Flash-Next dims qualify). There is no switch.
        assert!(hcg_applies(2560, 4, 320)); // the family's exact dims
        assert!(hcg_applies(2560, 2, 64));
        assert!(!hcg_applies(2561, 4, 320)); // H % 4 != 0
        assert!(!hcg_applies(2560, 0, 320)); // no streams
        assert!(!hcg_applies(2560, 4, 0)); // no rank
    }

    #[test]
    fn the_hcg_pre_mix_only_engages_in_tiled_prefill() {
        // the contract applies for the process but is exercised only in the tiled prefill chunk; decode and
        // GEMV prefill always keep the fp32 `hcx::pre` reference
        assert!(!hcg_for_mode(true, Mode::Window));
        assert!(!hcg_for_mode(true, Mode::Prefill(PrefillPath::Gemv)));
        assert!(hcg_for_mode(true, Mode::Prefill(PrefillPath::Tiled)));
    }

    #[test]
    fn the_hcg_env_switch_was_removed() {
        // Regression guard: the HCG pre-mix switch env name (\x52EXL3_FLASH_NEXT_HCG_PREFILL) was deleted
        // (the pre-mix is unconditional). No reader
        // may come back in the model source and no registry entry may be re-added (check_switches.py --ci also
        // flags drift). The env name is spelled with a hex-escaped leading character so check_switches' code
        // scan (which flags any REXL3_* literal in crates/src) does not mistake the guard for a live reader.
        let hcg_switch = "\x52EXL3_FLASH_NEXT_HCG_PREFILL";
        let src = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/src/families/qwen_flash_next/model.rs")).unwrap();
        assert!(!src.contains(hcg_switch));
        let registry = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../tools/switch_registry.json")).unwrap();
        assert!(!registry.contains(hcg_switch));
    }

    // ---- stateless MTP prefill skip: automatic, no switch (the env opt-ins for the skip and the
    // parallel plan builder were removed; both are the only paths now) ----

    #[test]
    fn removed_stateless_and_planner_switches_have_no_readers() {
        // Regression guard: the two switches were deleted. No reader may come back in the model source and
        // no registry entry may be re-added (check_switches.py --ci also flags drift). The automatic paths are
        // pinned: the stateless skip body is called unconditionally from `mtp_after_prefill` (the only MTP-head
        // body a prefill chunk runs; `mtp_chain` and decode windows always keep the full `mtp_body`), and the
        // parallel plan builder is the only builder (`use_parallel_plan(true)` at load).
        // The env names are spelled with a hex-escaped leading character so check_switches' code scan (which
        // flags any REXL3_* literal in crates/src) does not mistake the guard for a live reader.
        let stateless_switch = "\x52EXL3_FLASH_NEXT_STATELESS_MTP_PREFILL";
        let planner_switch = "\x52EXL3_FLASH_NEXT_MOE_PLAN_PARALLEL";
        let src = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/src/families/qwen_flash_next/model.rs")).unwrap();
        assert!(!src.contains(stateless_switch));
        assert!(!src.contains(planner_switch));
        assert!(src.contains("self.mtp_prefill_body(&b, StackSrc::Trunk(0), mode)?;"));
        assert!(src.contains("p.use_parallel_plan(true);"));
        let registry = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../tools/switch_registry.json")).unwrap();
        assert!(!registry.contains(stateless_switch));
        assert!(!registry.contains(planner_switch));
    }

    #[test]
    fn flash_next_moe_dims_are_exact_for_the_family_and_none_otherwise() {
        // the exact Flash-Next shapes: hidden 2560, inter 640, 512 experts, top-k 10
        let d = flash_next_moe_dims(2560, 640, 512, 10).unwrap();
        assert_eq!(d.hidden, 2560);
        // the qwen4_moe geometry: hidden 2,048, inter 512, 256 experts top-8 (the MiniCPM-V-4.7 MoE shape)
        let m = flash_next_moe_dims(2048, 512, 256, 8).unwrap();
        assert_eq!((m.hidden, m.inter, m.experts, m.topk), (2048, 512, 256, 8));
        assert_eq!(d.inter, 640);
        assert_eq!(d.experts, 512);
        assert_eq!(d.topk, 10);
        // scale/limit are the CoopMK path's, verified against the pack config (no `routed_scaling_factor` key:
        // Qwen3 routes with softmax over the gate logits + top-k + renormalisation, the weights are final as the
        // `moe_topk_softmax` kernel writes them) and against `coopmk_decode` (it takes no `limit` argument: its
        // SwiGLU is unclamped, so `limit <= 0` disables the grouped kernels' clamps).
        assert_eq!(d.scale, 1.0);
        assert_eq!(d.limit, 0.0);
        // unsupported shapes fall back (None) rather than mis-route
        assert!(flash_next_moe_dims(2561, 640, 512, 10).is_none()); // hidden % 128 != 0
        assert!(flash_next_moe_dims(2560, 641, 512, 10).is_none()); // inter % 128 != 0
        assert!(flash_next_moe_dims(2560, 640, 0, 10).is_none()); // no experts
        assert!(flash_next_moe_dims(2560, 640, 512, 0).is_none()); // topk 0
        assert!(flash_next_moe_dims(2560, 640, 512, 32).is_none()); // topk > 16
        assert!(flash_next_moe_dims(2560, 640, 16, 17).is_none()); // topk > experts
    }

    /// Real-pack gate (`REXL3_FN_REAL=1`, `REXL3_FLASH_NEXT_DIR`, an idle CUDA device): on every MoE layer of the pack the
    /// ring-fed expert GEMMs (`gb_cuda::fn_moe_prefill`) give the per-item launches' routed sum and every pair's output bit
    /// for bit, on random rows with uniform and skewed random routing: every layer at a full chunk and at 2,478 rows, three
    /// layers at each of 1, 17, 129, 300 and 1,000 rows as well.
    #[test]
    fn real_pack_ring_fed_expert_gemms_equal_the_per_item_launches_on_every_layer() {
        if std::env::var("REXL3_FN_REAL").ok().as_deref() != Some("1") {
            eprintln!("not run: REXL3_FN_REAL=1 and REXL3_FLASH_NEXT_DIR are required");
            return;
        }
        let dir = std::path::PathBuf::from(std::env::var("REXL3_FLASH_NEXT_DIR").expect("set the real-pack directory"));
        assert!(gb_cuda::device_available(), "needs an idle CUDA device");
        let opts = ModelOptions { slots: 1, kv_pages: 64, max_context: 8192, prefill_rows: 4096, warm: false };
        let mut m = FlashNextModel::load(&dir, opts).unwrap();
        let layers = m.moe_experts.len();
        assert!(layers > 0 && m.moe_experts.iter().all(Option::is_some), "every layer takes the grouped prefill");
        let d = m.moe_experts[0].as_ref().unwrap().dims;
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let (mut compared, mut cases) = (0usize, 0usize);
        for li in 0..layers {
            let every = [0, layers / 2, layers - 1].contains(&li);
            for rows in [1usize, 17, 129, 300, 1000, 2478, 4096] {
                if !every && rows < 2478 {
                    continue;
                }
                let skewed = (li + rows) % 2 == 1;
                let p = rows * d.topk;
                let mut pick = Vec::with_capacity(p);
                for _ in 0..rows {
                    let mut chosen: Vec<i32> = Vec::new();
                    while chosen.len() < d.topk {
                        let u = (next() >> 11) as f64 / (1u64 << 53) as f64;
                        let c = if skewed {
                            ((1.0 / (u + 1e-6)) as usize - 1).min(d.experts - 1)
                        } else {
                            (u * d.experts as f64) as usize
                        };
                        if !chosen.contains(&(c as i32)) {
                            chosen.push(c as i32);
                        }
                    }
                    pick.extend(chosen);
                }
                let wts: Vec<f32> = (0..p).map(|_| 0.02 + 0.3 * ((next() >> 40) as f32 / 16_777_216.0)).collect();
                // bf16 rows of a unit normal (the sum of four uniforms, scaled)
                let x: Vec<u16> = (0..rows * d.hidden)
                    .map(|_| {
                        let v = next();
                        let s = (0..4).map(|i| ((v >> (16 * i)) & 0xffff) as f32 / 65536.0).sum::<f32>() - 2.0;
                        gb_cuda::dsv4_attn::bf16_bits(s * 1.7)
                    })
                    .collect();
                let x = DevBuf::from_slice(&x).unwrap();
                let ex = m.moe_experts[li].as_ref().unwrap();
                let pf = m.moe_pf.as_mut().unwrap();
                assert!(ex.ring_prefill(pf), "layer {li}: the ring-fed GEMMs take every layer of this pack");
                let mut run = |ring: bool, poison: u8| {
                    pf.poison(poison, &m.stream).unwrap();
                    // the model's stream is non-blocking: the poison must land before the legacy-stream uploads below
                    m.stream.sync().unwrap();
                    pf.set_picks_f32(&pick, &wts).unwrap();
                    let mut out = DevBuf::zeroed(rows * d.hidden * 4).unwrap();
                    gb_cuda::rt::device_sync().unwrap();
                    if ring {
                        ex.run_prefill_ring_f32_wts(&x, Dtype::BF16, rows, None, &mut out, pf, &m.stream).unwrap();
                    } else {
                        ex.run_prefill_f32_wts(&x, Dtype::BF16, rows, None, &mut out, pf, &m.stream).unwrap();
                    }
                    m.stream.sync().unwrap();
                    let y: Vec<u32> = pf.y_pairs.to_vec().unwrap();
                    (out.to_vec::<u32>().unwrap(), y[..p * d.hidden].to_vec())
                };
                let (out_a, y_a) = run(false, 0x3c);
                let (out_b, y_b) = run(true, 0xc3);
                assert!(out_a.iter().any(|&v| v != 0), "layer {li} rows {rows}: degenerate output");
                assert!(out_a == out_b, "layer {li} rows {rows}: the routed sum differs");
                assert!(y_a == y_b, "layer {li} rows {rows}: a pair's output differs");
                compared += out_a.len() + y_a.len();
                cases += 1;
            }
        }
        println!("FNPF-REAL {layers} layers, {cases} cases, {compared} fp32 values compared, 0 differ");
    }

    #[test]
    fn grouped_prefill_scratch_sizes_match_the_layout_for_the_exact_dims() {
        let d = flash_next_moe_dims(2560, 640, 512, 10).unwrap();
        for rows in [1, 128, 1024, 4096] {
            let sum: usize = PrefillScratch::items_for(&d, rows).unwrap().iter().map(|(_, b)| b).sum();
            assert_eq!(PrefillScratch::bytes_for(&d, rows).unwrap(), sum, "bytes_for == items sum at {rows} rows");
            // every item is listed exactly once and the buffers are 4-byte multiples
            let names: Vec<&str> = PrefillScratch::items_for(&d, rows).unwrap().iter().map(|(n, _)| *n).collect();
            let unique: std::collections::BTreeSet<&str> = names.iter().copied().collect();
            assert_eq!(unique.len(), names.len(), "duplicate item name");
            assert!(PrefillScratch::items_for(&d, rows).unwrap().iter().all(|(_, b)| b % 4 == 0));
        }
    }

    #[test]
    fn the_grouped_route_representation_is_the_coopmk_route_without_the_shared_slot() {
        // The grouped path routes with the same kernel as CoopMK (`moe_topk_softmax`) but without the shared-gate slot
        // (the shared expert runs separately), so its output is `rows * top_k` entries and the scratch's arrays hold:
        // - picks: the router's u32 ids as the i32 bits (expert ids < 512 < 2^31), slot order preserved;
        // - weights: the router's f32 values, kept f32 end-to-end in `wts_f32` (the f32 combine reads them as written;
        //   no f32 -> fp16 rounding) — the fp16 `wts` buffer exists for the other families' path.
        use gb_exl3::f16::f64_to_f16;
        let e = 512usize;
        let ids: Vec<u32> = (0..16).map(|r| ((r * 37 + 11) % e) as u32).collect();
        let wts_f32: Vec<f32> = (0..16).map(|i| ((i as f32) * 0.1) + 0.05).collect();
        let pairs: Vec<(i32, u16)> = ids.iter().zip(&wts_f32).map(|(&id, &w)| (id as i32, f64_to_f16(w as f64))).collect();
        for (k, &(pick, w16)) in pairs.iter().enumerate() {
            assert!(pick >= 0 && (pick as usize) < e, "slot {k}: pick {pick} inside [0, E)");
            assert_eq!(pick as u32, ids[k], "slot {k}: the pick's bits are the router's id bits");
            assert_eq!(w16, f64_to_f16(wts_f32[k] as f64), "slot {k}: the fp16 rounding the f32 variant avoids");
        }
        // slot order is preserved: the pairs are the router's in order
        assert_eq!(pairs[0], (11, f64_to_f16(0.05)));
        assert_eq!(pairs[15], ((15 * 37 + 11) % e as i32, f64_to_f16(1.55)));
        // the scratch prices the f32 weights twice the fp16 slot-count bytes, in the order the router writes them
        let d = flash_next_moe_dims(2560, 640, 512, 10).unwrap();
        for rows in [1usize, 257, 4096] {
            let items = PrefillScratch::items_for(&d, rows).unwrap();
            let get = |n: &str| items.iter().find(|x| x.0 == n).map(|x| x.1).unwrap_or(0);
            assert_eq!(get("wts"), rows * 10 * 2);
            assert_eq!(get("wts_f32"), rows * 10 * 4);
        }
    }

    #[test]
    fn the_finish_is_routed_plus_sigmoid_scaled_shared_in_one_bf16_round() {
        // The finish kernel: out = bf16(routed + sigmoid(gate) * shared) — one fp32 accumulate, one bf16 round: the
        // CoopMK slot combine's arithmetic (routed slots summed in slot order, the shared slot weighted by its sigmoid
        // added last, stored bf16 once). At gate 0 the sigmoid is exactly 0.5 (1 / (1 + expf(0)) == 1/2), so the host
        // mirror is exact. The scan also checks the single-round property is real: rounding the shared term separately
        // first would differ on some values.
        use gb_cuda::dsv4_attn::{bf16_bits, bf16_bits_to_f32};
        let sig = 0.5f32;
        let mut differs = None;
        'outer: for ai in 0..4000 {
            let a = (ai as f32) * 0.001 + 0.05;
            for bi in 0..4000 {
                let b = (bi as f32) * 0.001 + 0.05;
                let one_round = bf16_bits(a + b * sig);
                let separate = bf16_bits(bf16_bits_to_f32(bf16_bits(a)) + bf16_bits_to_f32(bf16_bits(b)) * sig);
                if one_round != separate {
                    differs = Some((a, b, one_round, separate));
                    break 'outer;
                }
            }
        }
        assert!(differs.is_some(), "found no value where a separate shared round would differ");
        let (a, b, one_round, separate) = differs.unwrap();
        assert_ne!(one_round, separate, "the single cast and a pre-rounded shared differ at ({a}, {b})");
        assert_eq!(bf16_bits(a + b * sig), one_round, "the kernel's expression is the one cast");
    }
}

/// Append the unused part of a committed pre-chain continuation only after all GPU drafts agree with its prefix.
pub fn extend_pre_chain_continuation(drafts: &mut Vec<u32>, cont: &[u32], k_max: usize) {
    if !drafts.is_empty() && drafts.len() <= cont.len() && drafts.iter().zip(cont).all(|(a, b)| a == b) {
        let room = k_max.saturating_sub(drafts.len());
        drafts.extend(cont[drafts.len()..].iter().take(room).copied());
    }
}

/// Bounded multi-gram lookup: `committed` is the length of the verified prefix of `history` (the committed tokens).
/// The matched continuation slice is taken strictly from that prefix (`m + gram + take <= committed`), so a lookup can
/// never copy out of the unverified draft tail appended to `history` (adversarial review, finding 2.1.2).
pub fn pld_multigram_bounded(history: &[u32], committed: usize, max_add: usize, min_gram: usize) -> Option<Vec<u32>> {
    let n = history.len();
    let committed = committed.min(n);
    let lo = n.saturating_sub(4096 + 4);
    for gram in [5usize, 4, 3] {
        if gram < min_gram || n < gram + 2 || max_add == 0 {
            continue;
        }
        let cap = match gram {
            5 => 4,
            4 => 3,
            _ => 2,
        };
        let q = &history[n - gram..];
        // the match must start early enough that at least one continuation token is committed
        if committed < gram + 1 {
            continue;
        }
        let hi = (n - gram - 1).min(committed - gram - 1);
        if lo > hi {
            continue;
        }
        let mut m = hi;
        loop {
            if history[m..m + gram] == *q {
                let take = max_add.min(committed - (m + gram)).min(cap);
                if take > 0 {
                    return Some(history[m + gram..m + gram + take].to_vec());
                }
                return None;
            }
            if m == lo {
                break;
            }
            m -= 1;
        }
    }
    None
}

/// Multi-gram prompt lookup: try the longest suffix repeat first (5-gram, then 4-gram, then — only when `min_gram`
/// allows it — 3-gram), returning the tokens that followed the most recent earlier occurrence of the suffix ending at
/// the last token of `history` (= tokens || drafts). Caps: 4 tokens from a 5-gram, 3 from a 4-gram, 2 from a 3-gram.
/// A longer match is a stronger predictor of the continuation; a 3-gram match is weak, so it is only used for a
/// high-confidence lone `d0` (see the caller). Greedy verification is lossless regardless of match quality.
fn pld_multigram(history: &[u32], max_add: usize, min_gram: usize) -> Option<Vec<u32>> {
    pld_multigram_bounded(history, history.len(), max_add, min_gram)
}

#[cfg(test)]
mod pld_tests {
    use super::{extend_pre_chain_continuation, pld_multigram, pld_multigram_bounded};

    #[test]
    fn pre_chain_handoff_accepts_one_or_two_agreeing_gpu_drafts() {
        for mut drafts in [vec![10], vec![10, 11]] {
            extend_pre_chain_continuation(&mut drafts, &[10, 11, 12, 13], 6);
            assert_eq!(drafts, vec![10, 11, 12, 13]);
        }
    }

    #[test]
    fn pre_chain_handoff_rejects_disagreement_and_respects_capacity() {
        let mut drafts = vec![10, 99];
        extend_pre_chain_continuation(&mut drafts, &[10, 11, 12], 6);
        assert_eq!(drafts, vec![10, 99]);
        let mut drafts = vec![10, 11];
        extend_pre_chain_continuation(&mut drafts, &[10, 11, 12, 13], 3);
        assert_eq!(drafts, vec![10, 11, 12]);
        let mut empty = Vec::new();
        extend_pre_chain_continuation(&mut empty, &[10, 11], 6);
        assert!(empty.is_empty());
    }

    #[test]
    fn bounded_lookup_never_copies_the_draft_tail() {
        // tokens = [1,2,3,4] with drafts = [5] appended: the only 4-gram match for (1,2,3,4) sits at m = 0 and its
        // continuation (index 4) is the DRAFT token, not a committed one. The bounded lookup must refuse it.
        let history = [1u32, 2, 3, 4, 5];
        assert_eq!(pld_multigram_bounded(&history, 4, 3, 4), None);
        // with the continuation committed, the same lookup returns it
        let history = [1u32, 2, 3, 4, 5, 1, 2, 3, 4];
        assert_eq!(pld_multigram_bounded(&history, 5, 3, 4), Some(vec![5]));
        // and the continuation is truncated at the committed boundary even when the draft tail extends the match
        let history = [1u32, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4];
        assert_eq!(pld_multigram_bounded(&history, 5, 3, 4), Some(vec![5]));
        assert_eq!(pld_multigram_bounded(&history, 6, 3, 4), Some(vec![5, 6]));
        assert_eq!(pld_multigram_bounded(&history, 7, 3, 4), Some(vec![5, 6, 7]));
    }

    #[test]
    fn multigram_prefers_the_longest_match() {
        // history = [9, 1,2,3,4,5, 8, 1,2,3,4,5]: both a 4-gram and a 5-gram repeat; the 5-gram's continuation is 8.
        let h = [9u32, 1, 2, 3, 4, 5, 8, 1, 2, 3, 4, 5];
        assert_eq!(pld_multigram(&h, 3, 4), Some(vec![8, 1, 2]));
    }

    #[test]
    fn multigram_four_gram_caps_at_three() {
        let h = [7u32, 1, 2, 3, 4, 10, 11, 12, 13, 0, 1, 2, 3, 4];
        assert_eq!(pld_multigram(&h, 6, 4), Some(vec![10, 11, 12]));
    }

    #[test]
    fn multigram_three_gram_needs_the_gate() {
        let h = [7u32, 1, 2, 3, 10, 11, 12, 0, 1, 2, 3];
        assert_eq!(pld_multigram(&h, 3, 4), None);
        assert_eq!(pld_multigram(&h, 3, 3), Some(vec![10, 11]));
    }

    #[test]
    fn multigram_never_repeats_the_suffix_itself() {
        // the only occurrence of the suffix is the query's own tail: no continuation is available.
        let h = [1u32, 2, 3, 4];
        assert_eq!(pld_multigram(&h, 3, 3), None);
        let h = [1u32, 2, 3, 4, 1, 2, 3, 4];
        assert_eq!(pld_multigram(&h, 3, 4), Some(vec![1, 2, 3]));
    }

    #[test]
    fn multigram_respects_max_add() {
        let h = [7u32, 1, 2, 3, 4, 10, 11, 12, 0, 1, 2, 3, 4];
        assert_eq!(pld_multigram(&h, 1, 4), Some(vec![10]));
        assert_eq!(pld_multigram(&h, 0, 4), None);
    }
}
