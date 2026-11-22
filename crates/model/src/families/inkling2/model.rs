//! One tensor-parallel rank of Inkling 2 Small: its weights, its slots' state and the forward of a step (docs/PORT-SPEC.md 3.2,
//! the layer schedule, op by op on the kernels of `gb_cuda::inkling2` and `gb_cuda::inkling2_attn`).
//!
//! **A step** is a prefill chunk (one or more prompts' consecutive rows, at most `prefill_rows`) or a window (decode and verify
//! rows, at most `window_rows`, at most [`SLOT_WINDOW_ROWS`] a slot). Per layer `i` (`first` = `i % 6 == 0`):
//!
//! ```text
//! x      = i == 0 ? rmsnorm(P, attn_norm) : mix(B, P | attn_queries[i-1], norms)       (3 outputs on a global layer: q, k, v)
//! q|gate|r|sink = x_q W^T;  k|taps = x_k W^T;  v|taps = x_v W^T                          (bf16; the rank's heads)
//! prologue (K/V conv over the slot's state, clips, value norm, tau, bias table, int8 KV write) -> attention -> ring write (local)
//! a      = attn_sconv(allreduce(bf16(attn_out W_o^T)))                                  (f32 rank-order sum, bf16 on read)
//! first ? B.append(P)
//! m_in   = mix(B, first ? a : P + a | mlp_queries[i], mlp_norm)
//! P      = mlp_sconv(allreduce(MoE_partial(m_in))) + (first ? a : P + a)                (the conv's fused residual)
//! ```
//!
//! then `h = mix(B, P | output_query, norm)`, the rank's vocabulary shard (soft-capped, padding masked), its top-k and the gathered
//! top-k ([`gb_cuda::inkling2::vocab`]). Every collective is the one-shot exchange with the operands summed in rank order (the
//! ring's summation order would depend on the message size, i.e. on the rows of the step), so a row's bits do not depend on the
//! other rows of its step: concurrent == solo, chunked == whole, decode == prefill.
//!
//! **State.** A prefill chunk advances every state it touches at once. A window leaves the conv states as they were and records its
//! rows' raw conv inputs; `commit(slot, keep)` is recorded and applied before the next step (or `begin_slot`) touches anything, from
//! the window's records and its row plan: the attention's K/V conv by `inkling2_attn::conv_commit` with the per-row `keep`, the two
//! output convs by `conv::commit` from the per-slot records. K/V themselves live at absolute positions (int8 pages, rings) and are
//! rewritten before anything reads a rejected row's.

use super::config::Inkling2Config;
use super::device::{DevLayer, DevWeights};
use super::memory::{self, Tp, DRAFT_PLANE, KB_LD, MAX_CANDIDATES, QB_COLS, QB_LD, QKV_COLS, QKV_LD, SLOT_WINDOW_ROWS};
use super::vision::Inkling2Splice;
use crate::error::ModelError;
use crate::forward::Candidates;
use crate::kvtables::{KvError, KvTables};
use crate::memory::MemoryOptions;
use crate::rows::RowBatch;
use gb_cuda::attention::BlockTable;
use gb_cuda::inkling2::conv::{self, CommitDesc, ConvIn, Residual, RowDesc};
use gb_cuda::inkling2::dspark::{
    self, CommitSeg, DraftComm, Drafter, DrafterOptions, ProposeOpts, ProposeReq, SlotBook, TargetTables, DRAFTS, TAP_ROW,
};
use gb_cuda::inkling2::linear::{l2_warm, linear, DequantCache, LinOut};
use gb_cuda::inkling2::mix::mix;
use gb_cuda::inkling2::moe::{dims as moe_dims, SoftcapAct};
use gb_cuda::inkling2::vocab::{self, Shard};
use gb_cuda::inkling2_attn::{self as attn, ConvState, Kv, LayerKind, LayerWeights, Mat, Proj, Ring, Rows};
use gb_cuda::moe::MoeScratch;
use gb_cuda::moe_owned::OwnScratch;
use gb_cuda::moe_prefill::PrefillScratch;
use gb_cuda::nccl::NcclComm;
use gb_cuda::nemotron_attn::NemoKv;
use gb_cuda::roce_mesh::RoceMesh;
use gb_cuda::rt::{Event, HostStage};
use gb_cuda::{glue, graph, CudaError, DevBuf, Stream};
use std::path::PathBuf;
use std::sync::Arc;

/// Sizing of one rank's model, from the memory plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelOptions {
    pub slots: usize,
    /// KV pages of the pool (each 256 tokens of all 8 global layers, and of the drafter's layer 2 when it drafts).
    pub kv_pages: usize,
    pub max_context: usize,
    /// Rows of the widest prefill chunk.
    pub prefill_rows: usize,
    /// Rows of the widest window (all slots).
    pub window_rows: usize,
    /// Whether the rank runs the DSpark drafter (`--spec dspark|auto`): its weights, state, taps and layer-2 plane.
    pub drafter: bool,
}

impl ModelOptions {
    /// The memory model's settings these options are priced at (the tower is rank 0's encoder's, priced by the plan, not here).
    pub fn memory_options(&self) -> MemoryOptions {
        MemoryOptions {
            window_rows: self.window_rows,
            prefill_rows: self.prefill_rows,
            max_context: self.max_context,
            mtp: self.drafter,
            vision: None,
            trees: false,
        }
    }
}

/// Messages of at least this many bytes are summed as a reduce-scatter and an all-gather ([`NcclComm::rsag_sum_f32`]): half the
/// network bytes and a quarter of the sum work, the same bits, two network hops instead of one. A prefill chunk's partial is 75 MB;
/// a decode window's is 0.15 MB, the drafter's under 0.6 MB, the vocabulary exchange smaller: those stay one-shot, where the hop
/// count decides. The choice is a function of the message size, the same on every rank.
const RSAG_MIN_BYTES: usize = 2 << 20;

/// The group's collective: the operands summed in rank order, exchanged over NCCL as a one-shot (`NcclComm::oneshot_sum_f32`) or,
/// for large messages, as a reduce-scatter and an all-gather (`NcclComm::rsag_sum_f32`), both the same bits. Its staging is
/// reserved for the widest message of a step at boot.
pub struct GroupComm {
    pub comm: NcclComm,
    pub ranks: usize,
    pub max_bytes: usize,
    /// Rank partials (every f32 exactly a bf16) go as 2 bytes an element, [`GroupComm::sum_part`]: the same bits (`REXL3_INKLING2_PART_BF16=0` turns it off).
    part_bf16: bool,
    /// Lab guard (`REXL3_INKLING2_PART_CHECK=1`): the pack traps on a partial that is not bf16-valued.
    part_check: bool,
    /// A rank partial of a large message (the reduce-scatter size) sends the bf16 halves in the reduce-scatter, [`NcclComm::rsag_sum_bf16_valued`]:
    /// the same bits (`REXL3_INKLING2_RS_BF16=0` turns it off). Needs `part_bf16`.
    rs_bf16: bool,
    /// With `rs_bf16`, a large sum whose every consumer rounds it to bf16 on read (the target's convs) also gathers in bf16 and leaves `bf16(sum)` as f32
    /// in the buffer, [`GroupComm::sum_part_rounded`] (`REXL3_INKLING2_AG_BF16=0` turns it off).
    ag_bf16: bool,
    /// The RoCE mesh (`gb_cuda::roce_mesh`): the sums whose message fits its slots go over it instead of NCCL, the same bits (`None`: NCCL only).
    pub mesh: Option<RoceMesh>,
}

impl GroupComm {
    pub fn new(comm: NcclComm, ranks: usize, max_bytes: usize) -> Self {
        let flag = |name: &str, default: bool| std::env::var(name).map_or(default, |v| v != "0");
        Self {
            comm,
            ranks,
            max_bytes,
            part_bf16: flag("REXL3_INKLING2_PART_BF16", true),
            part_check: flag("REXL3_INKLING2_PART_CHECK", false),
            rs_bf16: flag("REXL3_INKLING2_RS_BF16", true),
            ag_bf16: flag("REXL3_INKLING2_AG_BF16", true),
            mesh: None,
        }
    }

    /// In-place sum across the ranks of a rank's layer partial: `count` f32, each exactly a bf16 (the attention output projection's
    /// `LinOut::F32OfBf16`, the MoE combine's `bf16(acc)`, the drafter's two). Below the reduce-scatter size the one-shot sends the bf16
    /// halves, half the bytes of [`GroupComm::sum`]; the sum is the same rank-order f32 sum of the same values, so the result is bit-identical.
    fn sum_part(&self, buf: &mut DevBuf, count: usize, st: &Stream) -> Result<(), CudaError> {
        if self.ranks == 1 {
            return Ok(());
        }
        if count * 4 > self.max_bytes {
            return Err(CudaError(gb_cuda::nccl::ERR_BAD_ARGUMENT));
        }
        if let Some(m) = self.mesh.as_ref() {
            if count * 2 <= m.cap_bytes() {
                return m.sum_bf16_valued(buf, 0, count, self.part_check, st);
            }
        }
        let big = count * 4 >= RSAG_MIN_BYTES && self.comm.rsag_applies(count);
        if self.part_bf16 && !big {
            return self.comm.oneshot_sum_bf16_valued(buf, 0, count, self.part_check, st);
        }
        if self.part_bf16 && self.rs_bf16 && big {
            return self.comm.rsag_sum_bf16_valued(buf, 0, count, self.part_check, st);
        }
        self.sum(buf, count, st)
    }

    /// [`GroupComm::sum_part`] for a sum whose every consumer rounds it to bf16 when it reads it (the target's attention-output and MoE convs read
    /// their input as `ConvIn::F32`, `__float2bfloat16_rn`): a large message also gathers in bf16, and `buf` holds `bf16(sum)` as f32, which those
    /// consumers read as the very same bf16, so every downstream bit is unchanged. Not for the drafter's sums (its add+norm reads the f32 sum) nor for
    /// `exact_f32` (an oracle dump of the f32 sum): those take [`GroupComm::sum_part`].
    fn sum_part_rounded(&self, buf: &mut DevBuf, count: usize, exact_f32: bool, st: &Stream) -> Result<(), CudaError> {
        let big = count * 4 >= RSAG_MIN_BYTES && self.comm.rsag_applies(count);
        let on_mesh = self.mesh.as_ref().is_some_and(|m| count * 2 <= m.cap_bytes());
        if self.ranks > 1
            && count * 4 <= self.max_bytes
            && big
            && !on_mesh
            && !exact_f32
            && self.part_bf16
            && self.rs_bf16
            && self.ag_bf16
        {
            return self.comm.rsag_sum_bf16_valued_rounded(buf, 0, count, self.part_check, st);
        }
        self.sum_part(buf, count, st)
    }

    /// In-place sum of `count` f32 of `buf` across the ranks, on `st`.
    fn sum(&self, buf: &mut DevBuf, count: usize, st: &Stream) -> Result<(), CudaError> {
        if self.ranks == 1 {
            return Ok(());
        }
        if count * 4 > self.max_bytes {
            return Err(CudaError(gb_cuda::nccl::ERR_BAD_ARGUMENT));
        }
        if let Some(m) = self.mesh.as_ref() {
            if count * 4 <= m.cap_bytes() {
                return m.sum_f32(buf, 0, count, st);
            }
        }
        if count * 4 >= RSAG_MIN_BYTES && self.comm.rsag_applies(count) {
            return self.comm.rsag_sum_f32(buf, 0, count, st);
        }
        self.comm.oneshot_sum_f32(buf, 0, count, st)
    }
}

/// A drafter error as the rank's: a device error is the device's, a refusal a request error.
fn draft_err(e: dspark::DraftError) -> ModelError {
    match e {
        dspark::DraftError::Cuda(c) => ModelError::Cuda(c),
        dspark::DraftError::Refused(why) => ModelError::Request(why),
    }
}

/// The drafter's all-reduce: the target's own rank-order sum (`DraftComm`'s contract is the target's), on the rank's stream.
struct RankComm<'a>(&'a GroupComm);

impl DraftComm for RankComm<'_> {
    fn allreduce_sum_f32(&mut self, buf: &mut DevBuf, n: usize, st: &Stream) -> Result<(), CudaError> {
        self.0.sum(buf, n, st)
    }

    fn allreduce_part_f32(&mut self, buf: &mut DevBuf, n: usize, st: &Stream) -> Result<(), CudaError> {
        self.0.sum_part(buf, n, st)
    }
}

/// The rank's DSpark drafter: its weights and state, `embed_norm` as bf16 (a proposal's anchor row), and the step's taps
/// (`[rows][8][4608]` bf16, every row of the last prefill chunk or window: the partial block entering target layers 5, 11, …, 41
/// as stored and the final norm's output), from which a prefill chunk and a window's commit feed the drafter's context.
struct RankDraft {
    d: Drafter,
    embed_norm: DevBuf,
    taps: DevBuf,
    /// `tap_of[layer]`: the tap the partial block entering `layer` fills (the last tap is the final norm's output).
    tap_of: Vec<Option<usize>>,
}

/// One prefix-cache snapshot held by a snapshot slot: the sequence length it was taken at, the pages it holds a reference to (its
/// last one partial when `len` is not a page multiple) and the drafter's book.
#[derive(Clone, Debug)]
struct SnapMeta {
    len: usize,
    pages: Vec<u32>,
    book: Option<SlotBook>,
}

/// The rank's prefix-cache snapshot slots (`enable_snapshots`): one device region of `slots x bytes`, a slot's state laid out as
/// [`SnapLayout`] says.
struct SnapPool {
    buf: DevBuf,
    bytes: usize,
    held: Vec<Option<SnapMeta>>,
}

/// What a snapshot holds, in order: the 40 local rings' rows of the slot, every layer's K/V conv state, its attention and MoE
/// output conv states, then the drafter's rings and `f_rnn` (`Drafter::save_slot`).
struct SnapLayout {
    ring: usize,
    kv_conv: usize,
    out_conv: usize,
    draft: usize,
}

impl SnapLayout {
    fn total(&self, locals: usize, layers: usize) -> usize {
        locals * self.ring + layers * (self.kv_conv + 2 * self.out_conv) + self.draft
    }
}

/// A snapshot's content digest (what the group's book compares at restore): its length, its pages with their pool generations, and
/// the drafter's book.
fn snap_digest(len: usize, pages: &[u32], gens: &[u32], book: Option<SlotBook>) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut eat = |x: u64| {
        for b in x.to_le_bytes() {
            h = (h ^ b as u64).wrapping_mul(0x0100_0000_01b3);
        }
    };
    eat(len as u64);
    for (p, g) in pages.iter().zip(gens) {
        eat(*p as u64);
        eat(*g as u64);
    }
    if let Some(b) = book {
        eat(b.len as u64);
        eat(b.high.map_or(u64::MAX, |x| x as u64));
        eat(b.frnn_at.map_or(u64::MAX, |x| x as u64));
    }
    h
}

/// Where the oracle dump goes (`REXL3_INKLING2_DUMP=<dir>`): every prefill chunk's logits shard on every rank, and on rank 0 the
/// partial block entering every layer, the final norm output and the router's picks (the layout `bench/tools/merge_dump.py` of the
/// recipe reads).
pub const DUMP_ENV: &str = "REXL3_INKLING2_DUMP";

/// With the dump on, `REXL3_INKLING2_DUMP_OPS=1` also writes rank 0's per-layer sub-op outputs of every prefill chunk, for the
/// recipe's teacher-forced oracle comparison (`oracle/teacher_force.py`): the attention core of rank 0's 12 heads, the attention
/// output after `attn_sconv`, the MoE input, the router logits and the all-reduced MoE output.
pub const DUMP_OPS_ENV: &str = "REXL3_INKLING2_DUMP_OPS";

/// With the dump on, `REXL3_INKLING2_DUMP_LOGITS_ONLY=1` writes only every rank's logits shard of every prefill chunk: rank 0 keeps no
/// per-layer capture, so prefill chunks run exactly as in serving (the two-lane path included) and two engines' logits files compare
/// byte for byte (`cmp`): every row's final-norm output reaches all of its 50,264 columns on each rank.
pub const DUMP_LOGITS_ONLY_ENV: &str = "REXL3_INKLING2_DUMP_LOGITS_ONLY";

struct Dump {
    dir: PathBuf,
    chunk: usize,
    ops: bool,
    /// Only the logits shards are written ([`DUMP_LOGITS_ONLY_ENV`]).
    logits_only: bool,
}

/// Rank 0's per-layer sub-op outputs of one prefill chunk (`[layers, rows, width]` each, little-endian bytes).
#[derive(Default)]
struct OpsDump {
    /// bf16 `[rows, 1536]`: the attention core output of rank 0's query heads 0..12 (before `wo`).
    core: Vec<u8>,
    /// bf16 `[rows, hidden]`: `a = attn_sconv(allreduce(wo partials))`.
    attn: Vec<u8>,
    /// bf16 `[rows, hidden]`: the MoE input (mix + `mlp_norm`).
    mlp_in: Vec<u8>,
    /// f32 `[rows, experts]`: the router logits.
    router_logits: Vec<u8>,
    /// f32 `[rows, hidden]`: the all-reduced MoE output (the rank-order sum of the bf16 rank partials), before `mlp_sconv`.
    moe: Vec<u8>,
}

/// Appends the first `bytes` of a device buffer to `into` (after the stream's work).
fn grab_raw(st: &Stream, buf: &DevBuf, bytes: usize, into: &mut Vec<u8>) -> Result<(), ModelError> {
    st.sync()?;
    let at = into.len();
    into.resize(at + bytes, 0);
    buf.download_range(0, &mut into[at..])?;
    Ok(())
}

/// The step's buffers ([`memory::step_items`], allocated by name and size).
struct Bufs {
    ids: DevBuf,
    /// The completed blocks, the running partial block and its successor (10 buffers of `[rows, hidden]` bf16).
    res: Vec<DevBuf>,
    xq: DevBuf,
    xk: DevBuf,
    xv: DevBuf,
    xm: DevBuf,
    qb: DevBuf,
    kb: DevBuf,
    vb: DevBuf,
    ao: DevBuf,
    rec_pf: DevBuf,
    /// Dequantized copies of the MXINT8 attention weights for the prefill's wide kernels (empty when those groups are served in bf16).
    dq: DequantCache,
    part: DevBuf,
    aconv: DevBuf,
    desc: DevBuf,
    cdesc: DevBuf,
    rlogits: DevBuf,
    pick: DevBuf,
    wts: DevBuf,
    h_rows: DevBuf,
    logits: DevBuf,
    exch: DevBuf,
    tvals: DevBuf,
    tids: DevBuf,
}

/// A window whose commits are not applied yet: its segments `(slot, first row, rows, first position)` and the rows each slot keeps.
struct Pending {
    segs: Vec<(usize, usize, usize, usize)>,
    keep: Vec<Option<usize>>,
}

/// The per-layer pointer tables of the batched commit (`REXL3_INKLING2_COMMIT_LAYERS=0` keeps one launch per layer and conv): the attention and
/// MoE output convs' (window record, state) pairs, all attention entries then all MoE ones, and the KV convs'. Device addresses, built once.
struct CommitTabs {
    conv: DevBuf,
    kv: attn::KvCommitTable,
}

/// One rank.
pub struct Inkling2Rank {
    pub cfg: Inkling2Config,
    pub tp: Tp,
    pub opts: ModelOptions,
    w: DevWeights,
    comm: Arc<GroupComm>,
    st: Stream,
    stage: HostStage,
    /// Per global layer (by global ordinal) the int8 pages; `global_of[layer]` is the ordinal.
    kv: Vec<NemoKv>,
    global_of: Vec<Option<usize>>,
    /// Per local layer (by local ordinal) the ring; `local_of[layer]`.
    rings: Vec<Ring>,
    local_of: Vec<Option<usize>>,
    kv_conv: Vec<ConvState>,
    attn_state: Vec<DevBuf>,
    mlp_state: Vec<DevBuf>,
    attn_rec: Vec<DevBuf>,
    mlp_rec: Vec<DevBuf>,
    kv_rec: Vec<DevBuf>,
    /// `None`: commits go layer by layer.
    commit_tabs: Option<CommitTabs>,
    keep: DevBuf,
    tables: KvTables,
    table: BlockTable,
    table_dirty: bool,
    b: Bufs,
    rows: Rows,
    /// The row plan of a two-lane prefill chunk's second lane (`rows` is the first's).
    rows_b: Rows,
    /// The comm stream of a two-lane prefill chunk, and the events between it and `st`: `ev_c` hands a lane's partial to it, `ev_m[lane]`
    /// hands the sum back.
    cs: Stream,
    ev_c: Event,
    ev_m: [Event; 2],
    /// A decode window's second stream: it loads the next layer's attention weights through L2 while the layer's MoE all-reduce runs (`warm_next_q`).
    pf: Stream,
    ev_pf: Event,
    ascr: attn::Scratch,
    moe_dec: MoeScratch,
    moe_pf: PrefillScratch,
    own: OwnScratch,
    live: Vec<bool>,
    len: Vec<usize>,
    pending: Option<Pending>,
    /// The first error a call that cannot return one hit (`commit`, `end_slot`): reported by the next `flush`.
    error: Option<ModelError>,
    dump: Option<Dump>,
    /// The DSpark drafter (`ModelOptions::drafter`).
    draft: Option<RankDraft>,
    /// The prefix cache's snapshot slots (`enable_snapshots`).
    snaps: Option<SnapPool>,
    /// Device bytes of the slots' state, the window records, the step buffers and the drafter less its layer-2 plane (the plan's
    /// figure, checked at boot).
    pub buffer_bytes: u64,
}

/// A zeroed buffer, as a view of a block of its own so that a lane's rows can be carved out of it (`DevBuf::subview`).
fn alloc(bytes: u64, total: &mut u64) -> Result<DevBuf, CudaError> {
    *total += bytes;
    DevBuf::zeroed_view(bytes as usize)
}

/// `(&v[i], &mut v[j])` for `i != j`.
fn pair(v: &mut [DevBuf], i: usize, j: usize) -> (&DevBuf, &mut DevBuf) {
    assert_ne!(i, j);
    if i < j {
        let (a, b) = v.split_at_mut(j);
        (&a[i], &mut b[0])
    } else {
        let (a, b) = v.split_at_mut(i);
        (&b[0], &mut a[j])
    }
}

/// Rows from which a prefill chunk runs as two lanes (below it the chunk is one lane, as a window is).
const LANE_MIN_ROWS: usize = 1024;

/// Bytes of the next layer's `w_q` that a decode window loads through L2 during a layer's MoE all-reduce (a multiple of 16; 0: none). The L2 is 24
/// MiB and a linear's weights come from DRAM at about 0.25 TB/s; measured in isolation (`bench_l2_prefetch_before_a_wait`): 8 / 16 / 24 MB of a 29 MB
/// matrix take the sequence all-reduce + linear from 289 to 254 / 221 / 215 us. `REXL3_INKLING2_WARM_MB` overrides it (0 turns it off).
fn warm_bytes() -> usize {
    static MB: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    (*MB.get_or_init(|| std::env::var("REXL3_INKLING2_WARM_MB").ok().and_then(|v| v.parse().ok()).unwrap_or(16))) << 20
}

/// One layer's q-side, K and V projections of `n` rows and the views the attention prologue takes. A local layer whose K and V ride in `w_q`
/// (`REXL3_INKLING2_FUSE_KV`, the default) makes all of them in one launch: K and V are columns `QB_LD` and `QB_LD + 256` of the same output.
/// Every output column is the same dot product, in the same order, in either layout (the linear kernels' per-column order does not depend on the
/// other columns or on the column count: `linear_columns_are_invariant_under_stacking`), so the bits do not change.
#[allow(clippy::too_many_arguments)]
fn project_qkv<'a>(
    lw: &DevLayer,
    dq: &mut DequantCache,
    xq: &DevBuf,
    xk: &DevBuf,
    xv: &DevBuf,
    qb: &'a mut DevBuf,
    kb: &'a mut DevBuf,
    vb: &'a mut DevBuf,
    n: usize,
    h: usize,
    st: &Stream,
) -> Result<Proj<'a>, CudaError> {
    let qc = attn::Q_ROW;
    let fused = lw.w_k.is_none();
    match (lw.w_k.as_ref(), lw.w_v.as_ref()) {
        (Some(wk), Some(wv)) => {
            dq.linear(0, xq, h, &lw.w_q, qb, QKV_LD, n, h, QB_COLS, LinOut::Bf16, st)?;
            linear(xk, h, wk, kb, KB_LD, n, h, lw.kv_cols, LinOut::Bf16, st)?;
            linear(xv, h, wv, vb, KB_LD, n, h, lw.kv_cols, LinOut::Bf16, st)?;
        }
        _ => dq.linear(0, xq, h, &lw.w_q, qb, QKV_LD, n, h, QKV_COLS, LinOut::Bf16, st)?,
    }
    let (qb, kb, vb): (&'a DevBuf, &'a DevBuf, &'a DevBuf) = (qb, kb, vb);
    Ok(Proj {
        q: Mat::new(qb, 0, QKV_LD),
        gate: Mat::new(qb, qc, QKV_LD),
        r: Mat::new(qb, 2 * qc, QKV_LD),
        sink: Mat::new(qb, 2 * qc + attn::N_Q_HEADS * attn::D_REL, QKV_LD),
        k: if fused { Mat::new(qb, QB_LD, QKV_LD) } else { Mat::new(kb, 0, KB_LD) },
        v: if fused { Mat::new(qb, QB_LD + 256, QKV_LD) } else { Mat::new(vb, 0, KB_LD) },
        dyn_k: lw.global.then(|| Mat::new(kb, attn::KV_ROW / 2, KB_LD)),
        dyn_v: lw.global.then(|| Mat::new(vb, attn::KV_ROW / 2, KB_LD)),
    })
}

/// Whether a decode window also loads the layer's router gate through L2 during the attention all-reduce (`REXL3_INKLING2_WARM_ROUTER=0` turns it off).
fn warm_router() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("REXL3_INKLING2_WARM_ROUTER").map(|v| v != "0").unwrap_or(true))
}

/// Rows of the first of a chunk's two lanes: half of them, up to the 16-row tile.
fn lane_split(rows: usize) -> usize {
    rows.div_ceil(2).div_ceil(16) * 16
}

/// One lane of a prefill chunk run in two (`forward_lanes`): a contiguous run of the chunk's rows as views of the step buffers
/// (`row0` the first row of the chunk it holds), and the residual bookkeeping of its own walk through the layers.
struct Lane {
    row0: usize,
    n: usize,
    /// 0: the rows plan `rows`, 1: `rows_b`; also the lane's `ev_m` event and its commit descriptor.
    which: usize,
    ids: DevBuf,
    res: Vec<DevBuf>,
    xq: DevBuf,
    xk: DevBuf,
    xv: DevBuf,
    xm: DevBuf,
    qb: DevBuf,
    kb: DevBuf,
    vb: DevBuf,
    ao: DevBuf,
    part: DevBuf,
    aconv: DevBuf,
    desc: DevBuf,
    cdesc: DevBuf,
    rlogits: DevBuf,
    pick: DevBuf,
    wts: DevBuf,
    /// The completed blocks and the running partial block, as in `forward`.
    blk: Vec<usize>,
    p: usize,
}

impl Inkling2Rank {
    /// Allocates the rank's state and step buffers around loaded weights. `comm` must have its one-shot staging reserved for
    /// `max(prefill_rows, window_rows) x hidden` f32.
    pub fn new(
        cfg: Inkling2Config,
        tp: Tp,
        mut w: DevWeights,
        comm: Arc<GroupComm>,
        opts: ModelOptions,
    ) -> Result<Self, ModelError> {
        if tp.ranks != 4 {
            return Err(ModelError::Config(format!(
                "inkling2: the kernels are built for 12 query and 2 KV heads a rank, i.e. a group of 4 ranks, not {}",
                tp.ranks
            )));
        }
        if opts.slots == 0 || opts.prefill_rows == 0 || opts.window_rows == 0 || opts.kv_pages == 0 {
            return Err(ModelError::Config(format!("inkling2: model options with a zero: {opts:?}")));
        }
        // the decode chain's launches overlap their predecessors' tails (timing only); `REXL3_GLM_PDL=0` turns it off
        gb_cuda::inkling2::linear::use_pdl_unless_env_says_otherwise(gb_cuda::inkling2::linear::PDL_DECODE_CHAIN);
        if opts.prefill_rows > attn::MAX_ROWS.min(4096) || opts.window_rows > 128 {
            return Err(ModelError::Config(format!(
                "inkling2: a prefill chunk is at most 4,096 rows and a window at most 128 (asked {} and {})",
                opts.prefill_rows, opts.window_rows
            )));
        }
        let mo = opts.memory_options();
        let (h, slots) = (cfg.hidden, opts.slots);
        let rows = opts.prefill_rows.max(opts.window_rows);
        let (p, wr) = (opts.prefill_rows as u64, opts.window_rows as u64);
        let mut total = 0u64;
        let r = rows as u64;
        let hb = h as u64;
        // per-slot state
        let mut kv_conv = Vec::with_capacity(cfg.layers);
        let mut attn_state = Vec::with_capacity(cfg.layers);
        let mut mlp_state = Vec::with_capacity(cfg.layers);
        let mut attn_rec = Vec::with_capacity(cfg.layers);
        let mut mlp_rec = Vec::with_capacity(cfg.layers);
        let mut kv_rec = Vec::with_capacity(cfg.layers);
        let (mut rings, mut local_of, mut kv, mut global_of) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for l in 0..cfg.layers {
            kv_conv.push(ConvState::new(slots)?);
            total += (slots * ConvState::SLOT_BYTES) as u64;
            let taps = conv::STATE_ROWS as u64;
            attn_state.push(alloc(slots as u64 * taps * hb * 2, &mut total)?);
            mlp_state.push(alloc(slots as u64 * taps * hb * 2, &mut total)?);
            attn_rec.push(alloc((slots * SLOT_WINDOW_ROWS) as u64 * hb * 2, &mut total)?);
            mlp_rec.push(alloc((slots * SLOT_WINDOW_ROWS) as u64 * hb * 2, &mut total)?);
            kv_rec.push(alloc(wr * attn::KV_ROW as u64 * 2, &mut total)?);
            if cfg.is_global(l) {
                global_of.push(Some(kv.len()));
                local_of.push(None);
                kv.push(attn::new_global_kv(opts.kv_pages)?);
            } else {
                local_of.push(Some(rings.len()));
                global_of.push(None);
                rings.push(Ring::new(slots)?);
                total += Ring::bytes_for(slots, attn::RING_ROWS) as u64;
            }
        }
        let commit_tabs = if std::env::var("REXL3_INKLING2_COMMIT_LAYERS").map_or(true, |v| v != "0") {
            let pairs: Vec<(&DevBuf, &DevBuf)> = (0..cfg.layers)
                .map(|l| (&attn_rec[l], &attn_state[l]))
                .chain((0..cfg.layers).map(|l| (&mlp_rec[l], &mlp_state[l])))
                .collect();
            let kv_pairs: Vec<(&DevBuf, &ConvState)> = (0..cfg.layers).map(|l| (&kv_rec[l], &kv_conv[l])).collect();
            Some(CommitTabs { conv: conv::layer_table(&pairs)?, kv: attn::KvCommitTable::new(&kv_pairs)? })
        } else {
            None
        };
        let keep = alloc(wr * 4, &mut total)?;
        let max_blocks = memory::max_blocks(opts.max_context);
        let tables = KvTables::new(opts.kv_pages, slots, max_blocks);
        let table = BlockTable::from_host(&vec![Vec::new(); slots], max_blocks)?;
        total += (slots * max_blocks * 4) as u64;
        // the step
        let blocks = cfg.layers / cfg.attn_res.block;
        let res = (0..blocks + 2).map(|_| alloc(r * hb * 2, &mut total)).collect::<Result<Vec<_>, _>>()?;
        let shard = vocab::Shard::of(tp.rank, tp.ranks);
        let q_cols = (cfg.heads / tp.ranks * cfg.head_dim) as u64;
        let b = Bufs {
            ids: alloc(r * 4, &mut total)?,
            res,
            xq: alloc(r * hb * 2, &mut total)?,
            xk: alloc(r * hb * 2, &mut total)?,
            xv: alloc(r * hb * 2, &mut total)?,
            xm: alloc(r * hb * 2, &mut total)?,
            qb: alloc(r * QKV_LD as u64 * 2, &mut total)?,
            kb: alloc(r * KB_LD as u64 * 2, &mut total)?,
            vb: alloc(r * KB_LD as u64 * 2, &mut total)?,
            ao: alloc(r * q_cols * 2, &mut total)?,
            rec_pf: alloc(p * attn::KV_ROW as u64 * 2, &mut total)?,
            dq: {
                let slots = memory::dequant_slot_bytes(&cfg, tp);
                let dq = DequantCache::new(&slots)?;
                if slots.iter().sum::<usize>() > 0 {
                    total += dq.bytes() as u64;
                }
                dq
            },
            part: alloc(r * hb * 4, &mut total)?,
            aconv: alloc(r * hb * 2, &mut total)?,
            desc: alloc(r * 8, &mut total)?,
            cdesc: alloc(r * 16, &mut total)?,
            rlogits: alloc(r * cfg.experts as u64 * 4, &mut total)?,
            pick: alloc(r * cfg.experts_per_tok as u64 * 4, &mut total)?,
            wts: alloc(r * cfg.experts_per_tok as u64 * 4, &mut total)?,
            h_rows: alloc(wr * hb * 2, &mut total)?,
            logits: alloc(wr * shard.n as u64 * 4, &mut total)?,
            exch: alloc(vocab::exch_bytes(tp.ranks, opts.window_rows, MAX_CANDIDATES) as u64, &mut total)?,
            tvals: alloc(wr * MAX_CANDIDATES as u64 * 4, &mut total)?,
            tids: alloc(wr * MAX_CANDIDATES as u64 * 4, &mut total)?,
        };
        let rows_plan = Rows::with_capacity(rows)?;
        total += (rows * 8 + Rows::plan_bytes(rows)) as u64;
        let rows_plan_b = Rows::with_capacity(rows)?;
        total += (rows * 8 + Rows::plan_bytes(rows)) as u64;
        let cap = memory::partial_cap(&mo);
        let ascr = attn::Scratch::new(rows, cap)?;
        total += attn::Scratch::bytes_for(rows, cap) as u64;
        let d = moe_dims();
        let moe_dec = MoeScratch::new(&d, opts.window_rows.min(128))?;
        total += moe_dec.bytes() as u64;
        let mut moe_pf = PrefillScratch::new(&d, opts.prefill_rows)?;
        // the multi-block plan builder (`csrc/moe_prefill.cu`): the same spair / items / nitems as the single-block `plan_kernel`
        // (2.2 ms a layer at 4,096 rows), built by many blocks; its workspaces are already part of `moe_pf.bytes()`
        moe_pf.use_parallel_plan(true);
        // every group of an expert in one list: its weights are read from DRAM once (the remainder launches that read them again have nothing to do)
        moe_pf.use_fused_groups(true);
        total += moe_pf.bytes() as u64;
        let own = OwnScratch::new(&d, rows)?;
        total += OwnScratch::bytes_for(&d, rows) as u64;
        total += NcclComm::oneshot_staging_bytes(tp.ranks, comm.max_bytes) as u64;
        let draft = match (opts.drafter, w.drafter.take()) {
            (false, None) => None,
            (true, Some((dw, embed_norm))) => {
                let geo = dw.geo;
                let o = DrafterOptions {
                    slots,
                    pages: opts.kv_pages,
                    max_reqs: slots,
                    max_context: opts.max_context,
                    plane: DRAFT_PLANE,
                };
                let d = Drafter::new(dw, o).map_err(|e| ModelError::Config(format!("inkling2 drafter: {e}")))?;
                // the layer-2 plane is the pool's (priced per page); the rest is the drafter's slot state and scratch
                total += d.bytes() - opts.kv_pages as u64 * dspark::DraftKv::page_bytes(geo, DRAFT_PLANE);
                let taps = alloc(r * TAP_ROW as u64 * 2, &mut total)?;
                let (last, layers) = cfg
                    .mtp
                    .target_layer_ids
                    .split_last()
                    .ok_or_else(|| ModelError::Config("inkling2: the drafter taps no target layer".into()))?;
                if *last != cfg.layers || layers.len() + 1 != dspark::TAPS {
                    return Err(ModelError::Config(format!(
                        "inkling2: the drafter is built for {} taps ending at the final norm, the config names {:?}",
                        dspark::TAPS,
                        cfg.mtp.target_layer_ids
                    )));
                }
                let mut tap_of = vec![None; cfg.layers];
                for (k, &l) in layers.iter().enumerate() {
                    tap_of[l] = Some(k);
                }
                Some(RankDraft { d, embed_norm, taps, tap_of })
            }
            (want, _) => {
                return Err(ModelError::Config(format!(
                    "inkling2: the model options {} the drafter and the weights {}",
                    if want { "ask for" } else { "leave out" },
                    if want { "do not hold it" } else { "hold it" }
                )))
            }
        };
        let planned = memory::planned_buffer_bytes(&cfg, tp, &mo, slots).map_err(|e| ModelError::Config(e.to_string()))?;
        if planned != total {
            return Err(ModelError::Config(format!(
                "inkling2: the memory model and the allocation disagree: the plan priced {planned} bytes of slot state, window records \
                 and step buffers, the rank holds {total}"
            )));
        }
        if comm.max_bytes != rows * h * 4 {
            return Err(ModelError::Config(format!(
                "inkling2: the collective's staging is sized for {} bytes, a step needs {}",
                comm.max_bytes,
                rows * h * 4
            )));
        }
        let ops = std::env::var(DUMP_OPS_ENV).is_ok_and(|v| !v.is_empty() && v != "0");
        let logits_only = std::env::var(DUMP_LOGITS_ONLY_ENV).is_ok_and(|v| !v.is_empty() && v != "0");
        let dump = std::env::var_os(DUMP_ENV).map(|d| Dump {
            dir: PathBuf::from(d).join(format!("rank{}", tp.rank)),
            chunk: 0,
            ops,
            logits_only,
        });
        if let Some(dp) = &dump {
            std::fs::create_dir_all(&dp.dir).map_err(|e| ModelError::Config(format!("{DUMP_ENV}: {}: {e}", dp.dir.display())))?;
            eprintln!(
                "rexl3 level=warn event=inkling2_dump dir={} ops={} (every prefill chunk is written out: oracle runs only)",
                dp.dir.display(),
                dp.ops
            );
        }
        gb_cuda::rt::device_sync()?;
        Ok(Self {
            cfg,
            tp,
            opts,
            w,
            comm,
            st: Stream::new()?,
            stage: HostStage::new(),
            kv,
            global_of,
            rings,
            local_of,
            kv_conv,
            attn_state,
            mlp_state,
            attn_rec,
            mlp_rec,
            kv_rec,
            commit_tabs,
            keep,
            tables,
            table,
            table_dirty: false,
            b,
            rows: rows_plan,
            rows_b: rows_plan_b,
            cs: Stream::new_nonblocking()?,
            ev_c: Event::new()?,
            ev_m: [Event::new()?, Event::new()?],
            pf: Stream::new_nonblocking()?,
            ev_pf: Event::new()?,
            ascr,
            moe_dec,
            moe_pf,
            own,
            live: vec![false; slots],
            len: vec![0; slots],
            pending: None,
            error: None,
            dump,
            buffer_bytes: total,
            draft,
            snaps: None,
        })
    }

    /// Rows of the vocabulary (padded: every embedding row is a valid prompt token; candidates are only ever the 200,058 real ones).
    pub fn vocab_size(&self) -> usize {
        self.cfg.vocab
    }

    pub fn weight_bytes(&self) -> u64 {
        self.w.bytes
    }

    fn check_slot(&self, slot: usize) -> Result<(), ModelError> {
        if slot >= self.opts.slots {
            return Err(ModelError::Request(format!("slot {slot} is out of range: the model has {} slots", self.opts.slots)));
        }
        Ok(())
    }

    /// Zeroes the slot's conv history and length (its rings and pages need nothing: every key a later row reads is written first).
    pub fn begin_slot(&mut self, slot: usize) -> Result<(), ModelError> {
        self.check_slot(slot)?;
        self.apply_pending()?;
        if self.live[slot] {
            return Err(ModelError::Request(format!("slot {slot} is already begun")));
        }
        let h = self.cfg.hidden;
        let per = conv::STATE_ROWS * h * 2;
        for l in 0..self.cfg.layers {
            self.kv_conv[l].reset_slot(slot, &self.st)?;
            self.attn_state[l].memset_range_async(slot * per, per, 0, &self.st)?;
            self.mlp_state[l].memset_range_async(slot * per, per, 0, &self.st)?;
        }
        if !self.tables.blocks_of(slot).is_empty() {
            self.tables.release(slot);
            self.table_dirty = true;
        }
        if let Some(dr) = self.draft.as_mut() {
            dr.d.reset_slot(slot);
        }
        self.len[slot] = 0;
        self.live[slot] = true;
        Ok(())
    }

    /// Releases the slot's pages. Idempotent.
    pub fn end_slot(&mut self, slot: usize) {
        if slot >= self.opts.slots {
            return;
        }
        if let Some(p) = &mut self.pending {
            for (i, s) in p.segs.iter().enumerate() {
                if s.0 == slot {
                    p.keep[i] = None;
                }
            }
        }
        if !self.tables.blocks_of(slot).is_empty() {
            self.tables.release(slot);
            self.table_dirty = true;
        }
        if let Some(dr) = self.draft.as_mut() {
            dr.d.reset_slot(slot);
        }
        self.live[slot] = false;
        self.len[slot] = 0;
    }

    /// The segments of a batch, checked: live distinct slots, each starting at its slot's length, consecutive positions.
    fn segments(&self, b: &RowBatch, window: bool) -> Result<Vec<(usize, usize, usize, usize)>, ModelError> {
        if b.rows == 0 || b.ids.len() != b.rows || b.positions.len() != b.rows || b.seq_start.len() != b.seq_slot.len() + 1 {
            return Err(ModelError::Request("a malformed row batch".into()));
        }
        if b.parents.is_some() || b.rope3.is_some() {
            return Err(ModelError::Request("inkling2 runs chains of text rows (no trees, no M-RoPE rows)".into()));
        }
        let cap = if window { self.opts.window_rows } else { self.opts.prefill_rows };
        if b.rows > cap {
            return Err(ModelError::Request(format!(
                "a {} of {} rows (at most {cap})",
                if window { "window" } else { "prefill chunk" },
                b.rows
            )));
        }
        let mut seen = vec![false; self.opts.slots];
        let mut segs = Vec::with_capacity(b.n_seq());
        for i in 0..b.n_seq() {
            let slot = b.seq_slot[i] as usize;
            self.check_slot(slot)?;
            if !self.live[slot] {
                return Err(ModelError::Request(format!("slot {slot} was not begun")));
            }
            if std::mem::replace(&mut seen[slot], true) {
                return Err(ModelError::Request(format!("slot {slot} appears twice in one step")));
            }
            let r = b.seq_rows(i);
            if r.is_empty() {
                return Err(ModelError::Request(format!("slot {slot} has no rows in the step")));
            }
            if window && r.len() > SLOT_WINDOW_ROWS {
                return Err(ModelError::Request(format!(
                    "slot {slot}: a window of {} rows (at most {SLOT_WINDOW_ROWS} a slot)",
                    r.len()
                )));
            }
            let first = b.positions[r.start];
            if first < 0 || first as usize != self.len[slot] {
                return Err(ModelError::Request(format!(
                    "slot {slot}: rows start at position {first}, the slot holds {}",
                    self.len[slot]
                )));
            }
            for (j, row) in r.clone().enumerate() {
                if b.row_slot[row] as usize != slot || b.positions[row] != first + j as i32 {
                    return Err(ModelError::Request(format!("slot {slot}: rows are not one run of consecutive positions")));
                }
                if b.ids[row] < 0 || b.ids[row] as usize >= self.cfg.vocab {
                    return Err(ModelError::Request(format!("token {} is outside the vocabulary", b.ids[row])));
                }
            }
            let end = first as usize + r.len();
            if end > self.opts.max_context {
                return Err(ModelError::Request(format!(
                    "slot {slot}: position {end} is past the context of {}",
                    self.opts.max_context
                )));
            }
            segs.push((slot, r.start, r.len(), first as usize));
        }
        Ok(segs)
    }

    /// Applies the commits of the last window (see the module doc). Must run before anything uploads a new row plan.
    fn apply_pending(&mut self) -> Result<(), ModelError> {
        let Some(p) = self.pending.take() else { return Ok(()) };
        let mut keep = vec![0i32; self.rows.rows()];
        let mut cds = Vec::new();
        for (i, &(slot, row0, _, _)) in p.segs.iter().enumerate() {
            let k = p.keep[i].unwrap_or(0);
            keep[row0] = k as i32;
            if k > 0 {
                cds.push(CommitDesc { slot: slot as i32, row0: (slot * SLOT_WINDOW_ROWS) as i32, accepted: k as i32, _pad: 0 });
            }
        }
        if cds.is_empty() {
            return Ok(());
        }
        let h = self.cfg.hidden;
        self.stage.upload(&mut self.keep, &keep, &self.st)?;
        self.stage.upload(&mut self.b.cdesc, &cds, &self.st)?;
        if let Some(t) = &self.commit_tabs {
            attn::conv_commit_layers(&self.rows, &t.kv, Some(&self.keep), &self.st)?;
            conv::commit_layers(&t.conv, 2 * self.cfg.layers, ConvIn::Bf16, h, &self.b.cdesc, cds.len(), h, &self.st)?;
        } else {
            for l in 0..self.cfg.layers {
                attn::conv_commit(&self.rows, &self.kv_rec[l], Some(&self.keep), &mut self.kv_conv[l], &self.st)?;
                conv::commit(&self.attn_rec[l], ConvIn::Bf16, h, &self.b.cdesc, &mut self.attn_state[l], cds.len(), h, &self.st)?;
                conv::commit(&self.mlp_rec[l], ConvIn::Bf16, h, &self.b.cdesc, &mut self.mlp_state[l], cds.len(), h, &self.st)?;
            }
        }
        Ok(())
    }

    /// Keeps `keep` rows of the slot's segment of the last window (applied before the next step). The drafter takes the kept rows'
    /// taps now (the window's taps are still in the buffer; a commit at the window's first position rewrites what a longer one left).
    pub fn commit(&mut self, slot: usize, keep: usize) {
        let r = (|| -> Result<(), ModelError> {
            let p = self.pending.as_mut().ok_or_else(|| ModelError::Request(format!("slot {slot} has no window to commit")))?;
            let i = p
                .segs
                .iter()
                .position(|s| s.0 == slot)
                .ok_or_else(|| ModelError::Request(format!("slot {slot} was not in the last window")))?;
            let (_, row0, rows, first) = p.segs[i];
            if keep == 0 || keep > rows || p.keep[i].is_some() {
                return Err(ModelError::Request(format!(
                    "slot {slot}: a commit of {keep} rows of a window of {rows} (or a second commit)"
                )));
            }
            p.keep[i] = Some(keep);
            self.len[slot] = first + keep;
            self.feed_drafter(&[CommitSeg { slot, pos0: first, rows: keep, tap_row0: row0 }])
        })();
        if let Err(e) = r {
            self.error.get_or_insert(e);
        }
    }

    /// Commits rows of the last step to the drafter (their taps are in the taps buffer). A slot whose drafter context does not reach
    /// the rows (it was reset after a refusal) is skipped: it drafts again at its next sequence. A commit the drafter refuses costs
    /// that slot its drafts the same way, never a reply (said once, here). A device error is the rank's.
    fn feed_drafter(&mut self, segs: &[CommitSeg]) -> Result<(), ModelError> {
        let Some(dr) = self.draft.as_mut() else { return Ok(()) };
        let segs: Vec<CommitSeg> = segs.iter().filter(|g| dr.d.kv.book(g.slot).len >= g.pos0).copied().collect();
        if segs.is_empty() {
            return Ok(());
        }
        match dr.d.commit(&segs, &dr.taps, TAP_ROW, &self.table, &self.st) {
            Ok(()) => Ok(()),
            Err(dspark::DraftError::Cuda(e)) => Err(ModelError::Cuda(e)),
            Err(dspark::DraftError::Refused(why)) => {
                for g in &segs {
                    dr.d.reset_slot(g.slot);
                }
                eprintln!(
                    "rexl3 level=warn event=inkling2_drafter_commit_refused segs={segs:?} reason=\"{why}\" (these slots draft again at \
                     their next sequence)"
                );
                Ok(())
            }
        }
    }

    /// Waits for the device; returns the first error a call that could not return one recorded.
    pub fn flush(&mut self) -> Result<(), ModelError> {
        self.stage.sync(&self.st)?;
        if let Some(dr) = self.draft.as_mut() {
            dr.d.sync(&self.st)?;
        }
        match self.error.take() {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    /// Gives every segment's slot the pages its rows reach, and uploads the block table when a page was added.
    fn ensure_pages(&mut self, segs: &[(usize, usize, usize, usize)]) -> Result<(), ModelError> {
        for &(slot, _, n, first) in segs {
            let before = self.tables.blocks_of(slot).len();
            self.tables.ensure(slot, first + n).map_err(|e| match e {
                KvError::OutOfPages { slot, needed, free } => {
                    ModelError::Request(format!("slot {slot}: the KV pool is out of pages ({needed} needed, {free} free)"))
                }
                KvError::ContextTooLong { slot, tokens, max } => {
                    ModelError::Request(format!("slot {slot}: {tokens} tokens are past the context of {max}"))
                }
            })?;
            self.table_dirty |= self.tables.blocks_of(slot).len() != before;
        }
        self.upload_table()
    }

    /// Prepares a step: pages, the row plan, the token ids and the conv descriptors.
    fn prepare(&mut self, b: &RowBatch, segs: &[(usize, usize, usize, usize)], window: bool) -> Result<(), ModelError> {
        self.ensure_pages(segs)?;
        self.stage.upload(&mut self.b.ids, &b.ids, &self.st)?;
        self.rows.upload_on(&b.row_slot, &b.positions, &self.st)?;
        let mut desc = Vec::with_capacity(b.rows);
        let mut cds = Vec::with_capacity(segs.len());
        for &(slot, row0, n, _) in segs {
            desc.extend((0..n).map(|j| RowDesc { slot: slot as i32, j: j as i32 }));
            cds.push(CommitDesc { slot: slot as i32, row0: row0 as i32, accepted: n as i32, _pad: 0 });
        }
        self.stage.upload(&mut self.b.desc, &desc, &self.st)?;
        if !window {
            self.stage.upload(&mut self.b.cdesc, &cds, &self.st)?;
        }
        Ok(())
    }

    /// Uploads the block table when a slot's pages changed since the last upload.
    fn upload_table(&mut self) -> Result<(), ModelError> {
        if self.table_dirty {
            let lists: Vec<Vec<u32>> = (0..self.opts.slots).map(|s| self.tables.blocks_of(s).to_vec()).collect();
            self.table.upload_on(&lists, &mut self.stage, &self.st)?;
            self.table_dirty = false;
        }
        Ok(())
    }

    /// The forward of a step over every layer: the final norm output lands in `b.xq` `[rows, hidden]`. `splices` (a prefill chunk of
    /// one prompt with images) replace their rows of the normed embeddings. With a drafter, every row's 8 features land in its taps.
    fn forward(&mut self, n: usize, nseg: usize, window: bool, splices: &[Inkling2Splice]) -> Result<(), ModelError> {
        let c = &self.cfg;
        let h = c.hidden;
        let st = &self.st;
        let b = &mut self.b;
        let w = &self.w;
        let mut taps = self.draft.as_mut().map(|d| (&mut d.taps, &d.tap_of));
        let tap_ld = TAP_ROW * 2;
        let warm_bytes = warm_bytes();
        let mut dump_hidden: Option<Vec<u16>> =
            self.dump.as_ref().filter(|d| !window && self.tp.rank == 0 && !d.logits_only).map(|_| Vec::new());
        let mut dump_router: Option<(Vec<i32>, Vec<f32>)> = dump_hidden.as_ref().map(|_| (Vec::new(), Vec::new()));
        let mut dump_ops: Option<OpsDump> =
            dump_hidden.as_ref().filter(|_| self.dump.as_ref().is_some_and(|d| d.ops)).map(|_| OpsDump::default());
        // Rank 0 alone captures the f32 sums (`dump_ops`), but the choice of collective must be the same on every rank (a gather of f32 on one rank
        // against bf16 on another is a size mismatch): the predicate comes from the dump flags every rank has, the environment being alike.
        let exact_f32 = self.dump.as_ref().is_some_and(|d| d.ops && !d.logits_only);
        let grab = |buf: &DevBuf, into: &mut Vec<u16>| -> Result<(), ModelError> {
            st.sync()?;
            let mut v = vec![0u16; n * h];
            buf.download_range(0, &mut v)?;
            into.extend(v);
            Ok(())
        };
        let mut blk: Vec<usize> = Vec::with_capacity(c.layers / c.attn_res.block);
        let mut p = 0usize;
        // SAFETY: every pointer is a live device buffer of at least `n` rows of the sizes given
        unsafe {
            glue::embed(w.embed.ptr(), b.ids.ptr(), b.res[p].ptr(), n, h, c.vocab, st)?;
            glue::rmsnorm(b.res[p].ptr(), w.embed_norm_f32.ptr(), b.res[p].ptr(), n, h, c.rms_norm_eps, st)?;
        }
        // an image's rows are its projector's output in place of their normed text embeddings (`vision.rs`, the splice contract)
        for s in splices {
            s.write(&mut b.res[p], st)?;
        }
        for l in 0..c.layers {
            let lw = &w.layers[l];
            let first = l % c.attn_res.block == 0;
            if let Some(v) = dump_hidden.as_mut() {
                grab(&b.res[p], v)?;
            }
            // the drafter's feature: the partial block entering this layer, as stored
            if let Some((t, Some(k))) = taps.as_mut().map(|(t, of)| (&mut **t, of[l])) {
                t.copy_2d_from(k * h * 2, tap_ld, &b.res[p], 0, h * 2, h * 2, n, st)?;
            }
            // the attention input(s)
            if l == 0 {
                let g = lw.attn_norm_f32.as_ref().expect("layer 0 keeps its attn_norm as f32");
                // SAFETY: as above
                unsafe { glue::rmsnorm(b.res[p].ptr(), g.ptr(), b.xq.ptr(), n, h, c.rms_norm_eps, st)? };
            } else {
                let srcs: Vec<&DevBuf> = blk.iter().map(|&i| &b.res[i]).chain([&b.res[p]]).collect();
                let gam: Vec<&DevBuf> = lw.attn_gammas.iter().collect();
                let q = lw.attn_query.as_ref().expect("a query in front of every layer but the first");
                if lw.global {
                    mix(&srcs, None, q, &gam, &mut [&mut b.xq, &mut b.xk, &mut b.xv], n, h, h, h, st)?;
                } else {
                    mix(&srcs, None, q, &gam, &mut [&mut b.xq], n, h, h, h, st)?;
                }
            }
            let (xk, xv) = if lw.global { (&b.xk, &b.xv) } else { (&b.xq, &b.xq) };
            let qc = attn::Q_ROW;
            let proj = project_qkv(lw, &mut b.dq, &b.xq, xk, xv, &mut b.qb, &mut b.kb, &mut b.vb, n, h, st)?;
            let kind = if lw.global { LayerKind::Global } else { LayerKind::Local };
            let aw = LayerWeights {
                kind,
                q_scale: &lw.q_scale,
                r_scale: &lw.r_scale,
                rel_proj: &lw.rel_proj,
                k_conv: &lw.k_conv,
                v_conv: &lw.v_conv,
            };
            {
                let kv = match (self.global_of[l], self.local_of[l]) {
                    (Some(g), _) => Kv::Global(&self.kv[g], &self.table),
                    (_, Some(r)) => Kv::Local(&self.rings[r]),
                    _ => unreachable!("every layer is local or global"),
                };
                let rec = if window { &mut self.kv_rec[l] } else { &mut b.rec_pf };
                attn::prologue(&aw, &proj, &self.rows, &self.kv_conv[l], &kv, &mut self.ascr, rec, st)?;
                if !window {
                    attn::conv_commit(&self.rows, &b.rec_pf, None, &mut self.kv_conv[l], st)?;
                }
                attn::attention(&proj, &self.rows, &kv, &mut self.ascr, None, &mut b.ao, qc, st)?;
            }
            if let Some(o) = dump_ops.as_mut() {
                grab_raw(st, &b.ao, n * qc * 2, &mut o.core)?;
            }
            if let Some(r) = self.local_of[l] {
                attn::ring_write(&self.rows, &self.ascr, &mut self.rings[r], st)?;
            }
            // the output projection's rank partial, the all-reduce, the attention output conv
            b.dq.linear(1, &b.ao, qc, &lw.w_o, &mut b.part, h, n, qc, h, LinOut::F32OfBf16, st)?;
            // a decode window: the router's gate weights, which the layer reads right after this all-reduce, are loaded through L2 during it
            if window && warm_bytes > 0 && warm_router() {
                self.ev_pf.record(st)?;
                graph::wait(&self.pf, &self.ev_pf)?;
                l2_warm(&lw.router.gate, lw.router.gate.bytes() / 16 * 16, &self.pf)?;
            }
            self.comm.sum_part_rounded(&mut b.part, n * h, exact_f32, st)?;
            let rec = window.then(|| (&mut self.attn_rec[l], SLOT_WINDOW_ROWS));
            lw.attn_sconv.forward(
                &b.part,
                ConvIn::F32,
                h,
                &b.desc,
                &self.attn_state[l],
                Some((&mut b.aconv, h)),
                None,
                rec,
                n,
                st,
            )?;
            if !window {
                conv::commit(&b.part, ConvIn::F32, h, &b.cdesc, &mut self.attn_state[l], nseg, h, st)?;
            }
            if let Some(o) = dump_ops.as_mut() {
                grab_raw(st, &b.aconv, n * h * 2, &mut o.attn)?;
            }
            if first {
                blk.push(p);
            }
            // the MoE input
            {
                let last = if first { &b.aconv } else { &b.res[p] };
                let srcs: Vec<&DevBuf> = blk.iter().map(|&i| &b.res[i]).chain([last]).collect();
                let addend = (!first).then_some(&b.aconv);
                mix(&srcs, addend, &lw.mlp_query, &[&lw.mlp_norm], &mut [&mut b.xm], n, h, h, h, st)?;
            }
            lw.router.route(&b.xm, n, &mut b.rlogits, &mut b.pick, &mut b.wts, None, st)?;
            if let Some(o) = dump_ops.as_mut() {
                grab_raw(st, &b.xm, n * h * 2, &mut o.mlp_in)?;
                grab_raw(st, &b.rlogits, n * c.experts * 4, &mut o.router_logits)?;
            }
            if let Some((idx, wt)) = dump_router.as_mut() {
                st.sync()?;
                let k = c.experts_per_tok;
                let mut a = vec![0i32; n * k];
                let mut bw = vec![0f32; n * k];
                b.pick.download_range(0, &mut a)?;
                b.wts.download_range(0, &mut bw)?;
                idx.extend(a);
                wt.extend(bw);
            }
            if window {
                lw.experts.run_softcap_partial(
                    &b.xm,
                    n,
                    &b.pick,
                    &b.wts,
                    SoftcapAct::INKLING2,
                    &mut self.moe_dec,
                    &mut self.own,
                    &mut b.part,
                    st,
                )?;
            } else {
                lw.experts.run_prefill_softcap_partial(
                    &b.xm,
                    n,
                    &b.pick,
                    &b.wts,
                    SoftcapAct::INKLING2,
                    &mut self.moe_pf,
                    &mut self.own,
                    &mut b.part,
                    st,
                )?;
            }
            // a decode window: during this all-reduce (the DRAM is idle) the next layer's q/gate/r/sink weights are loaded through L2, where its first
            // linear finds them; no value changes
            if window && warm_bytes > 0 && l + 1 < c.layers {
                let wq = w.layers[l + 1].w_q.warm_buf();
                self.ev_pf.record(st)?;
                graph::wait(&self.pf, &self.ev_pf)?;
                l2_warm(wq, warm_bytes.min(wq.bytes()) / 16 * 16, &self.pf)?;
            }
            self.comm.sum_part_rounded(&mut b.part, n * h, exact_f32, st)?;
            if let Some(o) = dump_ops.as_mut() {
                grab_raw(st, &b.part, n * h * 4, &mut o.moe)?;
            }
            let pn = (0..b.res.len()).find(|i| *i != p && !blk.contains(i)).expect("a free residual buffer");
            {
                let (pv, pout) = pair(&mut b.res, p, pn);
                let res = Residual { p: (!first).then_some(pv), a: &b.aconv, p_out: pout, ld: h };
                let rec = window.then(|| (&mut self.mlp_rec[l], SLOT_WINDOW_ROWS));
                lw.mlp_sconv.forward(&b.part, ConvIn::F32, h, &b.desc, &self.mlp_state[l], None, Some(res), rec, n, st)?;
            }
            if !window {
                conv::commit(&b.part, ConvIn::F32, h, &b.cdesc, &mut self.mlp_state[l], nseg, h, st)?;
            }
            p = pn;
        }
        if let Some(v) = dump_hidden.as_mut() {
            grab(&b.res[p], v)?;
        }
        // the final mix and norm
        let srcs: Vec<&DevBuf> = blk.iter().map(|&i| &b.res[i]).chain([&b.res[p]]).collect();
        mix(&srcs, None, &w.output_query, &[&w.norm], &mut [&mut b.xq], n, h, h, h, st)?;
        if let Some((t, _)) = taps.as_mut() {
            t.copy_2d_from((dspark::TAPS - 1) * h * 2, tap_ld, &b.xq, 0, h * 2, h * 2, n, st)?;
        }
        if let (Some(hid), Some((idx, wt))) = (dump_hidden, dump_router) {
            let mut fin = Vec::new();
            grab(&b.xq, &mut fin)?;
            self.write_rank0_dump(n, &hid, &fin, &idx, &wt, dump_ops.as_ref())?;
        }
        Ok(())
    }

    // ---- a prefill chunk in two lanes
    //
    // A wide chunk of one prompt is run as two consecutive row lanes (rows `0..na` and `na..n`: two chunks, which the arithmetic does not
    // tell from one: the rows' bits do not depend on the chunk's width) whose layers are interleaved on the compute stream, so that one
    // lane's all-reduces (on the comm stream, over views of its rows of `b.part`) run while the other lane computes:
    //
    // ```text
    // layer l:  A.pre   -> ar1(A) .. B.pre -> ar1(B) .. A.mid -> ar2(A) .. B.mid -> ar2(B) .. A.post(l) A.pre(l+1) ..
    //           (ar1 = after W_o, ar2 = after the MoE; pre = through W_o, mid = attn_sconv .. MoE, post = mlp_sconv)
    // ```
    //
    // Compute ops of the two lanes never overlap each other (one stream: the MoE and attention scratch is shared), and the lane B
    // op of layer `l` runs after the lane A op of layer `l`, so the K/V, rings and conv states B reads are A's of the same layer. Every
    // rank issues the four collectives of a layer in this order: the comm stream runs them one at a time, on the one staging.

    /// Whether a prefill chunk runs as two lanes: one prompt's rows without images, no oracle dump (a logits-only dump is fine), wide
    /// enough to split.
    fn lanes_apply(&self, b: &RowBatch, segs: &[(usize, usize, usize, usize)], splices: &[Inkling2Splice]) -> bool {
        splices.is_empty() && self.dump.as_ref().map_or(true, |d| d.logits_only) && segs.len() == 1 && b.rows >= LANE_MIN_ROWS
    }

    /// `prepare` of a chunk run as two lanes: pages and ids as a whole, the row plans, descriptors and commit descriptors per lane
    /// (a lane's rows numbered from 0 within it, as its own chunk's are).
    fn prepare_lanes(&mut self, b: &RowBatch, seg: &(usize, usize, usize, usize), na: usize) -> Result<(), ModelError> {
        let &(slot, _, n, first) = seg;
        self.ensure_pages(&[*seg])?;
        self.stage.upload(&mut self.b.ids, &b.ids, &self.st)?;
        self.rows.upload_on(&b.row_slot[..na], &b.positions[..na], &self.st)?;
        self.rows_b.upload_on(&b.row_slot[na..], &b.positions[na..], &self.st)?;
        debug_assert_eq!(b.positions[na] as usize, first + na);
        let nb = n - na;
        let mut desc = Vec::with_capacity(n);
        desc.extend((0..na).map(|j| RowDesc { slot: slot as i32, j: j as i32 }));
        desc.extend((0..nb).map(|j| RowDesc { slot: slot as i32, j: j as i32 }));
        self.stage.upload(&mut self.b.desc, &desc, &self.st)?;
        let cds = [
            CommitDesc { slot: slot as i32, row0: 0, accepted: na as i32, _pad: 0 },
            CommitDesc { slot: slot as i32, row0: 0, accepted: nb as i32, _pad: 0 },
        ];
        self.stage.upload(&mut self.b.cdesc, &cds, &self.st)?;
        Ok(())
    }

    /// Lane `which` (0: rows `0..na`, 1: the rest) of the step buffers: views of its rows.
    fn lane(&self, which: usize, row0: usize, n: usize) -> Lane {
        let c = &self.cfg;
        let (h, b) = (c.hidden, &self.b);
        let q_cols = c.heads / self.tp.ranks * c.head_dim;
        let rows_of = |buf: &DevBuf, per_row: usize| buf.subview(row0 * per_row, n * per_row);
        Lane {
            row0,
            n,
            which,
            ids: rows_of(&b.ids, 4),
            res: b.res.iter().map(|x| rows_of(x, h * 2)).collect(),
            xq: rows_of(&b.xq, h * 2),
            xk: rows_of(&b.xk, h * 2),
            xv: rows_of(&b.xv, h * 2),
            xm: rows_of(&b.xm, h * 2),
            qb: rows_of(&b.qb, QKV_LD * 2),
            kb: rows_of(&b.kb, KB_LD * 2),
            vb: rows_of(&b.vb, KB_LD * 2),
            ao: rows_of(&b.ao, q_cols * 2),
            part: rows_of(&b.part, h * 4),
            aconv: rows_of(&b.aconv, h * 2),
            desc: rows_of(&b.desc, 8),
            cdesc: b.cdesc.subview(which * 16, 16),
            rlogits: rows_of(&b.rlogits, c.experts * 4),
            pick: rows_of(&b.pick, c.experts_per_tok * 4),
            wts: rows_of(&b.wts, c.experts_per_tok * 4),
            blk: Vec::with_capacity(c.layers / c.attn_res.block),
            p: 0,
        }
    }

    /// The forward of a chunk of `n` rows as two lanes of `na` and `n - na` rows (see above): the final norm output lands in `b.xq`
    /// `[n, hidden]` as in [`Inkling2Rank::forward`], every row's 8 drafter features in its taps.
    fn forward_lanes(&mut self, n: usize, na: usize) -> Result<(), ModelError> {
        let (layers, h, vocab_n, eps) = (self.cfg.layers, self.cfg.hidden, self.cfg.vocab, self.cfg.rms_norm_eps);
        let mut lanes = [self.lane(0, 0, na), self.lane(1, na, n - na)];
        // SAFETY: every pointer is a live device buffer (a view of the step buffers) of the lane's rows
        unsafe {
            for ln in &lanes {
                glue::embed(self.w.embed.ptr(), ln.ids.ptr(), ln.res[0].ptr(), ln.n, h, vocab_n, &self.st)?;
                glue::rmsnorm(ln.res[0].ptr(), self.w.embed_norm_f32.ptr(), ln.res[0].ptr(), ln.n, h, eps, &self.st)?;
            }
        }
        for l in 0..layers {
            for k in 0..2 {
                if l > 0 {
                    self.lane_post(&mut lanes[k], l - 1)?;
                }
                self.lane_pre(&mut lanes[k], l)?;
                self.lane_reduce(&mut lanes[k])?;
            }
            for k in 0..2 {
                self.lane_mid(&mut lanes[k], l)?;
                self.lane_reduce(&mut lanes[k])?;
            }
        }
        for ln in lanes.iter_mut() {
            self.lane_post(ln, layers - 1)?;
        }
        // the final mix and norm, per lane into its rows of `b.xq`
        let (st, w) = (&self.st, &self.w);
        for ln in lanes.iter_mut() {
            let srcs: Vec<&DevBuf> = ln.blk.iter().map(|&i| &ln.res[i]).chain([&ln.res[ln.p]]).collect();
            mix(&srcs, None, &w.output_query, &[&w.norm], &mut [&mut ln.xq], ln.n, h, h, h, st)?;
            if let Some(d) = self.draft.as_mut() {
                let dst = (dspark::TAPS - 1) * h * 2 + ln.row0 * TAP_ROW * 2;
                d.taps.copy_2d_from(dst, TAP_ROW * 2, &ln.xq, 0, h * 2, h * 2, ln.n, st)?;
            }
        }
        Ok(())
    }

    /// The lane's all-reduce of `part`, on the comm stream once the compute stream's work on it is queued; the compute stream waits for
    /// `ev_m[lane]` before it reads the result.
    fn lane_reduce(&mut self, ln: &mut Lane) -> Result<(), ModelError> {
        self.ev_c.record(&self.st)?;
        graph::wait(&self.cs, &self.ev_c)?;
        self.comm.sum_part_rounded(&mut ln.part, ln.n * self.cfg.hidden, false, &self.cs)?;
        self.ev_m[ln.which].record(&self.cs)?;
        Ok(())
    }

    /// Layer `l` of a lane through the attention output projection (its rank partial lands in `part`).
    fn lane_pre(&mut self, ln: &mut Lane, l: usize) -> Result<(), ModelError> {
        let c = &self.cfg;
        let (h, n, st, w) = (c.hidden, ln.n, &self.st, &self.w);
        let lw = &w.layers[l];
        let rows = if ln.which == 0 { &self.rows } else { &self.rows_b };
        // the drafter's feature: the partial block entering this layer, as stored
        if let Some(d) = self.draft.as_mut() {
            if let Some(k) = d.tap_of[l] {
                d.taps.copy_2d_from(k * h * 2 + ln.row0 * TAP_ROW * 2, TAP_ROW * 2, &ln.res[ln.p], 0, h * 2, h * 2, n, st)?;
            }
        }
        // the attention input(s)
        if l == 0 {
            let g = lw.attn_norm_f32.as_ref().expect("layer 0 keeps its attn_norm as f32");
            // SAFETY: as in `forward_lanes`
            unsafe { glue::rmsnorm(ln.res[ln.p].ptr(), g.ptr(), ln.xq.ptr(), n, h, c.rms_norm_eps, st)? };
        } else {
            let srcs: Vec<&DevBuf> = ln.blk.iter().map(|&i| &ln.res[i]).chain([&ln.res[ln.p]]).collect();
            let gam: Vec<&DevBuf> = lw.attn_gammas.iter().collect();
            let q = lw.attn_query.as_ref().expect("a query in front of every layer but the first");
            if lw.global {
                mix(&srcs, None, q, &gam, &mut [&mut ln.xq, &mut ln.xk, &mut ln.xv], n, h, h, h, st)?;
            } else {
                mix(&srcs, None, q, &gam, &mut [&mut ln.xq], n, h, h, h, st)?;
            }
        }
        let (xk, xv) = if lw.global { (&ln.xk, &ln.xv) } else { (&ln.xq, &ln.xq) };
        let qc = attn::Q_ROW;
        let proj = project_qkv(lw, &mut self.b.dq, &ln.xq, xk, xv, &mut ln.qb, &mut ln.kb, &mut ln.vb, n, h, st)?;
        let kind = if lw.global { LayerKind::Global } else { LayerKind::Local };
        let aw = LayerWeights {
            kind,
            q_scale: &lw.q_scale,
            r_scale: &lw.r_scale,
            rel_proj: &lw.rel_proj,
            k_conv: &lw.k_conv,
            v_conv: &lw.v_conv,
        };
        {
            let kv = match (self.global_of[l], self.local_of[l]) {
                (Some(g), _) => Kv::Global(&self.kv[g], &self.table),
                (_, Some(r)) => Kv::Local(&self.rings[r]),
                _ => unreachable!("every layer is local or global"),
            };
            attn::prologue(&aw, &proj, rows, &self.kv_conv[l], &kv, &mut self.ascr, &mut self.b.rec_pf, st)?;
            attn::conv_commit(rows, &self.b.rec_pf, None, &mut self.kv_conv[l], st)?;
            attn::attention(&proj, rows, &kv, &mut self.ascr, None, &mut ln.ao, qc, st)?;
        }
        if let Some(r) = self.local_of[l] {
            attn::ring_write(rows, &self.ascr, &mut self.rings[r], st)?;
        }
        // the output projection's rank partial: the all-reduce is the comm stream's
        self.b.dq.linear(1, &ln.ao, qc, &lw.w_o, &mut ln.part, h, n, qc, h, LinOut::F32OfBf16, st)?;
        Ok(())
    }

    /// Layer `l` of a lane from the attention output's all-reduce through the MoE (its rank partial lands in `part`).
    fn lane_mid(&mut self, ln: &mut Lane, l: usize) -> Result<(), ModelError> {
        graph::wait(&self.st, &self.ev_m[ln.which])?;
        let c = &self.cfg;
        let (h, n, st, w) = (c.hidden, ln.n, &self.st, &self.w);
        let lw = &w.layers[l];
        let first = l % c.attn_res.block == 0;
        // the attention output conv
        lw.attn_sconv.forward(
            &ln.part,
            ConvIn::F32,
            h,
            &ln.desc,
            &self.attn_state[l],
            Some((&mut ln.aconv, h)),
            None,
            None,
            n,
            st,
        )?;
        conv::commit(&ln.part, ConvIn::F32, h, &ln.cdesc, &mut self.attn_state[l], 1, h, st)?;
        if first {
            ln.blk.push(ln.p);
        }
        // the MoE input
        {
            let last = if first { &ln.aconv } else { &ln.res[ln.p] };
            let srcs: Vec<&DevBuf> = ln.blk.iter().map(|&i| &ln.res[i]).chain([last]).collect();
            let addend = (!first).then_some(&ln.aconv);
            mix(&srcs, addend, &lw.mlp_query, &[&lw.mlp_norm], &mut [&mut ln.xm], n, h, h, h, st)?;
        }
        lw.router.route(&ln.xm, n, &mut ln.rlogits, &mut ln.pick, &mut ln.wts, None, st)?;
        lw.experts.run_prefill_softcap_partial(
            &ln.xm,
            n,
            &ln.pick,
            &ln.wts,
            SoftcapAct::INKLING2,
            &mut self.moe_pf,
            &mut self.own,
            &mut ln.part,
            st,
        )?;
        Ok(())
    }

    /// Layer `l` of a lane from the MoE output's all-reduce through the MoE output conv with its fused residual (the next partial block).
    fn lane_post(&mut self, ln: &mut Lane, l: usize) -> Result<(), ModelError> {
        graph::wait(&self.st, &self.ev_m[ln.which])?;
        let c = &self.cfg;
        let (h, n, st) = (c.hidden, ln.n, &self.st);
        let lw = &self.w.layers[l];
        let first = l % c.attn_res.block == 0;
        let pn = (0..ln.res.len()).find(|i| *i != ln.p && !ln.blk.contains(i)).expect("a free residual buffer");
        {
            let (pv, pout) = pair(&mut ln.res, ln.p, pn);
            let res = Residual { p: (!first).then_some(pv), a: &ln.aconv, p_out: pout, ld: h };
            lw.mlp_sconv.forward(&ln.part, ConvIn::F32, h, &ln.desc, &self.mlp_state[l], None, Some(res), None, n, st)?;
        }
        conv::commit(&ln.part, ConvIn::F32, h, &ln.cdesc, &mut self.mlp_state[l], 1, h, st)?;
        ln.p = pn;
        Ok(())
    }

    /// The gathered top `count` of rows `0..m` of `b.h_rows` (or of `b.xq` when `from_xq`): the rank's shard, its top-k into the
    /// exchange (the other ranks' blocks `-0.0`), the all-reduce as the gather, the merge.
    fn vocab_tail(&mut self, m: usize, count: usize, from_xq: bool) -> Result<Candidates, ModelError> {
        let (h, st, b) = (self.cfg.hidden, &self.st, &mut self.b);
        let shard = Shard::of(self.tp.rank, self.tp.ranks);
        let x = if from_xq { &b.xq } else { &b.h_rows };
        vocab::unembed(x, &self.w.unembed, &mut b.logits, shard.n, m, h, shard, st)?;
        vocab::topk_local(&b.logits, shard.n, shard, count, self.tp.rank, self.tp.ranks, m, true, &mut b.exch, st)?;
        self.comm.sum(&mut b.exch, self.tp.ranks * m * count * 2, st)?;
        vocab::topk_merge(&b.exch, self.tp.ranks, m, count, &mut b.tvals, &mut b.tids, st)?;
        self.stage.sync(st)?;
        let mut vals = vec![0f32; m * count];
        let mut ids = vec![0i32; m * count];
        b.tvals.download_range(0, &mut vals)?;
        b.tids.download_range(0, &mut ids)?;
        Ok(Candidates { rows: m, count, ids, vals })
    }

    /// One prefill chunk; the candidates of batch row `want` when asked. The slots' state advances by every row, the drafter's too.
    pub fn prefill_chunk(&mut self, b: &RowBatch, want: Option<usize>) -> Result<Option<Candidates>, ModelError> {
        self.prefill_chunk_mm(b, want, &[])
    }

    /// [`Inkling2Rank::prefill_chunk`] of one prompt's chunk whose image rows take `splices` (chunk-relative, every written row an
    /// image placeholder).
    pub fn prefill_chunk_mm(
        &mut self,
        b: &RowBatch,
        want: Option<usize>,
        splices: &[Inkling2Splice],
    ) -> Result<Option<Candidates>, ModelError> {
        self.apply_pending()?;
        let segs = self.segments(b, false)?;
        if want.is_some_and(|r| r >= b.rows) {
            return Err(ModelError::Request(format!("candidates of row {want:?} of a chunk of {}", b.rows)));
        }
        if !splices.is_empty() {
            if segs.len() != 1 {
                return Err(ModelError::Request(format!("image rows in a chunk of {} prompts (one prompt a chunk)", segs.len())));
            }
            let ids: Vec<u32> = b.ids.iter().map(|&t| t as u32).collect();
            for s in splices {
                s.check_ids(&ids)?;
            }
        }
        if self.lanes_apply(b, &segs, splices) {
            let na = lane_split(b.rows);
            self.prepare_lanes(b, &segs[0], na)?;
            self.forward_lanes(b.rows, na)?;
        } else {
            self.prepare(b, &segs, false)?;
            self.forward(b.rows, segs.len(), false, splices)?;
        }
        for &(slot, _, n, first) in &segs {
            self.len[slot] = first + n;
        }
        let feed: Vec<CommitSeg> =
            segs.iter().map(|&(slot, row0, rows, pos0)| CommitSeg { slot, pos0, rows, tap_row0: row0 }).collect();
        self.feed_drafter(&feed)?;
        if self.dump.is_some() {
            self.write_logits_dump(b, &segs)?;
        }
        let out = match want {
            None => {
                self.stage.sync(&self.st)?;
                None
            }
            Some(r) => {
                let row = self.cfg.hidden * 2;
                self.b.h_rows.copy_from_at(0, &self.b.xq, r * row, row, &self.st)?;
                Some(self.vocab_tail(1, MAX_CANDIDATES, false)?)
            }
        };
        Ok(out)
    }

    /// A window: candidates for every row; the conv states wait for `commit`.
    pub fn window_candidates(&mut self, b: &RowBatch, count: usize) -> Result<Candidates, ModelError> {
        self.apply_pending()?;
        if count == 0 || count > MAX_CANDIDATES {
            return Err(ModelError::Request(format!("candidate count must be 1..={MAX_CANDIDATES}, got {count}")));
        }
        let segs = self.segments(b, true)?;
        self.prepare(b, &segs, true)?;
        self.forward(b.rows, segs.len(), true, &[])?;
        let c = self.vocab_tail(b.rows, count, true)?;
        self.pending = Some(Pending { keep: vec![None; segs.len()], segs });
        Ok(c)
    }

    // ---- the drafter

    /// Whether this rank runs the DSpark drafter.
    pub fn has_drafter(&self) -> bool {
        self.draft.is_some()
    }

    /// Why `slot` cannot draft a block at position `pos` (its anchor's) now: the drafter's context must end exactly there and hold
    /// what the block reads. `None`: it can.
    pub fn draft_refusal(&self, slot: usize, pos: usize) -> Option<String> {
        let dr = self.draft.as_ref()?;
        if slot >= self.opts.slots || !self.live[slot] {
            return Some(format!("slot {slot} holds no sequence"));
        }
        let len = dr.d.kv.book(slot).len;
        if len != pos {
            return Some(format!("the drafter's context of slot {slot} ends at {len}, the anchor is at {pos}"));
        }
        dr.d.refuse(slot)
    }

    /// Seven greedy drafts for each `(slot, anchor)` (the block at the slot's committed length). Every rank makes this call with the same
    /// requests (a family call): the drafter's all-reduces are the group's. Refused by name, before any collective, when a request
    /// cannot draft ([`Inkling2Rank::draft_refusal`]).
    pub fn propose(&mut self, reqs: &[(usize, u32)]) -> Result<Vec<[u32; DRAFTS]>, ModelError> {
        self.apply_pending()?;
        self.upload_table()?;
        let dr = self.draft.as_mut().ok_or_else(|| ModelError::Request("this rank runs no drafter".into()))?;
        let pr: Vec<ProposeReq> = reqs.iter().map(|&(slot, anchor)| ProposeReq { slot, anchor }).collect();
        let t = TargetTables { embed: &self.w.embed, embed_norm: &dr.embed_norm, unembed: &self.w.unembed };
        let mut comm = RankComm(&self.comm);
        match dr.d.propose(&pr, &t, &self.table, &mut comm, &ProposeOpts::default(), &self.st) {
            Ok(out) => Ok(out.tokens),
            Err(dspark::DraftError::Cuda(e)) => Err(ModelError::Cuda(e)),
            Err(dspark::DraftError::Refused(why)) => Err(ModelError::Request(why)),
        }
    }

    // ---- the prefix cache

    fn snap_layout(&self) -> SnapLayout {
        SnapLayout {
            ring: Ring::bytes_for(1, attn::RING_ROWS),
            kv_conv: ConvState::SLOT_BYTES,
            out_conv: conv::STATE_ROWS * self.cfg.hidden * 2,
            draft: self.draft.as_ref().map_or(0, |dr| Drafter::slot_snapshot_bytes(dr.d.w.geo)),
        }
    }

    /// Bytes of one snapshot slot (the memory model's [`memory::snapshot_bytes`]).
    pub fn snapshot_bytes(&self) -> usize {
        self.snap_layout().total(self.rings.len(), self.cfg.layers)
    }

    /// Allocates `slots` snapshot slots (once).
    pub fn enable_snapshots(&mut self, slots: usize) -> Result<(), ModelError> {
        if self.snaps.is_some() || slots == 0 {
            return Err(ModelError::Config(format!("inkling2: snapshot slots enabled twice or with {slots} slots")));
        }
        let bytes = self.snapshot_bytes();
        let priced =
            memory::snapshot_bytes(&self.cfg, self.tp, self.draft.is_some()).map_err(|e| ModelError::Config(e.to_string()))?;
        if bytes as u64 != priced {
            return Err(ModelError::Config(format!(
                "inkling2: a snapshot holds {bytes} bytes, the memory model priced {priced}"
            )));
        }
        let buf = DevBuf::zeroed(slots * bytes)?;
        self.snaps = Some(SnapPool { buf, bytes, held: vec![None; slots] });
        Ok(())
    }

    /// Snapshot slots no snapshot holds.
    pub fn free_snapshots(&self) -> usize {
        self.snaps.as_ref().map_or(0, |s| s.held.iter().filter(|h| h.is_none()).count())
    }

    /// Copies (`save`) or restores (`!save`) `slot`'s state to or from snapshot slot `idx`, in the layout of [`SnapLayout`].
    fn move_state(&mut self, slot: usize, idx: usize, save: bool) -> Result<(), ModelError> {
        let lay = self.snap_layout();
        let st = &self.st;
        let pool = self.snaps.as_mut().expect("snapshots enabled");
        let mut off = idx * pool.bytes;
        let mut mv = |dev: &mut DevBuf, dev_off: usize, bytes: usize, off: &mut usize| -> Result<(), ModelError> {
            if save {
                pool.buf.copy_from_at(*off, dev, dev_off, bytes, st)?;
            } else {
                dev.copy_from_at(dev_off, &pool.buf, *off, bytes, st)?;
            }
            *off += bytes;
            Ok(())
        };
        for r in self.rings.iter_mut() {
            mv(&mut r.buf, slot * lay.ring, lay.ring, &mut off)?;
        }
        for l in 0..self.cfg.layers {
            mv(&mut self.kv_conv[l].buf, slot * lay.kv_conv, lay.kv_conv, &mut off)?;
            mv(&mut self.attn_state[l], slot * lay.out_conv, lay.out_conv, &mut off)?;
            mv(&mut self.mlp_state[l], slot * lay.out_conv, lay.out_conv, &mut off)?;
        }
        Ok(())
    }

    /// Offset of the drafter's part of snapshot slot `idx`.
    fn snap_draft_off(&self, idx: usize) -> usize {
        let lay = self.snap_layout();
        idx * self.snapshot_bytes() + lay.total(self.rings.len(), self.cfg.layers) - lay.draft
    }

    /// A snapshot of `slot` after its first `len` tokens (the pending commits applied first): its state into a free snapshot slot,
    /// a reference to each of its pages. Returns the snapshot slot, the pages and the snapshot's digest. `None` when no slot is free.
    pub fn take_snapshot(&mut self, slot: usize, len: usize) -> Result<Option<(u32, Vec<u32>, u64)>, ModelError> {
        self.check_slot(slot)?;
        self.apply_pending()?;
        if !self.live[slot] || self.len[slot] != len || len == 0 {
            return Err(ModelError::Request(format!(
                "a snapshot of slot {slot} at {len}: the slot holds {} tokens (live {})",
                self.len[slot], self.live[slot]
            )));
        }
        let pool = self.snaps.as_ref().ok_or_else(|| ModelError::Request("the prefix cache is not enabled".into()))?;
        let Some(idx) = pool.held.iter().position(|h| h.is_none()) else { return Ok(None) };
        self.move_state(slot, idx, true)?;
        let off = self.snap_draft_off(idx);
        let book = match self.draft.as_ref() {
            Some(dr) => {
                let pool = self.snaps.as_mut().expect("checked above");
                Some(dr.d.save_slot(slot, &mut pool.buf, off, &self.st).map_err(draft_err)?)
            }
            None => None,
        };
        let pages = self.tables.retain_prefix(slot, len.div_ceil(memory::PAGE_TOKENS as usize));
        let gens: Vec<u32> = pages.iter().map(|&p| self.tables.generation(p)).collect();
        let digest = snap_digest(len, &pages, &gens, book);
        self.snaps.as_mut().expect("checked above").held[idx] = Some(SnapMeta { len, pages: pages.clone(), book });
        Ok(Some((idx as u32, pages, digest)))
    }

    /// Starts `slot` over from snapshot `snap` (its `len` tokens, its `pages`): the slot's previous pages are let go, the snapshot's full
    /// pages shared by reference, its partial last page copied into a fresh one (every global layer's K and V and the drafter's layer
    /// 2), its rings, conv state and drafter state copied in. Returns the restored state's digest. On an error the slot holds nothing.
    pub fn restore_prefix(&mut self, slot: usize, snap: u32, pages: &[u32], len: usize) -> Result<u64, ModelError> {
        self.check_slot(slot)?;
        self.apply_pending()?;
        let pool = self.snaps.as_ref().ok_or_else(|| ModelError::Request("the prefix cache is not enabled".into()))?;
        let meta = match pool.held.get(snap as usize) {
            Some(Some(m)) if m.len == len && m.pages == pages => m.clone(),
            other => {
                return Err(ModelError::Request(format!(
                    "snapshot {snap} of {len} tokens and {} pages is not held (it holds {:?})",
                    pages.len(),
                    other.as_ref().and_then(|o| o.as_ref()).map(|m| (m.len, m.pages.len()))
                )))
            }
        };
        self.end_slot(slot);
        let page = memory::PAGE_TOKENS as usize;
        let full = len / page;
        self.tables.adopt_shared(slot, &pages[..full]);
        self.table_dirty = true;
        if len % page != 0 {
            let (src, dst) = match self.tables.alloc_block(slot) {
                Ok(b) => (pages[full], b),
                Err(e) => {
                    self.end_slot(slot);
                    return Err(ModelError::Request(format!("slot {slot}: no page for the restored prefix's last page: {e:?}")));
                }
            };
            for kv in self.kv.iter_mut() {
                let pb = kv.dtype.page_bytes();
                kv.k.copy_within(dst as usize * pb, src as usize * pb, pb, &self.st)?;
                kv.v.copy_within(dst as usize * pb, src as usize * pb, pb, &self.st)?;
            }
            if let Some(dr) = self.draft.as_mut() {
                dr.d.copy_plane_page(src, dst, &self.st).map_err(draft_err)?;
            }
        }
        self.move_state(slot, snap as usize, false)?;
        let off = self.snap_draft_off(snap as usize);
        if let Some(dr) = self.draft.as_mut() {
            let pool = self.snaps.as_ref().expect("checked above");
            dr.d.load_slot(slot, &pool.buf, off, meta.book.unwrap_or_default(), &self.st).map_err(draft_err)?;
        }
        self.len[slot] = len;
        self.live[slot] = true;
        let gens: Vec<u32> = pages.iter().map(|&p| self.tables.generation(p)).collect();
        Ok(snap_digest(len, pages, &gens, meta.book))
    }

    /// Lets go of snapshot `snap` and its page references. A snapshot this rank does not hold (it skipped it) has nothing to let go.
    pub fn release_prefix(&mut self, snap: u32, pages: &[u32]) {
        let Some(pool) = self.snaps.as_mut() else { return };
        match pool.held.get_mut(snap as usize) {
            Some(h @ Some(_)) if h.as_ref().is_some_and(|m| m.pages == pages) => {
                *h = None;
                self.tables.release_pages(pages);
            }
            _ => eprintln!(
                "rexl3 level=warn event=inkling2_release_not_held rank={} snapshot={snap} pages={} (nothing let go)",
                self.tp.rank,
                pages.len()
            ),
        }
    }

    fn dump_path(&self, ext: &str) -> PathBuf {
        let d = self.dump.as_ref().expect("dumping");
        d.dir.join(format!("chunk{:05}.{ext}", d.chunk))
    }

    /// Rank 0's per-layer partial blocks, the final norm output and the router picks of the chunk just run, and the sub-op outputs
    /// when [`DUMP_OPS_ENV`] asked for them (device bytes as they are: little-endian on the Sparks).
    fn write_rank0_dump(
        &self,
        n: usize,
        hidden: &[u16],
        fin: &[u16],
        idx: &[i32],
        wt: &[f32],
        ops: Option<&OpsDump>,
    ) -> Result<(), ModelError> {
        let le16 = |v: &[u16]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let io = |e: std::io::Error| ModelError::Config(format!("{DUMP_ENV}: {e}"));
        debug_assert_eq!(hidden.len(), (self.cfg.layers + 1) * n * self.cfg.hidden);
        std::fs::write(self.dump_path("hidden.bf16"), le16(hidden)).map_err(io)?;
        std::fs::write(self.dump_path("hfinal.bf16"), le16(fin)).map_err(io)?;
        std::fs::write(self.dump_path("router_idx.i32"), idx.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())
            .map_err(io)?;
        std::fs::write(self.dump_path("router_w.f32"), wt.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())
            .map_err(io)?;
        if let Some(o) = ops {
            let (l, h) = (self.cfg.layers, self.cfg.hidden);
            debug_assert_eq!(o.moe.len(), l * n * h * 4);
            for (ext, bytes) in [
                ("attn_core.bf16", &o.core),
                ("attn.bf16", &o.attn),
                ("mlp_in.bf16", &o.mlp_in),
                ("router_logits.f32", &o.router_logits),
                ("moe.f32", &o.moe),
            ] {
                std::fs::write(self.dump_path(ext), bytes).map_err(io)?;
            }
        }
        Ok(())
    }

    /// The chunk's soft-capped logits of this rank's shard for every row, and its description.
    fn write_logits_dump(&mut self, b: &RowBatch, segs: &[(usize, usize, usize, usize)]) -> Result<(), ModelError> {
        let shard = Shard::of(self.tp.rank, self.tp.ranks);
        let (h, wr) = (self.cfg.hidden, self.opts.window_rows);
        let mut out: Vec<u8> = Vec::with_capacity(b.rows * shard.n * 4);
        let mut at = 0;
        while at < b.rows {
            let m = wr.min(b.rows - at);
            self.b.h_rows.copy_from_at(0, &self.b.xq, at * h * 2, m * h * 2, &self.st)?;
            vocab::unembed(&self.b.h_rows, &self.w.unembed, &mut self.b.logits, shard.n, m, h, shard, &self.st)?;
            self.st.sync()?;
            let mut v = vec![0f32; m * shard.n];
            self.b.logits.download_range(0, &mut v)?;
            out.extend(v.iter().flat_map(|x| x.to_le_bytes()));
            at += m;
        }
        let io = |e: std::io::Error| ModelError::Config(format!("{DUMP_ENV}: {e}"));
        std::fs::write(self.dump_path("logits.f32"), out).map_err(io)?;
        let (slot, first) = (segs[0].0, segs[0].3);
        let meta = serde_json::json!({
            "slot": slot,
            "first": first,
            "rows": b.rows,
            "segments": segs.len(),
            "tokens": b.ids,
            "vocab_base": shard.base,
            "vocab_cols": shard.n,
        });
        std::fs::write(self.dump_path("json"), meta.to_string()).map_err(io)?;
        if let Some(d) = self.dump.as_mut() {
            d.chunk += 1;
        }
        Ok(())
    }
}
