//! The Mini's rank: one device, TP1, the looped 48-visit forward of a step over the kernels of `gb_cuda::inkling2` and
//! `gb_cuda::inkling2_attn` (the port spec 3 and 6 of the lab notes; the executable form is the oracle's `Inkling2LoopRef.forward`).
//!
//! **A step** is a prefill chunk (one or more prompts' consecutive rows, at most `prefill_rows`) or a window (decode and verify rows, at
//! most `window_rows`, at most [`SLOT_WINDOW_ROWS`] a slot). The step walks the schedule's 48 visits `v` (layer `l`, loop pass `p`):
//!
//! ```text
//! messages   (core, p >= 1)  m[q,k,v,mlp] = mix_raw(bank | 4 message queries)       bank = the previous pass's later blocks + its final P
//! x          l == 0: rmsnorm(P)                 else mix(B, P | attn_queries[l-1], norms)               (q, k, v: 3 outputs on a global layer)
//!            (core, p >= 1)  x_s = rmsnorm(blend_s(mix_raw(B, P | attn_queries[l-1]), m_s)), s in q, k, v
//! q gate r sink = x_q ...; k = x_k wk, v = x_v wv (+ dynamic taps on a global layer)            (EXL3 6-bit, bf16 sink and taps)
//! prologue (K/V conv over the visit's state, clips, value norm, tau, bias table, int8 page write) -> attention -> ring write (sliding)
//! a          = attn_sconv(bf16(attn_out wo))
//! first      ? B.append(P)
//! m_in       = rmsnorm(mix(B, first ? a : P + a | mlp_queries[l]))  (core, p >= 1: blended with m_mlp)
//! P          = bf16(partial + mlp_sconv(bf16(MoE(m_in))))             partial = first ? a : P + a (the conv's fused residual)
//! ```
//!
//! Every core pass after the first restarts from the prelude's `(B, P)`; the coda continues from the last core pass. Then
//! `h = rmsnorm(mix(B, P | output_query))`, the EXL3 unembed with the soft cap and the padding mask, and the top-k.
//!
//! A row's bits do not depend on the other rows of its step (every kernel is row-invariant), so concurrent == solo, chunked == whole,
//! decode == prefill row.
//!
//! **State** is per visit and per slot ([`VisitState`]: the K/V conv, a ring on a sliding visit, a page pool on a global one; the output
//! convs here). A prefill chunk advances all of it at once. A window leaves the conv states as they were and records its rows' raw conv
//! inputs; `commit(slot, keep)` is recorded and applied before the next step (or `begin_slot`) touches anything. K/V themselves live at
//! absolute positions (int8 pages, rings) and are rewritten before anything reads a rejected row's.

use super::bind::{self, Inkling2LoopWeights};
use super::config::Inkling2LoopConfig;
use super::device::{self, DevWeights};
use super::dims::Dims;
use super::memory::{self, MAX_CANDIDATES, SLOT_WINDOW_ROWS};
use super::schedule::Schedule;
use super::vision::LoopSplice;
use crate::error::ModelError;
use crate::forward::Candidates;
use crate::kvtables::{KvError, KvTables};
use crate::rows::RowBatch;
use crate::draft::{Draft, DraftReq};
use super::graphs::{self, LoopGraphKey};
use crate::window_graph::{Decision, Slot, WindowGraphs, WindowGraphStats, GRAPH_LIMIT};
use gb_cuda::attention::BlockTable;
use gb_cuda::graph::{CaptureError, Graph};
use gb_cuda::inkling2::conv::{self, CommitDesc, ConvIn, Residual, RowDesc};
use gb_cuda::inkling2::dense_pipe;
use gb_cuda::inkling2::linear::{exl3_project, exl3_workspace_bytes, linear, Exl3Out, LinOut};
use gb_cuda::inkling2::loop_ctl::Scratch as CtlScratch;
use gb_cuda::inkling2::mix::{mix, mix_raw};
use gb_cuda::inkling2::moe::{BandLanes, SoftcapAct};
use gb_cuda::inkling2::vocab;
use gb_cuda::inkling2_attn::{self as attn, LayerKind, LayerWeights, Mat, Proj, Rows, Scratch, Shape, VisitState};
use gb_cuda::moe::MoeScratch;
use gb_cuda::moe_owned::OwnScratch;
use gb_cuda::moe_prefill::PrefillScratch;
use gb_cuda::rt::HostStage;
use gb_cuda::graph::{fork, join, wait};
use gb_cuda::rt::Event;
use gb_cuda::inkling2::dspark::mini::{
    MiniDraftWeights, MiniDrafter, MiniHostDrafter, MiniTargetTables, TAPS as DRAFT_TAPS, TAP_ROW as DRAFT_TAP_ROW,
};
use gb_cuda::inkling2::dspark::{CommitSeg, DraftError, DrafterOptions, PlaneFmt, ProposeReq, DRAFTS};
use gb_cuda::{glue, CudaError, DevBuf, Stream};
use std::path::PathBuf;
use std::time::Instant;

/// Sizing of the rank, from the memory plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelOptions {
    pub slots: usize,
    /// int8 KV pages (256 tokens of one global visit) of the pool each global visit holds; the 8 visits share the block table.
    pub kv_pages: usize,
    pub max_context: usize,
    /// Rows of the widest prefill chunk.
    pub prefill_rows: usize,
    /// Rows of the widest window (all slots).
    pub window_rows: usize,
}

mod snapshot;
pub use snapshot::SlotState;

/// Where the oracle dump goes (`REXL3_INKLING2_LOOP_DUMP=<dir>`): one safetensors file a prefill chunk, `prefill{chunk:05}.safetensors`, with
/// the planes `hidden` (the partial block entering each of the 48 visits and after the last, bf16 `[49, T, H]`), `core_out`, `h_final`
/// (bf16 `[T, H]`) and `logits` (f32 `[T, 200058]`), and its token ids in `prefill{chunk:05}.json`.
pub const DUMP_ENV: &str = "REXL3_INKLING2_LOOP_DUMP";

/// With the dump on, `REXL3_INKLING2_LOOP_DUMP_OPS=1` also writes the per-visit sub-op planes the oracle's `teacher_force.py` reads
/// (`attn_core`, `attn`, `mlp_in`, `router_logits`, `router_idx`, `router_w`, `moe`, `msg`, `attn_in`).
pub const DUMP_OPS_ENV: &str = "REXL3_INKLING2_LOOP_DUMP_OPS";

struct Dump {
    dir: PathBuf,
    chunk: usize,
    ops: bool,
}

/// The planes of one chunk's dump, little-endian device bytes.
#[derive(Default)]
struct Planes {
    hidden: Vec<u8>,
    core_out: Vec<u8>,
    attn_core: Vec<u8>,
    attn: Vec<u8>,
    mlp_in: Vec<u8>,
    router_logits: Vec<u8>,
    router_idx: Vec<u8>,
    router_w: Vec<u8>,
    moe: Vec<u8>,
    msg: Vec<u8>,
    attn_in: Vec<u8>,
}

/// Appends the first `bytes` of a device buffer to `into` (after the stream's work).
fn grab(st: &Stream, buf: &DevBuf, bytes: usize, into: &mut Vec<u8>) -> Result<(), ModelError> {
    st.sync()?;
    let at = into.len();
    into.resize(at + bytes, 0);
    buf.download_range(0, &mut into[at..])?;
    Ok(())
}

/// A safetensors file of `(name, dtype, shape, bytes)` planes, in order.
fn write_safetensors(path: &std::path::Path, planes: &[(&str, &str, Vec<usize>, &[u8])]) -> std::io::Result<()> {
    let mut header = serde_json::Map::new();
    let mut at = 0usize;
    for (name, dtype, shape, bytes) in planes {
        header.insert(
            name.to_string(),
            serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [at, at + bytes.len()]}),
        );
        at += bytes.len();
    }
    let mut h = serde_json::Value::Object(header).to_string().into_bytes();
    while h.len() % 8 != 0 {
        h.push(b' ');
    }
    let mut out = Vec::with_capacity(8 + h.len() + at);
    out.extend((h.len() as u64).to_le_bytes());
    out.extend(h);
    for (_, _, _, bytes) in planes {
        out.extend_from_slice(bytes);
    }
    std::fs::write(path, out)
}

/// The step's buffers (sized in [`memory::step_items`]; the dense EXL3 outputs and the f32 mix and message planes are listed here).
struct Bufs {
    ids: DevBuf,
    /// The completed blocks, the running partial block and its successors: `layers / block + RESIDUAL_EXTRA` buffers of `[rows, hidden]`
    /// bf16, handed out by index ([`free_buf`]).
    res: Vec<DevBuf>,
    xq: DevBuf,
    xk: DevBuf,
    xv: DevBuf,
    xm: DevBuf,
    /// The attention-input mixes before a controller blend (f32, three on a global layer, one on a sliding one) and the four messages.
    dest: Vec<DevBuf>,
    msg: Vec<DevBuf>,
    qb: DevBuf,
    gb: DevBuf,
    rb: DevBuf,
    sb: DevBuf,
    kb: DevBuf,
    vb: DevBuf,
    dk: DevBuf,
    dv: DevBuf,
    ao: DevBuf,
    rec_pf: DevBuf,
    /// `wo`'s bf16 output, the conv's input (f32 `part` below holds the MoE's bf16-valued sum).
    branch: DevBuf,
    part: DevBuf,
    aconv: DevBuf,
    desc: DevBuf,
    cdesc: DevBuf,
    rlogits: DevBuf,
    pick: DevBuf,
    wts: DevBuf,
    h_rows: DevBuf,
    logits: DevBuf,
    /// The split top-k's stage-1 candidates.
    tpart: DevBuf,
    tvals: DevBuf,
    tids: DevBuf,
    /// The dense EXL3 projections' workspace.
    ws: DevBuf,
}

/// A window whose commits are not applied yet: its segments `(slot, first row, rows, first position)` and the rows each slot keeps.
/// The two side streams of a window's attention inputs and the events that fork and join them.
struct VisitLanes {
    s: [Stream; 2],
    fork: [Event; 2],
    join: [Event; 2],
    q_ready: Event,
}

impl VisitLanes {
    fn new() -> Result<Self, CudaError> {
        Ok(Self {
            s: [rank_stream(true)?, rank_stream(true)?],
            fork: [Event::new()?, Event::new()?],
            join: [Event::new()?, Event::new()?],
            q_ready: Event::new()?,
        })
    }
}

/// A lane of the overlap: the K branch, the V branch, or the MoE band lane `n` (band `n + 1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lane {
    K,
    V,
    Band(usize),
}

/// A deliberate bug of the overlap, set by tests only ([`Inkling2LoopRank::set_mutant`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mutant {
    /// `lane` spins `cycles` before its join, so a join that is missing or too weak lets the rank's stream run ahead of it; with `drop_join` the
    /// join is not made at all (the window then reads a stale lane output: the tests must see the bits differ).
    SlowLane { lane: Lane, cycles: i64, drop_join: bool },
    /// A host synchronisation right after the lanes are forked, which a capture refuses: the capture fails with the lanes forked and not joined.
    FailAfterFork,
    /// An illegal host synchronisation whose error is ignored, right before the prologue launch of every visit (`Prologue`) or before the
    /// split top-k (`TopK`): a capture is invalidated there, so that launch fails inside the capture with the runtime's own 900-series code.
    InvalidateBefore(Launch),
}

/// Where [`Mutant::InvalidateBefore`] strikes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Launch {
    Prologue,
    TopK,
}

struct Pending {
    segs: Vec<(usize, usize, usize, usize)>,
    keep: Vec<Option<usize>>,
}

type Seg = (usize, usize, usize, usize);

/// A draft error as the rank's: a device error is the device's, a refusal a request error.
fn draft_err(e: DraftError) -> ModelError {
    match e {
        DraftError::Cuda(c) => ModelError::Cuda(c),
        DraftError::Refused(why) => ModelError::Request(format!("inkling2_loop drafter: {why}")),
    }
}

/// Most rows one DFlash2 absorb call takes: its block-scaled-free path takes more, but the ring write is the same bits whatever the piece
/// (each row's context K/V is a function of its own tap row), and a piece must stay under the ring's capacity.
const DFLASH2_ABSORB_PIECE: usize = 256;

/// The rank's block drafter ([`Inkling2LoopRank::attach_drafter`] / [`Inkling2LoopRank::attach_dflash`]): either the pack's own
/// DSpark drafter or the trained DFlash2 draft of `--draft DIR`, over the same step's taps (`[rows][4][2304]` bf16, every row of the last
/// prefill chunk or window: the partial block entering visits 5, 23 and 41 as stored, and the final norm's output), from which a prefill
/// chunk and a commit feed the drafter's context.
struct RankDraft {
    /// The pack's own block drafter (`--spec dspark|auto`): `embed_norm` as bf16 (a proposal's anchor row).
    dspark: Option<DsparkDraft>,
    /// The trained DFlash2 draft (`--spec dflash2|auto` with `--draft DIR`): its context ends at `end[slot]` (`0` after a slot begins),
    /// and a proposal needs it to reach exactly the anchor's position.
    dflash2: Option<DflashDraft>,
    taps: DevBuf,
    /// `tap_of[visit]`: the tap the partial block entering `visit` fills (the last tap, the final norm's output, has no visit).
    tap_of: Vec<Option<usize>>,
}

pub struct DsparkDraft {
    d: MiniDrafter,
    embed_norm: DevBuf,
    max_reqs: usize,
}

pub struct DflashDraft {
    d: Draft,
    end: Vec<usize>,
}

/// Which drafter proposes for one stream (`REXL3_INKLING2_LOOP_SPEC_PICK` forces one; `auto` picks per stream from its own text).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pick {
    Dspark,
    Dflash2,
}

/// The switch, read once: `auto` (the default), `dspark` or `dflash2`.
pub const ENV_PICK: &str = "REXL3_INKLING2_LOOP_SPEC_PICK";

fn pick_mode() -> Option<Pick> {
    use std::sync::OnceLock;
    static M: OnceLock<Option<Pick>> = OnceLock::new();
    *M.get_or_init(|| match std::env::var(ENV_PICK).ok().as_deref() {
        Some("dspark") => Some(Pick::Dspark),
        Some("dflash2") => Some(Pick::Dflash2),
        _ => None,
    })
}

/// Streams whose own text is at least this long take the pack's drafter (`2026-11-29-dflash2-pick`: 78.7 tok/s against 75.6 on long
/// documents). 800 is the measured lower end of the harness's long-document kind (814 tokens; the next longest kind is agentic at 56
/// to 740, which the two drafters serve alike), so the gate separates documents from chat on this pack's own prompt sizes.
pub const PICK_LONG_TOKENS: usize = 800;
/// Share of single-byte (`id < 128`) tokens, over the stream's last [`PICK_WINDOW`] tokens, above which it is taken for code or
/// structured output, where the pack's drafter leads (code 87.0 against 73.3 tok/s; structured within 0.3 %).
pub const PICK_MARKUP_SHARE: f32 = 0.30;
pub const PICK_WINDOW: usize = 128;

impl Pick {
    /// The drafter a stream's own text says to use, by the expected tokens a millisecond each measured on the 73-prompt harness
    /// (`2026-11-29-dflash2-serve`, `raw/harness-full.txt`): the trained draft on prose (2.429 tokens a step against 1.530), this pack's
    /// on code (2.893 against 2.589), long context (2.898 against 2.684) and agentic rounds (2.724 against 2.757 at the same step time).
    /// The class is the stream's own: its length first (a long stream is long whatever it reads), then how much of its recent text is
    /// single-byte tokens (markup, operators, digits), then prose. `dflash2_only` / `dspark_only` follow the attachment and the switch.
    /// Multilingual text is not separated from prose here and takes the trained draft, which measured 5.7 % behind on it.
    pub fn of_stream(generated: &[u32], total: usize, have: (bool, bool)) -> Pick {
        let (dspark, dflash2) = have;
        if let Some(m) = pick_mode() {
            return match (m, dspark, dflash2) {
                (Pick::Dflash2, _, true) => Pick::Dflash2,
                (Pick::Dspark, true, _) => Pick::Dspark,
                _ => Pick::of_stream_auto(generated, total, have),
            };
        }
        Pick::of_stream_auto(generated, total, have)
    }

    fn of_stream_auto(generated: &[u32], total: usize, have: (bool, bool)) -> Pick {
        let (dspark, dflash2) = have;
        if !dflash2 {
            return Pick::Dspark;
        }
        if !dspark {
            return Pick::Dflash2;
        }
        // the length gate reads the WHOLE stream (a long prompt is a long stream whatever it reads); the markup gate reads only what the
        // model itself has generated, so a chat template's own punctuation cannot decide it
        if total >= PICK_LONG_TOKENS {
            return Pick::Dspark;
        }
        let tail = &generated[generated.len().saturating_sub(PICK_WINDOW)..];
        if !tail.is_empty() {
            let ascii = tail.iter().filter(|&&t| t < 128).count() as f32 / tail.len() as f32;
            if ascii >= PICK_MARKUP_SHARE {
                return Pick::Dspark;
            }
        }
        Pick::Dflash2
    }
}

impl RankDraft {
    /// Most proposals one call takes.
    fn max_reqs(&self) -> usize {
        match (&self.dspark, &self.dflash2) {
            (Some(s), _) => s.max_reqs,
            (None, Some(f)) => f.d.max_seqs,
            (None, None) => 1,
        }
    }
    /// The context length of `slot` of the drafter that would propose for `pick`, and `None` when that drafter is not attached.
    fn len_of(&self, pick: Pick, slot: usize) -> Option<usize> {
        match pick {
            Pick::Dspark => self.dspark.as_ref().map(|s| s.d.kv.book(slot).len),
            Pick::Dflash2 => self.dflash2.as_ref().map(|f| f.end[slot]),
        }
    }
    /// Whether `pick` is attached.
    fn has(&self, pick: Pick) -> bool {
        match pick {
            Pick::Dspark => self.dspark.is_some(),
            Pick::Dflash2 => self.dflash2.is_some(),
        }
    }
    /// Why `pick` cannot draft in `slot` now (its own state, past the context check).
    fn refuse_of(&mut self, pick: Pick, slot: usize) -> Option<String> {
        match pick {
            Pick::Dspark => self.dspark.as_mut().map(|s| s.d.refuse(slot)).unwrap_or(Some("the pack's drafter is not attached".into())),
            // the DFlash2 draft refuses nothing but a context that is not at the anchor (checked by the caller)
            Pick::Dflash2 => None,
        }
    }
    fn reset_slot(&mut self, slot: usize) {
        if let Some(s) = self.dspark.as_mut() {
            s.d.reset_slot(slot);
        }
        if let Some(f) = self.dflash2.as_mut() {
            f.end[slot] = 0;
        }
    }
}

/// A stream of the rank's: of the greatest priority unless `REXL3_INKLING2_LOOP_PRIORITY=0`, so that an image encode (default priority, another
/// thread) sharing the device cannot make a decode window wait for its kernels' blocks.
fn rank_stream(nonblocking: bool) -> Result<Stream, CudaError> {
    if !graphs::priority_on() {
        return if nonblocking { Stream::new_nonblocking() } else { Stream::new() };
    }
    Stream::new_high_priority(nonblocking)
}

/// A zeroed buffer of `bytes`, counted in `total`.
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

/// The first residual buffer none of `held` names.
fn free_buf(n: usize, held: &[usize]) -> usize {
    (0..n).find(|i| !held.contains(i)).expect("a free residual buffer")
}

/// The Mini's rank.
pub struct Inkling2LoopRank {
    pub cfg: Inkling2LoopConfig,
    pub opts: ModelOptions,
    sched: Schedule,
    d: Dims,
    w: DevWeights,
    st: Stream,
    stage: HostStage,
    /// Per visit: the K/V conv, the ring or the page pool, the window record.
    vs: VisitState,
    /// Per visit: the attention-output and MoE-output conv states `[slots][3][hidden]` and their window records `[slots * 8][hidden]`.
    attn_state: Vec<DevBuf>,
    mlp_state: Vec<DevBuf>,
    attn_rec: Vec<DevBuf>,
    mlp_rec: Vec<DevBuf>,
    /// The (window record, state) tables of one batched commit over all visits: the attention convs' entries then the MoE convs'.
    commit_tab: DevBuf,
    keep: DevBuf,
    tables: KvTables,
    table: BlockTable,
    table_dirty: bool,
    b: Bufs,
    rows: Rows,
    ascr: Scratch,
    ctl: CtlScratch,
    /// The decode MoE's scratch: one per band of the widest layer, so the bands' chains can run side by side ([`graphs::ENV_OVERLAP`]).
    moe_dec: Vec<MoeScratch>,
    own_dec: Vec<OwnScratch>,
    band_out: Vec<DevBuf>,
    lanes: BandLanes,
    /// The window's side streams (lane 0: the K branch, lane 1: the V branch and the gate), their workspaces and controller scratches.
    vlanes: VisitLanes,
    lane_ws: Vec<DevBuf>,
    lane_ctl: Vec<CtlScratch>,
    /// Whether independent chains run on side streams (on unless `REXL3_INKLING2_LOOP_OVERLAP=0`).
    overlap: bool,
    moe_pf: PrefillScratch,
    own: OwnScratch,
    live: Vec<bool>,
    len: Vec<usize>,
    /// Per slot, the prompt's token count: the stream's own generated text starts there (the per-stream drafter choice reads only that).
    /// Recorded when the slot's first decode window runs, which is the moment its prefill closed (`len` holds the prompt then), and
    /// cleared with the slot.
    prompt_len: Vec<usize>,
    /// Whether that first window has run for the slot.
    prompted: Vec<bool>,
    /// The prefix cache's snapshot slots ([`Inkling2LoopRank::enable_snapshots`]); `None` without a cache.
    snaps: Option<snapshot::SnapPool>,
    /// The block drafter ([`Inkling2LoopRank::attach_drafter`]); `None` without one, and then no tap is written and nothing runs.
    draft: Option<RankDraft>,
    pending: Option<Pending>,
    /// The first error a call that cannot return one hit (`commit`, `end_slot`): reported by the next `flush`.
    error: Option<ModelError>,
    dump: Option<Dump>,
    /// The CUDA graphs of the decode windows ([`super::graphs`]) and the non-blocking stream a capture runs on.
    graphs: WindowGraphs<Graph, LoopGraphKey>,
    /// The drafter's proposals' graphs, one a request count (`1..=max_reqs`): the launches of a proposal never change but for the count.
    draft_graphs: WindowGraphs<Graph, usize>,
    graph_cap: Option<Stream>,
    /// Global chunks the context reaches: the ceiling of a graph's chunk bucket.
    chunk_cap: usize,
    /// Nodes of the last graph captured, and the timing diagnostic ([`graphs::ENV_TIMING`]).
    graph_nodes: usize,
    /// Test hook: a host synchronisation inside a capture, which the runtime refuses ([`Inkling2LoopRank::set_capture_sync_mutant`]).
    capture_sync_mutant: bool,
    fail_commit: bool,
    mutant: Option<Mutant>,
    timing: Option<graphs::WindowTiming>,
    /// Device bytes of the slots' state, the window records and the step buffers.
    pub buffer_bytes: u64,
}

impl Inkling2LoopRank {
    /// Allocates the rank's state and step buffers around loaded weights.
    pub fn new(cfg: Inkling2LoopConfig, w: DevWeights, opts: ModelOptions) -> Result<Self, ModelError> {
        if opts.slots == 0 || opts.prefill_rows == 0 || opts.window_rows == 0 || opts.kv_pages == 0 {
            return Err(ModelError::Config(format!("inkling2_loop: model options with a zero: {opts:?}")));
        }
        if opts.prefill_rows > attn::MAX_ROWS.min(8192) || opts.window_rows > 128 {
            return Err(ModelError::Config(format!(
                "inkling2_loop: a prefill chunk is at most 8,192 rows and a window at most 128 (asked {} and {})",
                opts.prefill_rows, opts.window_rows
            )));
        }
        // the decode chain's launches overlap their predecessors' tails (timing only); `REXL3_GLM_PDL=0` turns it off
        gb_cuda::inkling2::linear::use_pdl_unless_env_says_otherwise(gb_cuda::inkling2::linear::PDL_DECODE_CHAIN);
        let d = Dims::from_config(&cfg);
        let sched = Schedule::new(&cfg);
        let shape = Shape::MINI;
        let (h, slots, visits) = (d.hidden, opts.slots, d.visits);
        let rows = opts.prefill_rows.max(opts.window_rows);
        let (p, wr, r, hb) = (opts.prefill_rows as u64, opts.window_rows as u64, rows as u64, h as u64);
        let mut total = 0u64;
        let kinds: Vec<LayerKind> =
            sched.visits().iter().map(|v| if v.global { LayerKind::Global } else { LayerKind::Local }).collect();
        super::bootmem::stage("rank_start");
        let vs = VisitState::new(shape, &kinds, slots, d.ring_rows, opts.kv_pages, opts.window_rows)?;
        total += VisitState::bytes_for(shape, &kinds, slots, d.ring_rows, opts.kv_pages, opts.window_rows) as u64;
        super::bootmem::stage("visit_state_kv_pool_rings");
        let (mut attn_state, mut mlp_state, mut attn_rec, mut mlp_rec) = (vec![], vec![], vec![], vec![]);
        for _ in 0..visits {
            attn_state.push(alloc((slots * conv::STATE_ROWS) as u64 * hb * 2, &mut total)?);
            mlp_state.push(alloc((slots * conv::STATE_ROWS) as u64 * hb * 2, &mut total)?);
            attn_rec.push(alloc((slots * SLOT_WINDOW_ROWS) as u64 * hb * 2, &mut total)?);
            mlp_rec.push(alloc((slots * SLOT_WINDOW_ROWS) as u64 * hb * 2, &mut total)?);
        }
        let pairs: Vec<(&DevBuf, &DevBuf)> = (0..visits)
            .map(|v| (&attn_rec[v], &attn_state[v]))
            .chain((0..visits).map(|v| (&mlp_rec[v], &mlp_state[v])))
            .collect();
        let commit_tab = conv::layer_table(&pairs)?;
        let keep = alloc(wr * 4, &mut total)?;
        let max_blocks = memory::max_blocks(opts.max_context);
        let tables = KvTables::new(opts.kv_pages, slots, max_blocks);
        let table = BlockTable::from_host(&vec![Vec::new(); slots], max_blocks)?;
        total += (slots * max_blocks * 4) as u64;
        super::bootmem::stage("slot_state_conv_tables");
        // the step
        let nres = cfg.layers / cfg.attn_res.block + memory::RESIDUAL_EXTRA as usize;
        let res = (0..nres).map(|_| alloc(r * hb * 2, &mut total)).collect::<Result<Vec<_>, _>>()?;
        let (qr, kvd) = (d.q_width as u64, d.kv_width as u64);
        let dyn_cols = (d.kv_heads * cfg.sconv_kernel) as u64;
        // one workspace serves every dense EXL3 launch (the launches are in stream order): the widest over the weights and the row counts; the dense
        // pipe's rotated inputs of up to three tensors that share an input (q, gate, r; k and v) sit side by side in it
        let mut ws_bytes = 0usize;
        for l in &w.layers {
            for (x, shared) in [(&l.wq, 3), (&l.gate, 3), (&l.wr, 3), (&l.wk, 2), (&l.wv, 2), (&l.wo, 1)] {
                for n in [rows, opts.window_rows] {
                    ws_bytes = ws_bytes.max(dense_pipe::workspace_bytes(x, n, shared));
                }
            }
        }
        for n in [opts.window_rows, 1] {
            ws_bytes = ws_bytes.max(exl3_workspace_bytes(&w.unembed, n));
        }
        // the side streams' dense EXL3 workspaces (window rows only: the lanes run in windows) and controller scratches
        let mut lane_ws_bytes = 0usize;
        for l in &w.layers {
            for x in [&l.gate, &l.wk, &l.wv] {
                lane_ws_bytes = lane_ws_bytes.max(exl3_workspace_bytes(x, opts.window_rows));
            }
        }
        let lane_ws: Vec<DevBuf> = (0..2).map(|_| alloc(lane_ws_bytes as u64, &mut total)).collect::<Result<_, _>>()?;
        let lane_ctl: Vec<CtlScratch> = (0..2).map(|_| CtlScratch::new(opts.window_rows, h)).collect::<Result<_, _>>()?;
        total += 2 * CtlScratch::bytes(opts.window_rows, h) as u64;
        super::bootmem::stage("lane_scratch");
        let vocab_cols = vocab::EXL3_COLUMNS;
        let b = Bufs {
            ids: alloc(r * 4, &mut total)?,
            res,
            xq: alloc(r * hb * 2, &mut total)?,
            xk: alloc(r * hb * 2, &mut total)?,
            xv: alloc(r * hb * 2, &mut total)?,
            xm: alloc(r * hb * 2, &mut total)?,
            dest: (0..3).map(|_| alloc(r * hb * 4, &mut total)).collect::<Result<Vec<_>, _>>()?,
            msg: (0..4).map(|_| alloc(r * hb * 4, &mut total)).collect::<Result<Vec<_>, _>>()?,
            qb: alloc(r * qr * 2, &mut total)?,
            gb: alloc(r * qr * 2, &mut total)?,
            rb: alloc(r * d.r_width as u64 * 2, &mut total)?,
            sb: alloc(r * d.heads as u64 * 2, &mut total)?,
            kb: alloc(r * kvd * 2, &mut total)?,
            vb: alloc(r * kvd * 2, &mut total)?,
            dk: alloc(r * dyn_cols * 2, &mut total)?,
            dv: alloc(r * dyn_cols * 2, &mut total)?,
            ao: alloc(r * qr * 2, &mut total)?,
            rec_pf: alloc(p * d.kv_row as u64 * 2, &mut total)?,
            branch: alloc(r * hb * 2, &mut total)?,
            part: alloc(r * hb * 4, &mut total)?,
            aconv: alloc(r * hb * 2, &mut total)?,
            desc: alloc(r * 8, &mut total)?,
            cdesc: alloc(r * 16, &mut total)?,
            rlogits: alloc(r * d.experts as u64 * 4, &mut total)?,
            pick: alloc(r * d.topk as u64 * 4, &mut total)?,
            wts: alloc(r * d.topk as u64 * 4, &mut total)?,
            h_rows: alloc(wr * hb * 2, &mut total)?,
            logits: alloc(wr * vocab_cols as u64 * 4, &mut total)?,
            tpart: alloc(vocab::split_part_bytes(opts.window_rows, vocab::EXL3_COLUMNS, MAX_CANDIDATES) as u64, &mut total)?,
            tvals: alloc(wr * MAX_CANDIDATES as u64 * 4, &mut total)?,
            tids: alloc(wr * MAX_CANDIDATES as u64 * 4, &mut total)?,
            ws: alloc(ws_bytes as u64, &mut total)?,
        };
        super::bootmem::stage("step_buffers");
        let rows_plan = Rows::with_capacity(rows)?;
        total += (rows * 8 + Rows::plan_bytes(rows)) as u64;
        let cap = Scratch::partials_for(opts.window_rows.min(128), opts.max_context);
        let ascr = Scratch::with_shape(shape, rows, cap)?;
        total += Scratch::bytes_for_shape(shape, rows, cap) as u64;
        let ctl = CtlScratch::new(rows, h)?;
        total += CtlScratch::bytes(rows, h) as u64;
        super::bootmem::stage("attention_and_controller_scratch");
        let moe = d.moe_dims(cfg.route_scale);
        let max_bands = w.layers.iter().map(|l| l.experts.band_count()).max().unwrap_or(1).max(1);
        let dec_rows = opts.window_rows.min(128);
        let moe_dec: Vec<MoeScratch> = (0..max_bands).map(|_| MoeScratch::new(&moe, dec_rows)).collect::<Result<_, _>>()?;
        total += moe_dec.iter().map(|m| m.bytes() as u64).sum::<u64>();
        let own_dec: Vec<OwnScratch> = (0..max_bands).map(|_| OwnScratch::new(&moe, dec_rows)).collect::<Result<_, _>>()?;
        total += max_bands as u64 * OwnScratch::bytes_for(&moe, dec_rows) as u64;
        let band_out: Vec<DevBuf> = (1..max_bands).map(|_| alloc((dec_rows * h * 4) as u64, &mut total)).collect::<Result<_, _>>()?;
        let lanes = BandLanes::new(max_bands - 1, graphs::priority_on())?;
        let mut moe_pf = PrefillScratch::new(&moe, opts.prefill_rows)?;
        moe_pf.use_parallel_plan(true);
        moe_pf.use_fused_groups(true);
        total += moe_pf.bytes() as u64;
        let own = OwnScratch::new(&moe, rows)?;
        total += OwnScratch::bytes_for(&moe, rows) as u64;
        super::bootmem::stage("moe_scratch_decode_prefill_owned");
        let opts_max_context = opts.max_context;
        let ops = std::env::var(DUMP_OPS_ENV).is_ok_and(|v| !v.is_empty() && v != "0");
        let dump = std::env::var_os(DUMP_ENV).map(|dir| Dump { dir: PathBuf::from(dir), chunk: 0, ops });
        let mut rank = Self {
            live: vec![false; slots],
            len: vec![0; slots],
            prompt_len: vec![0; slots],
            prompted: vec![false; slots],
            snaps: None,
            draft: None,
            cfg,
            opts,
            sched,
            d,
            w,
            st: rank_stream(false)?,
            stage: HostStage::new(),
            vs,
            attn_state,
            mlp_state,
            attn_rec,
            mlp_rec,
            commit_tab,
            keep,
            tables,
            table,
            table_dirty: false,
            b,
            rows: rows_plan,
            ascr,
            ctl,
            moe_dec,
            own_dec,
            band_out,
            lanes,
            vlanes: VisitLanes::new()?,
            lane_ws,
            lane_ctl,
            overlap: !matches!(std::env::var(graphs::ENV_OVERLAP).as_deref(), Ok("0" | "off" | "false" | "no")),
            moe_pf,
            own,
            pending: None,
            error: None,
            dump: None,
            graphs: WindowGraphs::from_env(graphs::ENV, graphs::ENV_AT),
            draft_graphs: WindowGraphs::from_env(graphs::ENV, graphs::ENV_AT),
            graph_cap: rank_stream(true).ok(),
            chunk_cap: graphs::chunk_cap(opts_max_context),
            graph_nodes: 0,
            capture_sync_mutant: false,
            fail_commit: false,
            mutant: None,
            timing: std::env::var(graphs::ENV_TIMING).is_ok_and(|v| !v.is_empty() && v != "0").then(graphs::WindowTiming::default),
            buffer_bytes: total,
        };
        if let Some(dp) = dump {
            let (dir, ops) = (dp.dir, dp.ops);
            rank.set_dump(Some((dir, ops)))?;
        }
        super::bootmem::stage("rank_ready");
        gb_cuda::rt::device_sync()?;
        Ok(rank)
    }

    /// Turns the oracle dump on (`Some((dir, ops))`) or off. Every prefill chunk is written out: oracle runs only.
    pub fn set_dump(&mut self, to: Option<(PathBuf, bool)>) -> Result<(), ModelError> {
        self.dump = match to {
            None => None,
            Some((dir, ops)) => {
                std::fs::create_dir_all(&dir).map_err(|e| ModelError::Config(format!("{DUMP_ENV}: {}: {e}", dir.display())))?;
                eprintln!(
                    "rexl3 level=warn event=inkling2_loop_dump dir={} ops={ops} (every prefill chunk is written out: oracle runs only)",
                    dir.display()
                );
                Some(Dump { dir, chunk: 0, ops })
            }
        };
        Ok(())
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
        let per = conv::STATE_ROWS * self.d.hidden * 2;
        for v in 0..self.d.visits {
            self.vs.conv_mut(v).reset_slot(slot, &self.st)?;
            self.attn_state[v].memset_range_async(slot * per, per, 0, &self.st)?;
            self.mlp_state[v].memset_range_async(slot * per, per, 0, &self.st)?;
        }
        if !self.tables.blocks_of(slot).is_empty() {
            self.tables.release(slot);
            self.table_dirty = true;
        }
        self.len[slot] = 0;
        self.live[slot] = true;
        self.prompt_len[slot] = 0;
        self.prompted[slot] = false;
        if let Some(dr) = self.draft.as_mut() {
            dr.reset_slot(slot);
        }
        Ok(())
    }

    /// Releases the slot's pages. Idempotent.
    /// `slot`'s prompt length (0 until its first decode window runs): a stream's generated tokens start there.
    pub fn prompt_len(&self, slot: usize) -> usize {
        self.prompt_len.get(slot).copied().unwrap_or(0)
    }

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
        self.live[slot] = false;
        self.len[slot] = 0;
    }

    /// The segments of a batch, checked: live distinct slots, each starting at its slot's length, consecutive positions.
    fn segments(&self, b: &RowBatch, window: bool) -> Result<Vec<Seg>, ModelError> {
        if b.rows == 0 || b.ids.len() != b.rows || b.positions.len() != b.rows || b.seq_start.len() != b.seq_slot.len() + 1 {
            return Err(ModelError::Request("a malformed row batch".into()));
        }
        if b.parents.is_some() || b.rope3.is_some() {
            return Err(ModelError::Request("inkling2_loop runs chains of text rows (no trees, no M-RoPE rows)".into()));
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
    ///
    /// The commits are taken before the work and `commit` has already advanced each slot's length, so a failure of the work leaves slots whose
    /// conv, ring and drafter state is behind their length, with nothing left to retry: it is [`ModelError::StateLost`] (fatal, as the Qwen
    /// family's), not an error of whichever request called next.
    fn apply_pending(&mut self) -> Result<(), ModelError> {
        let Some(p) = self.pending.take() else { return Ok(()) };
        self.apply_commits(p).map_err(|e| {
            ModelError::StateLost(format!(
                "the commits of the last window could not be applied ({e}): the slots' conv, ring and drafter state is behind their lengths"
            ))
        })
    }

    fn apply_commits(&mut self, p: Pending) -> Result<(), ModelError> {
        // the drafter takes the kept rows' taps now: the window's are still in the buffer (the next step overwrites them)
        let feed: Vec<CommitSeg> = p
            .segs
            .iter()
            .enumerate()
            .filter_map(|(i, &(slot, row0, _, first))| {
                p.keep[i].map(|k| CommitSeg { slot, pos0: first, rows: k, tap_row0: row0 })
            })
            .collect();
        self.feed_drafter(&feed)?;
        gb_engine::round_trace::mark("c_fed");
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
        if std::mem::take(&mut self.fail_commit) {
            return Err(ModelError::Cuda(CudaError(9)));
        }
        let h = self.d.hidden;
        self.stage.upload(&mut self.keep, &keep, &self.st)?;
        self.stage.upload(&mut self.b.cdesc, &cds, &self.st)?;
        self.vs.commit(&self.rows, Some(&self.keep), &self.st)?;
        conv::commit_layers(&self.commit_tab, 2 * self.d.visits, ConvIn::Bf16, h, &self.b.cdesc, cds.len(), h, &self.st)?;
        gb_engine::round_trace::mark("c_committed");
        Ok(())
    }

    /// Keeps `keep` rows of the slot's segment of the last window (applied before the next step).
    pub fn commit(&mut self, slot: usize, keep: usize) {
        let r = (|| -> Result<(), ModelError> {
            let p = self.pending.as_mut().ok_or_else(|| ModelError::Request(format!("slot {slot} has no window to commit")))?;
            let i = p
                .segs
                .iter()
                .position(|s| s.0 == slot)
                .ok_or_else(|| ModelError::Request(format!("slot {slot} was not in the last window")))?;
            let (_, _, rows, first) = p.segs[i];
            if keep == 0 || keep > rows || p.keep[i].is_some() {
                return Err(ModelError::Request(format!(
                    "slot {slot}: a commit of {keep} rows of a window of {rows} (or a second commit)"
                )));
            }
            p.keep[i] = Some(keep);
            self.len[slot] = first + keep;
            Ok(())
        })();
        if let Err(e) = r {
            self.error.get_or_insert(e);
        }
    }

    /// Waits for the device; returns the first error a call that could not return one recorded.
    pub fn flush(&mut self) -> Result<(), ModelError> {
        self.stage.sync(&self.st)?;
        // the drafter's staging buffers are released only by a sync: a window or a chunk the drafter was fed from, with no proposal after it,
        // would keep them (and allocate afresh at every upload) for ever
        if let Some(dr) = self.draft.as_mut() {
            if let Some(s) = dr.dspark.as_mut() {
                s.d.sync(&self.st)?;
            }
        }
        match self.error.take() {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    /// Gives every segment's slot the pages its rows reach, and uploads the block table when a page was added.
    fn ensure_pages(&mut self, segs: &[Seg]) -> Result<(), ModelError> {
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

    fn upload_table(&mut self) -> Result<(), ModelError> {
        if self.table_dirty {
            let lists: Vec<Vec<u32>> = (0..self.opts.slots).map(|s| self.tables.blocks_of(s).to_vec()).collect();
            self.table.upload_on(&lists, &mut self.stage, &self.st)?;
            self.table_dirty = false;
        }
        Ok(())
    }

    /// Prepares a step: pages, the row plan, the token ids and the conv descriptors.
    fn prepare(&mut self, b: &RowBatch, segs: &[Seg], window: bool) -> Result<(), ModelError> {
        self.ensure_pages(segs)?;
        self.stage.upload(&mut self.b.ids, &b.ids, &self.st)?;
        self.rows.upload_for(Shape::MINI, &b.row_slot, &b.positions, &self.st)?;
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

    /// The forward of a step over the 48 visits: the final norm output lands in `b.xq` `[rows, hidden]`. With `dump`, the planes of the
    /// chunk are collected (a prefill chunk only) and returned.
    fn forward(
        &mut self,
        n: usize,
        nseg: usize,
        window: bool,
        dump_ops: Option<bool>,
        splices: &[LoopSplice],
    ) -> Result<Option<Planes>, ModelError> {
        let c = &self.cfg;
        let (h, eps) = (c.hidden, c.rms_norm_eps);
        let st = &self.st;
        let b = &mut self.b;
        let w = &self.w;
        let vs = &mut self.vs;
        let nres = b.res.len();
        let qr = self.d.q_width;
        let (kvd, dyn_cols) = (self.d.kv_width, self.d.kv_heads * c.sconv_kernel);
        let (rw, nh) = (self.d.r_width, self.d.heads);
        let core_start = c.loop_cfg.core_start;
        let core_end = core_start + c.loop_cfg.core_layers();
        let passes = c.loop_cfg.passes;
        let par = window && self.overlap;
        let mutant = self.mutant;
        let (vl, lctl, lws) = (&self.vlanes, &mut self.lane_ctl, &mut self.lane_ws);
        let mut planes = dump_ops.map(|_| Planes::default());
        let mut taps = self.draft.as_mut().map(|d| (&mut d.taps, &d.tap_of));
        let tap_ld = DRAFT_TAP_ROW * 2;
        let ops = dump_ops == Some(true);
        // SAFETY: every pointer is a live device buffer of at least `n` rows of the sizes given
        unsafe {
            glue::embed(w.embed.ptr(), b.ids.ptr(), b.res[0].ptr(), n, h, c.vocab, st)?;
            glue::rmsnorm(b.res[0].ptr(), w.embed_norm_f32.ptr(), b.res[0].ptr(), n, h, eps, st)?;
        }
        // an image's rows are the tower's projector output in place of their normed text embeddings (`vision.rs`, the splice contract)
        for s in splices {
            s.write(&mut b.res[0], st)?;
        }
        let mut blocks: Vec<usize> = Vec::with_capacity(8);
        let mut p = 0usize;
        // the prelude's state every core pass restarts from, and the previous pass's message bank (its later blocks and its final P)
        let mut prelude: Option<(usize, Vec<usize>)> = None;
        let mut bank: Option<(Vec<usize>, usize)> = None;
        let held = |blocks: &[usize], p: usize, prelude: &Option<(usize, Vec<usize>)>, bank: &Option<(Vec<usize>, usize)>| -> Vec<usize> {
            let mut v: Vec<usize> = blocks.to_vec();
            v.push(p);
            if let Some((pp, pb)) = prelude {
                v.push(*pp);
                v.extend(pb);
            }
            if let Some((bb, bp)) = bank {
                v.push(*bp);
                v.extend(bb);
            }
            v
        };
        for vis in self.sched.visits() {
            let (v, l) = (vis.visit, vis.layer);
            let lw = &w.layers[l];
            let first = vis.block_boundary;
            if vis.looped && l == core_start {
                if vis.pass == 0 {
                    prelude = Some((p, blocks.clone()));
                } else {
                    let (pp, pb) = prelude.as_ref().expect("the prelude is saved before the core's first pass");
                    bank = Some((blocks[pb.len() + 1..].to_vec(), p));
                    p = *pp;
                    blocks = pb.clone();
                }
            }
            if let Some(pl) = planes.as_mut() {
                grab(st, &b.res[p], n * h * 2, &mut pl.hidden)?;
            }
            // the drafter's feature: the partial block entering this visit, as stored
            if let Some((t, of)) = taps.as_mut() {
                if let Some(k) = of[v] {
                    t.copy_2d_from(k * h * 2, tap_ld, &b.res[p], 0, h * 2, h * 2, n, st)?;
                }
            }
            // the four messages of this core layer from the previous pass's bank
            if vis.messages {
                let (bb, bp) = bank.as_ref().expect("a message bank on a core pass after the first");
                let srcs: Vec<&DevBuf> = bb.iter().map(|&i| &b.res[i]).chain([&b.res[*bp]]).collect();
                let lp = lw.looped.as_ref().expect("a core layer has its controllers");
                let mut outs: Vec<&mut DevBuf> = b.msg.iter_mut().collect();
                mix_raw(&srcs, None, &lp.msg_queries, &mut outs, n, h, h, h, st)?;
                if ops {
                    for m in &b.msg {
                        grab(st, m, n * h * 4, &mut planes.as_mut().unwrap().msg)?;
                    }
                }
            }
            // the attention inputs
            if l == 0 {
                let g = lw.attn_norm_f32.as_ref().expect("layer 0 keeps its attn_norm as f32");
                // SAFETY: as above
                unsafe { glue::rmsnorm(b.res[p].ptr(), g.ptr(), b.xq.ptr(), n, h, eps, st)? };
            } else {
                let srcs: Vec<&DevBuf> = blocks.iter().map(|&i| &b.res[i]).chain([&b.res[p]]).collect();
                let q = lw.attn_query.as_ref().expect("a query in front of every layer but the first");
                let gam: Vec<&DevBuf> = lw.attn_gammas.iter().collect();
                if !vis.messages {
                    if vis.global {
                        mix(&srcs, None, q, &gam, &mut [&mut b.xq, &mut b.xk, &mut b.xv], n, h, h, h, st)?;
                    } else {
                        mix(&srcs, None, q, &gam, &mut [&mut b.xq], n, h, h, h, st)?;
                    }
                } else {
                    if vis.global {
                        let [d0, d1, d2] = &mut b.dest[..] else { unreachable!("three destinations") };
                        mix_raw(&srcs, None, q, &mut [d0, d1, d2], n, h, h, h, st)?;
                    } else {
                        mix_raw(&srcs, None, q, &mut [&mut b.dest[0]], n, h, h, h, st)?;
                    }
                }
            }
            let distinct = vis.global || vis.messages;
            // the side streams of a window: lane 0 takes the K branch, lane 1 the V branch (and the gate), forked after the mix
            if par {
                fork(st, &vl.s[0], &vl.fork[0])?;
                fork(st, &vl.s[1], &vl.fork[1])?;
                if mutant == Some(Mutant::FailAfterFork) {
                    st.sync()?;
                }
            }
            if vis.messages {
                // the controllers of the q, k and v inputs: independent chains over the same mix, one a lane in a window
                let lp = lw.looped.as_ref().expect("a core layer has its controllers");
                for (j, out) in [&mut b.xq, &mut b.xk, &mut b.xv].into_iter().enumerate() {
                    let (dest, gamma) = if vis.global { (&b.dest[j], &lw.attn_gammas[j]) } else { (&b.dest[0], &lw.attn_gammas[0]) };
                    let (scratch, stream): (&mut CtlScratch, &Stream) = match (par, j) {
                        (true, 1) => (&mut lctl[0], &vl.s[0]),
                        (true, 2) => (&mut lctl[1], &vl.s[1]),
                        _ => (&mut self.ctl, st),
                    };
                    lp.controllers[j].forward(dest, &b.msg[j], gamma, out, None, n, h, scratch, stream)?;
                }
            }
            if par {
                vl.q_ready.record(st)?;
            }
            if vis.messages && ops {
                let pl = planes.as_mut().unwrap();
                for x in [&b.xq, &b.xk, &b.xv] {
                    grab(st, x, n * h * 2, &mut pl.attn_in)?;
                }
            }
            // the projections: q, gate, r (from the q input), k, v, the sink, and a global layer's dynamic conv taps
            let (xk, xv) = if distinct { (&b.xk, &b.xv) } else { (&b.xq, &b.xq) };
            if par {
                // q and r on the rank's stream; k and its taps on lane 0; v and its taps, then the gate and the sink, on lane 1 (each with its own
                // workspace); the lanes join before the prologue reads their outputs
                let (s0, s1) = (&vl.s[0], &vl.s[1]);
                let [ws0, ws1] = &mut lws[..] else { unreachable!("two lane workspaces") };
                exl3_project(&lw.wq, &b.xq, &mut b.qb, n, Exl3Out::Bf16, &mut b.ws, st)?;
                exl3_project(&lw.wk, xk, &mut b.kb, n, Exl3Out::Bf16, ws0, s0)?;
                exl3_project(&lw.wv, xv, &mut b.vb, n, Exl3Out::Bf16, ws1, s1)?;
                if let (Some(dk), Some(dv)) = (&lw.dyn_k, &lw.dyn_v) {
                    linear(xk, h, dk, &mut b.dk, dyn_cols, n, h, dyn_cols, LinOut::Bf16, s0)?;
                    linear(xv, h, dv, &mut b.dv, dyn_cols, n, h, dyn_cols, LinOut::Bf16, s1)?;
                }
                exl3_project(&lw.wr, &b.xq, &mut b.rb, n, Exl3Out::Bf16, &mut b.ws, st)?;
                wait(s1, &vl.q_ready)?;
                exl3_project(&lw.gate, &b.xq, &mut b.gb, n, Exl3Out::Bf16, ws1, s1)?;
                linear(&b.xq, h, &lw.sink, &mut b.sb, nh, n, h, nh, LinOut::Bf16, s1)?;
                for (lane, stream, ev) in [(Lane::K, s0, &vl.join[0]), (Lane::V, s1, &vl.join[1])] {
                    let mut drop_join = false;
                    if let Some(Mutant::SlowLane { lane: l, cycles, drop_join: d }) = mutant {
                        if l == lane {
                            gb_cuda::graph::spin(stream, cycles)?;
                            drop_join = d;
                        }
                    }
                    if !drop_join {
                        join(st, stream, ev)?;
                    }
                }
            } else {
                // q, gate and r share the q input: one rotation pass (the dense pipe; the shipped launches one by one above 128 rows are the A/B switch and
                // the decode window's path, the same bits either way)
                dense_pipe::project_shared(&[&lw.wq, &lw.gate, &lw.wr], &b.xq, &mut [&mut b.qb, &mut b.gb, &mut b.rb], n, &mut b.ws, st)?;
                linear(&b.xq, h, &lw.sink, &mut b.sb, nh, n, h, nh, LinOut::Bf16, st)?;
                if distinct {
                    dense_pipe::project_shared(&[&lw.wk], xk, &mut [&mut b.kb], n, &mut b.ws, st)?;
                    dense_pipe::project_shared(&[&lw.wv], xv, &mut [&mut b.vb], n, &mut b.ws, st)?;
                } else {
                    dense_pipe::project_shared(&[&lw.wk, &lw.wv], &b.xq, &mut [&mut b.kb, &mut b.vb], n, &mut b.ws, st)?;
                }
                if let (Some(dk), Some(dv)) = (&lw.dyn_k, &lw.dyn_v) {
                    linear(xk, h, dk, &mut b.dk, dyn_cols, n, h, dyn_cols, LinOut::Bf16, st)?;
                    linear(xv, h, dv, &mut b.dv, dyn_cols, n, h, dyn_cols, LinOut::Bf16, st)?;
                }
            }
            let proj = Proj {
                q: Mat::dense(&b.qb, qr),
                gate: Mat::dense(&b.gb, qr),
                r: Mat::dense(&b.rb, rw),
                sink: Mat::dense(&b.sb, nh),
                k: Mat::dense(&b.kb, kvd),
                v: Mat::dense(&b.vb, kvd),
                dyn_k: lw.global_taps().then(|| Mat::dense(&b.dk, dyn_cols)),
                dyn_v: lw.global_taps().then(|| Mat::dense(&b.dv, dyn_cols)),
            };
            let kind = if vis.global { LayerKind::Global } else { LayerKind::Local };
            let aw = LayerWeights {
                kind,
                q_scale: &lw.q_scale,
                r_scale: &lw.r_scale,
                rel_proj: &lw.rel_proj,
                k_conv: &lw.k_conv,
                v_conv: &lw.v_conv,
            };
            if window {
                if mutant == Some(Mutant::InvalidateBefore(Launch::Prologue)) {
                    let _ = st.sync();
                }
                vs.prologue(v, &aw, &proj, &self.rows, &self.table, &mut self.ascr, st)?;
            } else {
                {
                    let kv = vs.kv(v, &self.table);
                    attn::prologue(&aw, &proj, &self.rows, vs.conv(v), &kv, &mut self.ascr, &mut b.rec_pf, st)?;
                }
                attn::conv_commit(&self.rows, &b.rec_pf, None, vs.conv_mut(v), st)?;
            }
            vs.attention(v, &proj, &self.rows, &self.table, &mut self.ascr, None, &mut b.ao, qr, st)?;
            if let Some(pl) = planes.as_mut().filter(|_| ops) {
                grab(st, &b.ao, n * qr * 2, &mut pl.attn_core)?;
            }
            vs.ring_write(v, &self.rows, &self.ascr, st)?;
            // the output projection (one bf16 rounding at TP1) and the attention output conv
            dense_pipe::project_shared(&[&lw.wo], &b.ao, &mut [&mut b.branch], n, &mut b.ws, st)?;
            let rec = window.then(|| (&mut self.attn_rec[v], SLOT_WINDOW_ROWS));
            lw.attn_sconv.forward(&b.branch, ConvIn::Bf16, h, &b.desc, &self.attn_state[v], Some((&mut b.aconv, h)), None, rec, n, st)?;
            if !window {
                conv::commit(&b.branch, ConvIn::Bf16, h, &b.cdesc, &mut self.attn_state[v], nseg, h, st)?;
            }
            if let Some(pl) = planes.as_mut().filter(|_| ops) {
                grab(st, &b.aconv, n * h * 2, &mut pl.attn)?;
            }
            if first {
                blocks.push(p);
            }
            // the MoE input
            {
                let last = if first { &b.aconv } else { &b.res[p] };
                let srcs: Vec<&DevBuf> = blocks.iter().map(|&i| &b.res[i]).chain([last]).collect();
                let addend = (!first).then_some(&b.aconv);
                if vis.messages {
                    let lp = lw.looped.as_ref().expect("a core layer has its controllers");
                    mix_raw(&srcs, addend, &lw.mlp_query, &mut [&mut b.dest[0]], n, h, h, h, st)?;
                    lp.controllers[3].forward(&b.dest[0], &b.msg[3], &lw.mlp_norm, &mut b.xm, None, n, h, &mut self.ctl, st)?;
                } else {
                    mix(&srcs, addend, &lw.mlp_query, &[&lw.mlp_norm], &mut [&mut b.xm], n, h, h, h, st)?;
                }
            }
            lw.router.route(&b.xm, n, &mut b.rlogits, &mut b.pick, &mut b.wts, None, st)?;
            if let Some(pl) = planes.as_mut().filter(|_| ops) {
                grab(st, &b.xm, n * h * 2, &mut pl.mlp_in)?;
                grab(st, &b.rlogits, n * self.d.experts * 4, &mut pl.router_logits)?;
                grab(st, &b.pick, n * self.d.topk * 4, &mut pl.router_idx)?;
                grab(st, &b.wts, n * self.d.topk * 4, &mut pl.router_w)?;
            }
            if window {
                if self.overlap && lw.experts.band_count() > 1 {
                    lw.experts.run_softcap_bands_par(
                        &b.xm,
                        n,
                        &b.pick,
                        &b.wts,
                        SoftcapAct::INKLING2,
                        &self.moe_dec,
                        &self.own_dec,
                        &mut self.band_out,
                        &mut b.part,
                        &self.lanes,
                        match mutant {
                            Some(Mutant::SlowLane { lane: Lane::Band(n), cycles, drop_join }) => Some((n, cycles, drop_join)),
                            _ => None,
                        },
                        st,
                    )?;
                } else {
                    lw.experts.run_softcap_bands(
                        &b.xm,
                        n,
                        &b.pick,
                        &b.wts,
                        SoftcapAct::INKLING2,
                        false,
                        &mut self.moe_dec[0],
                        &mut self.own_dec[0],
                        &mut b.part,
                        st,
                    )?;
                }
            } else {
                lw.experts.run_prefill_softcap_bands(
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
            if let Some(pl) = planes.as_mut().filter(|_| ops) {
                grab(st, &b.part, n * h * 4, &mut pl.moe)?;
            }
            // the MoE output conv with its fused residual: the next partial block
            let pn = free_buf(nres, &held(&blocks, p, &prelude, &bank));
            {
                let (pv, pout) = pair(&mut b.res, p, pn);
                let res = Residual { p: (!first).then_some(pv), a: &b.aconv, p_out: pout, ld: h };
                let rec = window.then(|| (&mut self.mlp_rec[v], SLOT_WINDOW_ROWS));
                lw.mlp_sconv.forward(&b.part, ConvIn::F32, h, &b.desc, &self.mlp_state[v], None, Some(res), rec, n, st)?;
            }
            if !window {
                conv::commit(&b.part, ConvIn::F32, h, &b.cdesc, &mut self.mlp_state[v], nseg, h, st)?;
            }
            p = pn;
            if vis.looped && l == core_end - 1 {
                if vis.pass + 1 < passes {
                    if let Some(pl) = planes.as_mut() {
                        grab(st, &b.res[p], n * h * 2, &mut pl.core_out)?;
                    }
                } else {
                    bank = None;
                }
            }
        }
        if let Some(pl) = planes.as_mut() {
            grab(st, &b.res[p], n * h * 2, &mut pl.hidden)?;
        }
        // the final mix and norm
        let srcs: Vec<&DevBuf> = blocks.iter().map(|&i| &b.res[i]).chain([&b.res[p]]).collect();
        mix(&srcs, None, &w.output_query, &[&w.norm], &mut [&mut b.xq], n, h, h, h, st)?;
        if let Some((t, _)) = taps.as_mut() {
            t.copy_2d_from((DRAFT_TAPS - 1) * h * 2, tap_ld, &b.xq, 0, h * 2, h * 2, n, st)?;
        }
        Ok(planes)
    }

    /// The tail's launches: the unembed of rows `0..m` of `b.h_rows` (or of `b.xq` when `from_xq`), the per-block top-k and its merge into
    /// the top `count` of each row. No host wait: a captured window holds them.
    fn vocab_launch(&mut self, m: usize, count: usize, from_xq: bool) -> Result<(), ModelError> {
        let (st, b) = (&self.st, &mut self.b);
        let x = if from_xq { &b.xq } else { &b.h_rows };
        vocab::unembed_exl3(&self.w.unembed, x, &mut b.logits, m, &mut b.ws, st)?;
        if self.mutant == Some(Mutant::InvalidateBefore(Launch::TopK)) {
            let _ = st.sync();
        }
        vocab::topk_split(&b.logits, vocab::EXL3_COLUMNS, vocab::EXL3_COLUMNS, count, m, &mut b.tpart, &mut b.tvals, &mut b.tids, st)?;
        Ok(())
    }

    /// The gathered top `count` of rows `0..m` the tail's launches ([`Inkling2LoopRank::vocab_launch`]) ranked.
    fn vocab_download(&mut self, m: usize, count: usize) -> Result<Candidates, ModelError> {
        self.stage.sync(&self.st)?;
        gb_engine::round_trace::mark("w_synced");
        let mut vals = vec![0f32; m * count];
        let mut ids = vec![0i32; m * count];
        self.b.tvals.download_range(0, &mut vals)?;
        self.b.tids.download_range(0, &mut ids)?;
        Ok(Candidates { rows: m, count, ids, vals })
    }

    /// The gathered top `count` of rows `0..m` of `b.h_rows` (or of `b.xq` when `from_xq`).
    fn vocab_tail(&mut self, m: usize, count: usize, from_xq: bool) -> Result<Candidates, ModelError> {
        self.vocab_launch(m, count, from_xq)?;
        self.vocab_download(m, count)
    }

    /// The soft-capped logits of rows `0..rows` of the step's final-norm output (`b.xq`), the first 200,058 columns of each, in chunks of
    /// the window width.
    fn download_logits(&mut self, rows: usize) -> Result<Vec<f32>, ModelError> {
        let (h, wr, valid) = (self.d.hidden, self.opts.window_rows, self.d.vocab_valid);
        let mut out = Vec::with_capacity(rows * valid);
        let mut at = 0;
        while at < rows {
            let m = wr.min(rows - at);
            self.b.h_rows.copy_from_at(0, &self.b.xq, at * h * 2, m * h * 2, &self.st)?;
            vocab::unembed_exl3(&self.w.unembed, &self.b.h_rows, &mut self.b.logits, m, &mut self.b.ws, &self.st)?;
            self.st.sync()?;
            let mut v = vec![0f32; m * vocab::EXL3_COLUMNS];
            self.b.logits.download_range(0, &mut v)?;
            for r in 0..m {
                out.extend_from_slice(&v[r * vocab::EXL3_COLUMNS..r * vocab::EXL3_COLUMNS + valid]);
            }
            at += m;
        }
        Ok(out)
    }

    /// One prefill chunk; the candidates of batch row `want` when asked. The slots' state advances by every row.
    pub fn prefill_chunk(&mut self, b: &RowBatch, want: Option<usize>) -> Result<Option<Candidates>, ModelError> {
        self.prefill_chunk_mm(b, want, &[])
    }

    /// [`Inkling2LoopRank::prefill_chunk`] of one prompt's chunk whose image rows take `splices` (chunk-relative, every written row an
    /// image placeholder).
    pub fn prefill_chunk_mm(
        &mut self,
        b: &RowBatch,
        want: Option<usize>,
        splices: &[LoopSplice],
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
        self.prepare(b, &segs, false)?;
        let dump_ops = self.dump.as_ref().map(|d| d.ops);
        let planes = self.forward(b.rows, segs.len(), false, dump_ops, splices)?;
        for &(slot, _, n, first) in &segs {
            self.len[slot] = first + n;
        }
        let feed: Vec<CommitSeg> =
            segs.iter().map(|&(slot, row0, rows, pos0)| CommitSeg { slot, pos0, rows, tap_row0: row0 }).collect();
        self.feed_drafter(&feed)?;
        if let Some(pl) = planes {
            self.write_dump(b, &segs, pl)?;
        }
        match want {
            None => {
                self.stage.sync(&self.st)?;
                Ok(None)
            }
            Some(r) => {
                let row = self.d.hidden * 2;
                self.b.h_rows.copy_from_at(0, &self.b.xq, r * row, row, &self.st)?;
                Ok(Some(self.vocab_tail(1, MAX_CANDIDATES, false)?))
            }
        }
    }

    /// A window's launches (the forward, and with `count > 0` the tail): what a graph holds and what the eager arm runs.
    fn window_body(&mut self, n: usize, nseg: usize, count: usize) -> Result<(), ModelError> {
        self.forward(n, nseg, true, None, &[])?;
        if count > 0 {
            self.vocab_launch(n, count, true)?;
        }
        Ok(())
    }

    /// The window's launches after `prepare`, through the graph cache ([`super::graphs`]): replay the shape's graph, capture it on the
    /// second sighting, or run the same launches eagerly. A capture that fails for a non-sticky reason is logged and counted, marks the
    /// shape eager for the rest of the process, and the window runs eagerly; a sticky device error is returned by name.
    fn run_window(&mut self, n: usize, nseg: usize, count: usize) -> Result<(), ModelError> {
        if !self.graphs.on || self.graph_cap.is_none() {
            self.graphs.stats.eager_windows += 1;
            return self.window_body(n, nseg, count);
        }
        let (blocks, need) = self.rows.bounds();
        let key = LoopGraphKey { rows: n, blocks, chunks: graphs::chunk_bucket(need, self.chunk_cap), count };
        match self.graphs.decide(key) {
            Decision::Replay => {
                self.graphs.stats.replays += 1;
                self.launch_graph(key)
            }
            Decision::Warmup | Decision::Eager => {
                self.graphs.stats.eager_windows += 1;
                self.window_body(n, nseg, count)
            }
            Decision::Capture => {
                if self.graphs.ready_len() >= GRAPH_LIMIT {
                    // a graph still executing must not be destroyed
                    self.st.sync()?;
                    self.graphs.demote_oldest();
                }
                let t = Instant::now();
                match self.capture_window(key, n, nseg, count) {
                    Ok(g) => {
                        self.graphs.stats.captures += 1;
                        self.graphs.stats.capture_ms += t.elapsed().as_secs_f64() * 1e3;
                        self.graph_nodes = g.nodes();
                        eprintln!(
                            "rexl3 event=inkling2_loop_graph_captured rows={} blocks={} chunks={} count={} nodes={} capture_ms={:.1}",
                            key.rows,
                            key.blocks,
                            key.chunks,
                            key.count,
                            g.nodes(),
                            t.elapsed().as_secs_f64() * 1e3
                        );
                        super::bootmem::stage("graph_captured");
                        self.graphs.mark_ready(key, g);
                        self.launch_graph(key)
                    }
                    Err(e) => {
                        if let Some(fatal) = e.fatal() {
                            return Err(ModelError::Cuda(fatal.clone()));
                        }
                        let why = match e {
                            CaptureError::Refused(c) => format!("the runtime refused the capture: {c}"),
                            CaptureError::Closure(m) => {
                                if graphs::closure_is_fatal(&m) {
                                    return Err(m);
                                }
                                format!("a launch failed while capturing: {m}")
                            }
                        };
                        eprintln!(
                            "rexl3 level=warn event=inkling2_loop_graph_capture_failed rows={} blocks={} chunks={} count={} {why} (this window shape runs eagerly)",
                            key.rows, key.blocks, key.chunks, key.count
                        );
                        self.graphs.stats.capture_failures += 1;
                        self.graphs.stats.last_failure = Some(why);
                        self.graphs.mark_failed(key);
                        self.graphs.stats.eager_windows += 1;
                        self.window_body(n, nseg, count)
                    }
                }
            }
        }
    }

    fn launch_graph(&mut self, key: LoopGraphKey) -> Result<(), ModelError> {
        let Self { graphs, st, .. } = self;
        match graphs.slots.get(&key) {
            Some(Slot::Ready(g, _)) => g.launch(st).map_err(ModelError::from),
            _ => unreachable!("the cache said Replay for a shape without a graph"),
        }
    }

    /// Captures a window's launches on the capture stream (the rank's own stream trades places with it for the capture; nothing runs), with
    /// the launch bounds raised to the key's bucket. On `Err` nothing was captured and nothing is left behind.
    fn capture_window(&mut self, key: LoopGraphKey, n: usize, nseg: usize, count: usize) -> Result<Graph, CaptureError<ModelError>> {
        let Some(mut cap) = self.graph_cap.take() else {
            return Err(CaptureError::Refused(CudaError(-1)));
        };
        std::mem::swap(&mut self.st, &mut cap);
        self.rows.set_bounds(key.blocks, key.chunks);
        let out = match Graph::begin(&self.st) {
            Ok(c) => {
                let sync = self.capture_sync_mutant;
                let ran = (|| {
                    if sync {
                        self.st.sync()?;
                    }
                    self.window_body(n, nseg, count)
                })();
                c.finish(ran)
            }
            Err(e) => Err(CaptureError::Refused(e)),
        };
        std::mem::swap(&mut self.st, &mut cap);
        self.graph_cap = Some(cap);
        out
    }

    /// Switches the window graphs on or off for the windows that follow (the same launches either way; the bit tests run both).
    pub fn set_graphs(&mut self, on: bool) {
        self.graphs.on = on && self.graph_cap.is_some();
    }

    /// Test only: makes every capture include a host synchronisation, which the runtime refuses (the shape then runs eagerly, counted).
    pub fn set_capture_sync_mutant(&mut self, on: bool) {
        self.capture_sync_mutant = on;
    }

    /// Switches the side-stream overlap of independent chains on or off for the windows that follow (the same bits either way).
    ///
    /// A captured graph holds the structure it was captured with (side streams or none), so a change drains the stream and forgets every
    /// graph: the next sighting of a shape captures it again under the new setting.
    pub fn set_overlap(&mut self, on: bool) {
        if self.overlap != on {
            self.overlap = on;
            if let Err(e) = self.st.sync() {
                self.error.get_or_insert(e.into());
            }
            self.graphs.clear();
        }
    }

    /// Test hook: the next [`Inkling2LoopRank::apply_pending`] with something to commit fails with a retryable CUDA code after the drafter was
    /// fed.
    pub fn inject_commit_failure(&mut self) {
        self.fail_commit = true;
    }

    /// Test hook ([`Mutant`]): a deliberate bug of the overlap, so the tests can show they notice it. Never set in serving.
    pub fn set_mutant(&mut self, m: Option<Mutant>) {
        self.mutant = m;
    }

    pub fn graphs_on(&self) -> bool {
        self.graphs.on
    }

    pub fn graph_stats(&self) -> WindowGraphStats {
        self.graphs.stats.clone()
    }

    /// Forgets every captured graph (a test of the capture path; the stream is drained first).
    pub fn clear_graphs(&mut self) -> Result<(), ModelError> {
        self.st.sync()?;
        self.graphs.clear();
        self.draft_graphs.clear();
        Ok(())
    }

    /// A window: candidates for every row; the conv states wait for `commit`.
    pub fn window_candidates(&mut self, b: &RowBatch, count: usize) -> Result<Candidates, ModelError> {
        self.apply_pending()?;
        // the first window of a slot closes its prompt: `len` is the prompt's count here, and that is where its own text starts
        for &(slot, _, _, _) in &self.segments(b, true)? {
            if slot < self.prompted.len() && !self.prompted[slot] {
                self.prompt_len[slot] = self.len[slot];
                self.prompted[slot] = true;
            }
        }
        if count == 0 || count > MAX_CANDIDATES {
            return Err(ModelError::Request(format!("candidate count must be 1..={MAX_CANDIDATES}, got {count}")));
        }
        let segs = self.segments(b, true)?;
        let t0 = Instant::now();
        self.prepare(b, &segs, true)?;
        let t1 = Instant::now();
        gb_engine::round_trace::mark("w_prepared");
        self.run_window(b.rows, segs.len(), count)?;
        gb_engine::round_trace::mark("w_launched");
        let t2 = Instant::now();
        let c = self.vocab_download(b.rows, count)?;
        if let Some(t) = self.timing.as_mut() {
            if let Some(line) = t.record(t1 - t0, t2 - t1, t2.elapsed(), b.rows, self.graph_nodes, self.graphs.stats.replays) {
                eprintln!("{line}");
            }
        }
        self.pending = Some(Pending { keep: vec![None; segs.len()], segs });
        Ok(c)
    }

    /// A window's soft-capped logits `[rows, 200058]` (diagnostics and the equality gates: what `window_candidates` ranks).
    pub fn window_logits(&mut self, b: &RowBatch) -> Result<Vec<f32>, ModelError> {
        self.apply_pending()?;
        let segs = self.segments(b, true)?;
        self.prepare(b, &segs, true)?;
        self.run_window(b.rows, segs.len(), 0)?;
        let logits = self.download_logits(b.rows)?;
        self.pending = Some(Pending { keep: vec![None; segs.len()], segs });
        Ok(logits)
    }

    /// The chunk's dump: the planes the forward collected, the final-norm output and the logits, as one safetensors file.
    fn write_dump(&mut self, b: &RowBatch, segs: &[Seg], pl: Planes) -> Result<(), ModelError> {
        let (n, h) = (b.rows, self.d.hidden);
        let (v, e, k) = (self.d.visits, self.d.experts, self.d.topk);
        let io = |e: std::io::Error| ModelError::Config(format!("{DUMP_ENV}: {e}"));
        let mut hfin = Vec::new();
        grab(&self.st, &self.b.xq, n * h * 2, &mut hfin)?;
        let logits = self.download_logits(n)?;
        let logits: Vec<u8> = logits.iter().flat_map(|x| x.to_le_bytes()).collect();
        let d = self.dump.as_mut().expect("dumping");
        let ops = d.ops;
        let stem = d.dir.join(format!("prefill{:05}", d.chunk));
        d.chunk += 1;
        let (passes, ncore) = (self.cfg.loop_cfg.passes, self.cfg.loop_cfg.core_layers());
        let mut planes: Vec<(&str, &str, Vec<usize>, &[u8])> = vec![
            ("hidden", "BF16", vec![v + 1, n, h], &pl.hidden[..]),
            ("core_out", "BF16", vec![passes - 1, n, h], &pl.core_out[..]),
            ("h_final", "BF16", vec![n, h], &hfin[..]),
            ("logits", "F32", vec![n, self.d.vocab_valid], &logits[..]),
        ];
        if ops {
            planes.extend([
                ("attn_core", "BF16", vec![v, n, self.d.q_width], &pl.attn_core[..]),
                ("attn", "BF16", vec![v, n, h], &pl.attn[..]),
                ("mlp_in", "BF16", vec![v, n, h], &pl.mlp_in[..]),
                ("router_logits", "F32", vec![v, n, e], &pl.router_logits[..]),
                ("router_idx", "I32", vec![v, n, k], &pl.router_idx[..]),
                ("router_w", "F32", vec![v, n, k], &pl.router_w[..]),
                ("moe", "F32", vec![v, n, h], &pl.moe[..]),
                ("msg", "F32", vec![(passes - 1) * ncore, 4, n, h], &pl.msg[..]),
                ("attn_in", "BF16", vec![(passes - 1) * ncore, 3, n, h], &pl.attn_in[..]),
            ]);
        }
        write_safetensors(&stem.with_extension("safetensors"), &planes).map_err(io)?;
        let meta = serde_json::json!({
            "slot": segs[0].0,
            "first": segs[0].3,
            "rows": n,
            "segments": segs.len(),
            "tokens": b.ids,
            "ops": ops,
        });
        std::fs::write(stem.with_extension("json"), meta.to_string()).map_err(io)?;
        Ok(())
    }
}

/// The block drafter (plan step 4.6): its attachment, the commit of the rows the target kept, and the proposals.
impl Inkling2LoopRank {
    /// Uploads the drafter (its weights folded into the target's EXL3 unembed), allocates its state and scratch for this rank's slots and
    /// pages and the taps buffer, and turns the tap writes of the forward on. Returns the device bytes the drafter holds: its weights, then
    /// its state and scratch and the taps buffer. Once per rank; `max_reqs` is the most proposals one call takes (at most the slots).
    pub fn attach_drafter(&mut self, host: &MiniHostDrafter, max_reqs: usize) -> Result<(u64, u64), ModelError> {
        if self.draft.as_ref().is_some_and(|d| d.dspark.is_some()) {
            return Err(ModelError::Config("inkling2_loop: the drafter is attached twice".into()));
        }
        let (h, visits) = (self.d.hidden, self.d.visits);
        let ids = &self.cfg.mtp.target_layer_ids;
        let (last, visit_taps) = ids.split_last().ok_or_else(|| ModelError::Config("inkling2_loop: the drafter taps nothing".into()))?;
        if *last != visits || visit_taps.len() + 1 != DRAFT_TAPS || visit_taps.iter().any(|&t| t >= visits) {
            return Err(ModelError::Config(format!(
                "inkling2_loop: the drafter is built for {DRAFT_TAPS} taps ending at the final norm (visit {visits}), the config names {ids:?}"
            )));
        }
        let mut tap_of = vec![None; visits];
        for (k, &v) in visit_taps.iter().enumerate() {
            tap_of[v] = Some(k);
        }
        let w = MiniDraftWeights::upload(host, &self.w.unembed, &self.st)
            .map_err(|e| ModelError::Config(format!("inkling2_loop drafter upload: {e}")))?;
        self.st.sync()?;
        let weight_bytes = w.bytes();
        // `embed_norm` as the bf16 the drafter's anchor row reads: the f32 copy is its widening, so the narrowing is exact
        let mut f = vec![0f32; h];
        self.w.embed_norm_f32.download(&mut f)?;
        let bits: Vec<u16> = f.iter().map(|x| (x.to_bits() >> 16) as u16).collect();
        let embed_norm = DevBuf::from_slice(&bits)?;
        let slots = self.opts.slots;
        let max_reqs = max_reqs.clamp(1, slots);
        let o = DrafterOptions { slots, pages: self.opts.kv_pages, max_reqs, max_context: self.opts.max_context, plane: PlaneFmt::Int8 };
        let d = MiniDrafter::new(w, o).map_err(|e| ModelError::Config(format!("inkling2_loop drafter: {e}")))?;
        let rows = self.opts.prefill_rows.max(self.opts.window_rows);
        let taps = DevBuf::zeroed(rows * DRAFT_TAP_ROW * 2)?;
        let state_bytes = d.bytes() + taps.bytes() as u64;
        // the trained draft may be attached already (`SPEC=auto` with a draft directory): it keeps its slot and SHARES these taps, so
        // the attach replaces nothing (writing a fresh RankDraft here silently dropped it, and every pick then read `dspark`)
        match self.draft.as_mut() {
            Some(dr) => {
                if dr.tap_of != tap_of {
                    return Err(ModelError::Config("inkling2_loop: the two drafters read different taps".into()));
                }
                dr.dspark = Some(DsparkDraft { d, embed_norm, max_reqs });
                self.buffer_bytes += state_bytes;
                Ok((weight_bytes, state_bytes))
            }
            None => {
                self.draft = Some(RankDraft { dspark: Some(DsparkDraft { d, embed_norm, max_reqs }), dflash2: None, taps, tap_of });
                self.buffer_bytes += state_bytes;
                Ok((weight_bytes, state_bytes))
            }
        }
    }

    /// Attach the trained DFlash2 draft (`--spec dflash2`, its pack loaded from `--draft DIR`) over the same taps the block drafter reads:
    /// the tap buffer and the visit map are the ones [`Inkling2LoopRank::attach_drafter`] builds, so the forward's tap writes and every
    /// absorb/commit path are shared and this only swaps which drafter proposes. `draft` carries the target's `embed_norm` (f32) and its
    /// eps, because the block's noise embedding is the target's OWN embedding module: `rmsnorm(embed_row, embed_norm)` (the reference
    /// draft was trained against it, and the raw table gives 0.03 acceptance at position 1 where the normalised one gives 0.65, measured).
    pub fn attach_dflash(&mut self, mut draft: Draft) -> Result<(u64, u64), ModelError> {
        if self.draft.as_ref().is_some_and(|d| d.dflash2.is_some()) {
            return Err(ModelError::Config("inkling2_loop: the drafter is attached twice".into()));
        }
        let visits = self.d.visits;
        let ids = self.cfg.mtp.target_layer_ids.clone();
        let (last, visit_taps) = ids.split_last().ok_or_else(|| ModelError::Config("inkling2_loop: the drafter taps nothing".into()))?;
        if *last != visits || visit_taps.len() + 1 != DRAFT_TAPS {
            return Err(ModelError::Config(format!(
                "inkling2_loop: the DFlash2 draft takes {DRAFT_TAPS} taps ending at the final norm (visit {visits}), the config names {ids:?}"
            )));
        }
        let mut tap_of = vec![None; visits];
        for (k, &v) in visit_taps.iter().enumerate() {
            tap_of[v] = Some(k);
        }
        let weight_bytes = draft.weight_bytes();
        // the target's own `embed_norm` gamma, f32 as its embedding module reads it, copied for the draft
        let mut f = vec![0f32; self.d.hidden];
        self.w.embed_norm_f32.download(&mut f)?;
        let gamma = DevBuf::from_slice(&f)?;
        draft.set_embed_norm(gamma, self.cfg.rms_norm_eps);
        let slots = self.opts.slots;
        let end = vec![0usize; slots];
        // the other drafter may be attached already: then the tap buffer and the visit map are its (both read the same rows)
        let state_bytes = match self.draft.as_mut() {
            Some(dr) => {
                if dr.tap_of != tap_of {
                    return Err(ModelError::Config("inkling2_loop: the two drafters read different taps".into()));
                }
                dr.dflash2 = Some(DflashDraft { d: draft, end });
                0
            }
            None => {
                let rows = self.opts.prefill_rows.max(self.opts.window_rows);
                let taps = DevBuf::zeroed(rows * DRAFT_TAP_ROW * 2)?;
                let bytes = taps.bytes() as u64;
                self.draft = Some(RankDraft { dspark: None, dflash2: Some(DflashDraft { d: draft, end }), taps, tap_of });
                bytes
            }
        };
        self.buffer_bytes += state_bytes;
        Ok((weight_bytes, state_bytes))
    }

    /// Whether this rank runs a block drafter (the pack's own, or the trained DFlash2 draft).
    pub fn has_drafter(&self) -> bool {
        self.draft.is_some()
    }

    /// Whether the pack's own block drafter is attached.
    pub fn has_dspark(&self) -> bool {
        self.draft.as_ref().is_some_and(|d| d.dspark.is_some())
    }

    /// Whether the trained DFlash2 draft is attached.
    pub fn has_dflash(&self) -> bool {
        self.draft.as_ref().is_some_and(|d| d.dflash2.is_some())
    }

    /// The target's embedding normalisation (f32 gamma, `embed_norm.weight`), which the DFlash2 draft's noise rows go through.
    pub fn embed_norm_gamma(&self) -> &DevBuf {
        &self.w.embed_norm_f32
    }

    /// Commits rows of the last step to the drafter (their taps are in the taps buffer). A slot whose drafter context does not reach the
    /// rows (it was reset after a refusal) is skipped: it drafts again at its next sequence. A commit the drafter refuses costs that slot
    /// its drafts the same way, never a reply (said once, here). A device error is the rank's.
    fn feed_drafter(&mut self, segs: &[CommitSeg]) -> Result<(), ModelError> {
        let Some(dr) = self.draft.as_mut() else { return Ok(()) };
        // both drafters read the same taps: each context is fed whatever the round's streams did, whether or not that drafter proposed
        let segs: Vec<CommitSeg> = segs
            .iter()
            .filter(|g| {
                g.rows > 0
                    && dr.dspark.as_ref().is_none_or(|s| s.d.kv.book(g.slot).len >= g.pos0)
                    && dr.dflash2.as_ref().is_none_or(|f| f.end[g.slot] >= g.pos0)
            })
            .copied()
            .collect();
        if segs.is_empty() {
            return Ok(());
        }
        if let Some(s) = dr.dspark.as_mut() {
            match s.d.commit(&segs, &dr.taps, DRAFT_TAP_ROW, &self.table, &self.st) {
                Ok(()) => {}
                Err(DraftError::Cuda(e)) => return Err(ModelError::Cuda(e)),
                Err(DraftError::Refused(why)) => {
                    for g in &segs {
                        s.d.reset_slot(g.slot);
                    }
                    eprintln!(
                        "rexl3 level=warn event=inkling2_loop_drafter_commit_refused segs={segs:?} reason=\"{why}\" (these slots draft \
                         again at their next sequence)"
                    );
                }
            }
        }
        // the DFlash2 draft absorbs the committed rows into its context ring: the rows' taps are still in the buffer (the next step
        // overwrites them), and every row's context K/V depends on its own tap row only, so the piece size changes no bit
        if let Some(f) = dr.dflash2.as_mut() {
            let piece = f.d.max_ctx_rows().min(DFLASH2_ABSORB_PIECE);
            for g in &segs {
                if f.end[g.slot] != g.pos0 {
                    f.end[g.slot] = g.pos0;
                }
                let mut at = 0;
                while at < g.rows {
                    let n = (g.rows - at).min(piece);
                    f.d.absorb(&dr.taps, g.tap_row0 + at, n, g.slot, g.pos0 + at, &self.st)?;
                    at += n;
                }
                f.end[g.slot] = g.pos0 + g.rows;
            }
        }
        Ok(())
    }

    /// Why `slot` cannot draft a block now whose anchor is at `pos` (None: it can): the drafter's context must end exactly there and hold
    /// what the block reads. Applies the commits of the last window first.
    pub fn draft_refusal(&mut self, slot: usize, pos: usize) -> Result<Option<String>, ModelError> {
        self.apply_pending()?;
        let Some(dr) = self.draft.as_ref() else { return Ok(Some("this rank runs no drafter".into())) };
        if slot >= self.opts.slots || !self.live[slot] {
            return Ok(Some(format!("slot {slot} is not live")));
        }
        let len = dr.len_of(Pick::Dspark, slot).or_else(|| dr.len_of(Pick::Dflash2, slot)).unwrap_or(0);
        if len != pos {
            return Ok(Some(format!("the drafter's context of slot {slot} ends at {len}, the anchor is at {pos}")));
        }
        let Some(dr) = self.draft.as_mut() else { return Ok(Some("this rank runs no drafter".into())) };
        Ok(dr.refuse_of(Pick::Dspark, slot))
    }

    /// Seven greedy drafts for each `(slot, anchor, position)` whose drafter context ends at its anchor ([`Inkling2LoopRank::draft_refusal`]);
    /// `None` for a request the drafter cannot serve now (its context is behind, or it was refused). One call for up to `max_reqs` of them.
    pub fn propose(&mut self, reqs: &[(usize, u32, usize)]) -> Result<Vec<Option<[u32; DRAFTS]>>, ModelError> {
        // one drafter attached: it proposes for every stream
        let pick = match self.draft.as_ref() {
            Some(dr) if dr.dflash2.is_some() && dr.dspark.is_none() => Pick::Dflash2,
            _ => Pick::Dspark,
        };
        self.propose_picked(reqs, &vec![pick; reqs.len()])
    }

    /// [`Inkling2LoopRank::propose`] with a drafter per stream (`SPEC=auto --draft DIR`): each ask goes to the drafter its `pick` names, and
    /// a drafter is asked only for the streams it was picked for (one proposal call a drafter, never both for the same stream). A drafter
    /// whose context of that slot is not at the anchor, or that refuses the slot, answers `None` for it.
    pub fn propose_picked(
        &mut self,
        reqs: &[(usize, u32, usize)],
        picks: &[Pick],
    ) -> Result<Vec<Option<[u32; DRAFTS]>>, ModelError> {
        if picks.len() != reqs.len() {
            // no per-stream picks (a rank with one drafter): that drafter serves every stream
            let pick = match self.draft.as_ref() {
                Some(dr) if dr.dflash2.is_some() && dr.dspark.is_none() => Pick::Dflash2,
                _ => Pick::Dspark,
            };
            return self.propose_picked(reqs, &vec![pick; reqs.len()]);
        }
        self.apply_pending()?;
        self.upload_table()?;
        let mut out: Vec<Option<[u32; DRAFTS]>> = vec![None; reqs.len()];
        let slots = self.opts.slots;
        let live = &self.live;
        if self.draft.is_none() {
            return Err(ModelError::Request("this rank runs no drafter".into()));
        }
        let dflash_asks: Vec<(usize, usize, u32, usize)> = reqs
            .iter()
            .enumerate()
            .filter(|&(i, &(slot, _, pos))| {
                picks.get(i) == Some(&Pick::Dflash2)
                    && slot < slots
                    && live[slot]
                    && self.draft.as_ref().is_some_and(|dr| dr.len_of(Pick::Dflash2, slot) == Some(pos))
            })
            .map(|(i, &(slot, anchor, pos))| (i, slot, anchor, pos))
            .collect();
        if !dflash_asks.is_empty() {
            let embed = &self.w.embed;
            let head = &self.w.unembed;
            let vocab = self.cfg.vocab;
            let greedy = gb_sampling::Sampling { temperature: 0.0, ..gb_sampling::Sampling::default() };
            let drq: Vec<DraftReq> = dflash_asks
                .iter()
                .map(|&(_, slot, anchor, pos)| DraftReq { anchor, slot, p: pos, sampling: &greedy, want: DRAFTS, coverage: 1.0 })
                .collect();
            let f = self.draft.as_mut().and_then(|dr| dr.dflash2.as_mut()).ok_or_else(|| {
                ModelError::Request("a stream asked for the DFlash2 draft, which is not attached".into())
            })?;
            let per = f.d.max_seqs;
            for (chunk_i, chunk) in drq.chunks(per).enumerate() {
                let picked = f.d.propose_batch(embed, head, vocab, chunk, &self.st)?;
                for (j, tokens) in picked.into_iter().enumerate() {
                    let i = dflash_asks[chunk_i * per + j].0;
                    let mut v = [0u32; DRAFTS];
                    for (k, t) in tokens.iter().take(DRAFTS).enumerate() {
                        v[k] = *t;
                    }
                    out[i] = Some(v);
                }
            }
        }
        if picks.iter().any(|&p| p == Pick::Dspark) {
            let Some(dr) = self.draft.as_mut() else { return Ok(out) };
            if dr.dspark.is_some() {
                let asks: Vec<(usize, ProposeReq)> = reqs
                    .iter()
                    .enumerate()
                    .filter(|&(i, &(slot, _, pos))| {
                        picks.get(i) == Some(&Pick::Dspark)
                            && slot < slots
                            && live[slot]
                            && dr.len_of(Pick::Dspark, slot) == Some(pos)
                            && dr.refuse_of(Pick::Dspark, slot).is_none()
                    })
                    .map(|(i, &(slot, anchor, _))| (i, ProposeReq { slot, anchor }))
                    .collect();
                let max_reqs = dr.max_reqs();
                for part in asks.chunks(max_reqs) {
                    let pr: Vec<ProposeReq> = part.iter().map(|x| x.1).collect();
                    let b = self.start_proposal(&pr)?;
                    let tokens = self.finish_proposal(b)?;
                    for ((i, _), tokens) in part.iter().zip(tokens) {
                        out[*i] = Some(tokens);
                    }
                }
            }
        }
        Ok(out)
    }

    /// Stages the proposal for `pr` (the drafter's checks and its three uploads) and puts its launches on the stream: the count's graph when
    /// there is one (captured on the second sighting), else the launches themselves. No wait. Returns the request count to finish with.
    fn start_proposal(&mut self, pr: &[ProposeReq]) -> Result<usize, ModelError> {
        let Self { draft, draft_graphs, graphs, graph_cap, st, table, w, .. } = self;
        let dr = draft.as_mut().ok_or_else(|| ModelError::Request("this rank runs no drafter".into()))?;
        let Some(sd) = dr.dspark.as_mut() else {
            return Err(ModelError::Request("the DFlash2 draft proposes without the block drafter's staged graphs".into()));
        };
        let (drd, embed_norm) = (&mut sd.d, &sd.embed_norm);
        let on = graphs.on && draft_graphs.on;
        let t = MiniTargetTables { embed: &w.embed, embed_norm, unembed: &w.unembed };
        let b = drd.stage_proposal(pr, None, &t, st).map_err(draft_err)?;
        // the launches of the proposal: replay the count's graph, capture it on its second sighting, or run them eagerly
        let decision = if on && graph_cap.is_some() { draft_graphs.decide(b) } else { Decision::Eager };
        match decision {
            Decision::Replay => {
                draft_graphs.stats.replays += 1;
                match draft_graphs.slots.get(&b) {
                    Some(Slot::Ready(g, _)) => g.launch(st).map_err(ModelError::from)?,
                    _ => unreachable!("the cache said Replay for a count without a graph"),
                }
            }
            Decision::Capture => {
                let captured: Result<Graph, CaptureError<ModelError>> = match graph_cap.as_ref() {
                    Some(cap) => match Graph::begin(cap) {
                        Ok(c) => {
                            let ran = drd.enqueue_proposal(b, &t, table, false, cap).map_err(draft_err);
                            c.finish(ran)
                        }
                        Err(e) => Err(CaptureError::Refused(e)),
                    },
                    None => Err(CaptureError::Refused(CudaError(-1))),
                };
                match captured {
                    Ok(g) => {
                        draft_graphs.stats.captures += 1;
                        draft_graphs.mark_ready(b, g);
                        match draft_graphs.slots.get(&b) {
                            Some(Slot::Ready(g, _)) => g.launch(st).map_err(ModelError::from)?,
                            _ => unreachable!("just marked ready"),
                        }
                    }
                    Err(e) => {
                        if let Some(fatal) = e.fatal() {
                            return Err(ModelError::Cuda(fatal.clone()));
                        }
                        if let CaptureError::Closure(m) = e {
                            if graphs::closure_is_fatal(&m) {
                                return Err(m);
                            }
                        }
                        draft_graphs.stats.capture_failures += 1;
                        draft_graphs.mark_failed(b);
                        drd.enqueue_proposal(b, &t, table, false, st).map_err(draft_err)?;
                    }
                }
            }
            Decision::Warmup | Decision::Eager => {
                drd.enqueue_proposal(b, &t, table, false, st).map_err(draft_err)?;
            }
        }
        Ok(b)
    }

    /// The drafted tokens of the proposal [`Inkling2LoopRank::start_proposal`] started: waits for the stream.
    fn finish_proposal(&mut self, b: usize) -> Result<Vec<[u32; DRAFTS]>, ModelError> {
        let dr = self.draft.as_mut().ok_or_else(|| ModelError::Request("this rank runs no drafter".into()))?;
        match dr.dspark.as_mut() {
            Some(sd) => sd.d.finish_proposal(b, false, &self.st).map_err(draft_err),
            None => Err(ModelError::Request("the DFlash2 draft proposes synchronously (no staged proposal)".into())),
        }
    }

    /// A drafted round as one chain on the stream: the commits of the last window, the proposal for `asks`, the window `b` (its draft rows
    /// copied from the proposal's buffer on the device) and one wait for both. Each ask is `(slot, anchor, anchor position, drafts wanted)`;
    /// `b` holds a placeholder token in every draft row. The launches, their order on the stream and every byte they read are those of
    /// [`Inkling2LoopRank::propose`] followed by [`Inkling2LoopRank::window_candidates`]; only the host's wait between the two is gone, so the
    /// window starts the moment the proposal ends. `Ok(None)` (nothing launched, the last window's commits applied): the drafter cannot
    /// serve every ask now.
    pub fn chain_round(
        &mut self,
        asks: &[(usize, u32, usize, usize)],
        b: &RowBatch,
        count: usize,
    ) -> Result<Option<(Vec<Vec<u32>>, Candidates)>, ModelError> {
        if asks.is_empty() || count == 0 || count > MAX_CANDIDATES {
            return Ok(None);
        }
        self.apply_pending()?;
        self.upload_table()?;
        {
            let (slots, live) = (self.opts.slots, &self.live);
            let Some(dr) = self.draft.as_ref() else { return Ok(None) };
            // the DFlash2 draft's proposal waits on the host (its picks are read back to build the window), so a chained round would
            // reorder nothing: the engine's own propose-then-window path is what it runs (and with both drafters attached a round may
            // mix them per stream, which the one-proposal chain does not express)
            if dr.dflash2.is_some() || dr.dspark.is_none() {
                return Ok(None);
            }
            if asks.len() > dr.max_reqs() {
                return Ok(None);
            }
            for &(slot, _, pos, k) in asks {
                if k == 0 || k > DRAFTS || slot >= slots || !live[slot] || dr.len_of(Pick::Dspark, slot) != Some(pos) {
                    return Ok(None);
                }
            }
        }
        let segs = self.segments(b, true)?;
        let reqs: Vec<ProposeReq> = asks.iter().map(|&(slot, anchor, _, _)| ProposeReq { slot, anchor }).collect();
        let nb = self.start_proposal(&reqs)?;
        gb_engine::round_trace::mark("k_proposed");
        self.prepare(b, &segs, true)?;
        gb_engine::round_trace::mark("k_prepared");
        {
            let dr = self.draft.as_ref().ok_or_else(|| ModelError::Request("this rank runs no drafter".into()))?;
            for (i, &(slot, _, _, k)) in asks.iter().enumerate() {
                let row0 = segs.iter().find(|s| s.0 == slot).map(|s| s.1).ok_or_else(|| ModelError::Request(format!("slot {slot} is not in the window")))?;
                // ids[row0 + 1 + j] = drafts[i][1 + j], j < k (i32 each; the block of a request is `DRAFTS + 1` ids)
                let Some(sd) = dr.dspark.as_ref() else { return Ok(None) };
                self.b.ids.copy_from_at((row0 + 1) * 4, sd.d.drafts_buf(), (i * (DRAFTS + 1) + 1) * 4, k * 4, &self.st)?;
            }
        }
        self.run_window(b.rows, segs.len(), count)?;
        gb_engine::round_trace::mark("k_launched");
        let blocks = self.finish_proposal(nb)?;
        gb_engine::round_trace::mark("k_synced");
        let c = self.vocab_download(b.rows, count)?;
        self.pending = Some(Pending { keep: vec![None; segs.len()], segs });
        let drafts = asks.iter().zip(blocks).map(|(&(_, _, _, k), blk)| blk[..k].to_vec()).collect();
        Ok(Some((drafts, c)))
    }

    /// The taps of the last step's first `rows` rows, `[rows][4][2304]` bf16 (tests: what the forward wrote for the drafter).
    pub fn read_taps(&mut self, rows: usize) -> Result<Vec<u16>, ModelError> {
        self.st.sync()?;
        let dr = self.draft.as_ref().ok_or_else(|| ModelError::Request("this rank runs no drafter".into()))?;
        let mut out = vec![0u16; rows * DRAFT_TAP_ROW];
        dr.taps.download_range(0, &mut out)?;
        Ok(out)
    }

    /// The drafter's committed length of `slot` (None without a drafter).
    pub fn draft_len(&self, slot: usize) -> Option<usize> {
        self.draft
            .as_ref()
            .map(|d| d.len_of(Pick::Dspark, slot).or_else(|| d.len_of(Pick::Dflash2, slot)).unwrap_or(0))
    }

    /// Host buffers the drafter's staging holds for copies that may still be queued (tests: none after a [`Inkling2LoopRank::flush`]).
    pub fn draft_staged(&self) -> Option<usize> {
        self.draft.as_ref().and_then(|d| d.dspark.as_ref()).map(|s| s.d.staged())
    }

    /// Host buffers the rank's own staging holds (tests: none after a [`Inkling2LoopRank::flush`]).
    pub fn staged(&self) -> usize {
        self.stage.queued()
    }

    /// The drafter itself (tests: its state against a reference).
    pub fn drafter(&self) -> Option<&MiniDrafter> {
        self.draft.as_ref().and_then(|d| d.dspark.as_ref()).map(|s| &s.d)
    }

    /// The rank's DFlash2 draft (tests: its context and its proposals).
    pub fn dflash(&self) -> Option<&Draft> {
        self.draft.as_ref().and_then(|d| d.dflash2.as_ref()).map(|f| &f.d)
    }
}

impl device::DevLayer {
    /// Whether the layer's K/V convs are dynamic (it holds the tap projections).
    fn global_taps(&self) -> bool {
        self.dyn_k.is_some()
    }
}

/// The pack's bind for a rank: the inventory scan, the bind and the load, as the engine's build runs them.
pub fn load_pack(
    cfg: &Inkling2LoopConfig,
    dir: &std::path::Path,
) -> Result<DevWeights, ModelError> {
    let (ck, inv) = super::inventory::scan(dir).map_err(|e| ModelError::Config(format!("inkling2_loop: {e}")))?;
    let w: Inkling2LoopWeights =
        bind::bind(cfg, &inv).map_err(|e| ModelError::Config(format!("inkling2_loop: the pack does not bind: {e}")))?;
    device::load(cfg, dir, &ck, &inv, &w)
}
