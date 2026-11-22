//! The attention of one Inkling 2 Small tensor-parallel rank (`csrc/inkling2_attn.cu`; the port spec 3.4-3.11 and
//! the numerics notes in the lab notes): 12 query heads of 128 over 2 KV heads (GQA 6), no RoPE, causal, with the learned relative-distance
//! bias, the input-conditioned sink and the per-element sigmoid output gate. Two components of the family's `REQUIRED` list:
//!
//! * `inkling2_attn_prologue` ([`prologue`]): from the bf16 q/r/k/v projections (and on global layers the dynamic-conv tap
//!   projections), the K/V short convolution over the slot's conv state, the k l2 clip, the value norm, the q and r l2 clips with
//!   their learned scales, the log scaling of q and r on global layers, the row's bf16 relative-bias table, the raw K/V record of the
//!   row (for [`conv_commit`]), and on global layers the int8 KV write.
//! * `inkling2_window_sink_attention` ([`attention`], [`ring_write`]): flash attention over the slot's keys, local layers over the
//!   last 1,024 positions (a bf16 ring per slot plus the step's own rows), global layers over every position (int8 pages).
//!
//! A step of one layer is: [`Rows::upload_on`] (once a step, every layer shares its plan), [`prologue`], [`attention`], and on local
//! layers [`ring_write`]; the conv state advances by [`conv_commit`] once the rows a slot keeps are known (right away for prefill and
//! plain decode, after acceptance for a verify window, from the window's per-layer records). Rejected rows need no undo: K/V live at
//! absolute positions (pages, `position mod ring rows`) and are rewritten before anything reads them.
//!
//! Bits: a row's output is a function of its own inputs, its slot's state and its position, never of the call (other rows, their
//! number, the row block size, decode vs prefill, [`Mode`], graph capture). The fixed order of every sum is written in the header of
//! the `.cu` file; [`crate::inkling2_attn_ref`] is the CPU reference (the prologue bit for bit, the attention in f64).
//!
//! # Buffers (one rank)
//!
//! * Inputs ([`Proj`]): bf16 rows of any stride, `q [12 x 128] | r [12 x 16] | gate [12 x 128] | sink [12]` (from the q-side input),
//!   `k`, `v` raw `[2 x 128]` (from the k- and v-side inputs on global layers), and on global layers the dynamic taps
//!   `dyn_k`, `dyn_v` `[2 heads x 4 lags]` = `x_k . weight_proj^T` rows `[8r, 8r + 8)`. Output: bf16 `[rows][>= 1536]`, the input of
//!   the `wo` GEMM.
//! * Per layer and slot: [`ConvState`] `[3 taps][512]` bf16 (zero at a sequence's start: [`ConvState::reset_slot`]); local layers a
//!   [`Ring`] of [`RING_ROWS`] x 1 KiB; global layers the int8 pages of [`kv8`] ([`new_global_kv`], 66,048 bytes a page of 256 tokens
//!   for K and again for V: 516 bytes a token a layer) behind the shared [`BlockTable`], pages present for every position written.
//! * Per step: [`Rows`] (plan of `16 + 24 rows` bytes), [`Scratch`] (24 KiB bias table + 3 KiB q + 1 KiB k/v a row, and 6,240 bytes a
//!   chunk partial in [`Mode::Partial`]: [`Rows::partials`] a call), and a record buffer `[rows][512]` bf16 a layer (the window
//!   record [`conv_commit`] reads; a verify window keeps one per layer until acceptance).
//!
//! # Measured (GB10, one rank, `tests/inkling2_attn.rs` `bench`)
//!
//! Decode attention of one layer including the merge (launch to completion, back to back): global layers 33 us at 4K context
//! (37 us for a verify window of 8), 0.33 ms at 128K (0.42), 2.5 ms at 1M (3.3); local layers 25 us (27). Prologue 10 us (global),
//! 7-8 us (local) a decode step. Prefill of 32K tokens in chunks of 4,096 (prologue + attention): 16 ms a local layer (attention 9.5 ms),
//! 105 ms a global layer (attention 98 ms).

use crate::attention::BlockTable;
use crate::nemotron_attn::{KvDtype, NemoKv};
use crate::{CudaError, DevBuf, Stream};
use core::ffi::c_void;

pub use crate::nemotron_attn::kv8;

/// Query heads of one rank.
pub const N_Q_HEADS: usize = 12;
/// KV heads of one rank.
pub const N_KV_HEADS: usize = 2;
pub const HEAD_DIM: usize = 128;
/// Dimensions of the relative-position query `r`.
pub const D_REL: usize = 16;
/// Distances the relative bias covers (`rel_extent`), and the sliding window of the local layers.
pub const REL_EXTENT: usize = 1024;
pub const WINDOW: usize = 1024;
/// The ring rows a local layer keeps per slot: the window plus the 7 drafted rows of a verify window (the memory model's count).
pub const RING_ROWS: usize = 1031;
/// Taps of the short convolution's state (kernel 4).
pub const CONV_TAPS: usize = 3;
/// bf16 elements of one row of K and V (both KV heads): K head 0, K head 1, V head 0, V head 1. The layout of the step's k/v rows, a
/// ring row, a raw record and a conv-state tap.
pub const KV_ROW: usize = 2 * N_KV_HEADS * HEAD_DIM;
/// bf16 elements of the q (and gate, and output) row of one rank.
pub const Q_ROW: usize = N_Q_HEADS * HEAD_DIM;
/// Keys of one chunk on a global layer (chunk `c` is `[512 c, 512 c + 512)`), and on a local layer: the arithmetic's split points
/// (the `.cu` header), so changing them changes bits.
pub const CHUNK_GLOBAL: usize = 512;
pub const CHUNK_LOCAL: usize = 256;
/// Tokens of a KV page (the int8 page of [`kv8`]).
pub const PAGE_TOKENS: usize = 256;
/// The most rows one call takes (the plan kernel's capacity).
pub const MAX_ROWS: usize = 8192;
/// The most local chunks a row block's rows span (a window of 1,024 plus 15 rows over 256-key chunks).
pub const MAX_LOCAL_CHUNKS: usize = 6;

const PLAN_HDR: usize = 4;

/// Which attention a layer has.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LayerKind {
    /// Sliding window of 1,024 over a bf16 ring, static K/V conv.
    Local,
    /// Every position over int8 pages, input-conditioned K/V conv, log scaling of q and r.
    Global,
}

impl LayerKind {
    pub const fn chunk_keys(self) -> usize {
        match self {
            LayerKind::Local => CHUNK_LOCAL,
            LayerKind::Global => CHUNK_GLOBAL,
        }
    }

    /// The chunks a row at position `p` reads: `(first, last)`, inclusive.
    pub const fn chunks_of(self, p: usize) -> (usize, usize) {
        let ck = self.chunk_keys();
        let lo = match self {
            LayerKind::Local => p.saturating_sub(WINDOW - 1),
            LayerKind::Global => 0,
        };
        (lo / ck, p / ck)
    }
}

/// How [`attention`] spreads a row's chunks: the same bits either way.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Mode {
    /// One CTA per (row block, KV head, chunk), then a merge per (row, query head): parallel over the context (decode, verify
    /// windows). Needs [`Rows::partials`] chunk partials of scratch.
    Partial,
    /// One CTA per (row block, KV head) folds its chunks itself: no partials (prefill).
    Fold,
}

// The launchers' argument block: `struct Args` of csrc/inkling2_attn.cu, field for field.
#[repr(C)]
#[derive(Clone, Copy)]
struct Args {
    rows: i32,
    global: i32,
    fold: i32,
    chunk_bound: i32,
    slot: *const c_void,
    pos: *const c_void,
    plan: *mut c_void,
    q: *const c_void,
    r: *const c_void,
    gate: *const c_void,
    sink: *const c_void,
    k_raw: *const c_void,
    v_raw: *const c_void,
    dyn_k: *const c_void,
    dyn_v: *const c_void,
    ld_q: i32,
    ld_r: i32,
    ld_gate: i32,
    ld_sink: i32,
    ld_k: i32,
    ld_v: i32,
    ld_dk: i32,
    ld_dv: i32,
    q_scale: *const c_void,
    r_scale: *const c_void,
    rel_proj: *const c_void,
    k_w: *const c_void,
    v_w: *const c_void,
    conv: *mut c_void,
    conv_ld: i32,
    ring_rows: i32,
    ring: *mut c_void,
    kc: *mut c_void,
    vc: *mut c_void,
    table: *const c_void,
    max_blocks: i32,
    part_cap: i32,
    q_hat: *mut c_void,
    bias: *mut c_void,
    kv_hat: *mut c_void,
    rec: *mut c_void,
    part_ml: *mut c_void,
    part_o: *mut c_void,
    out: *mut c_void,
    ld_out: i32,
    keep: *const c_void,
}

impl Args {
    fn new(rows: &Rows) -> Self {
        let null = core::ptr::null_mut::<c_void>();
        Args {
            rows: rows.rows as i32,
            global: 0,
            fold: 0,
            chunk_bound: 0,
            slot: rows.slot.ptr(),
            pos: rows.pos.ptr(),
            plan: rows.plan.ptr(),
            q: null,
            r: null,
            gate: null,
            sink: null,
            k_raw: null,
            v_raw: null,
            dyn_k: null,
            dyn_v: null,
            ld_q: 0,
            ld_r: 0,
            ld_gate: 0,
            ld_sink: 0,
            ld_k: 0,
            ld_v: 0,
            ld_dk: 0,
            ld_dv: 0,
            q_scale: null,
            r_scale: null,
            rel_proj: null,
            k_w: null,
            v_w: null,
            conv: null,
            conv_ld: 0,
            ring_rows: 0,
            ring: null,
            kc: null,
            vc: null,
            table: null,
            max_blocks: 0,
            part_cap: 0,
            q_hat: null,
            bias: null,
            kv_hat: null,
            rec: null,
            part_ml: null,
            part_o: null,
            out: null,
            ld_out: 0,
            keep: null,
        }
    }
}

mod ffi {
    use core::ffi::c_void;
    crate::launchers! {
        pub fn gb_i2_plan(slot: *const c_void, pos: *const c_void, rows: i32, rb: i32, plan: *mut c_void, s: *mut c_void) -> i32;
        pub fn gb_i2_prologue(a: *const c_void, s: *mut c_void) -> i32;
        pub fn gb_i2_attn(a: *const c_void, rb: i32, block_bound: i32, s: *mut c_void) -> i32;
        pub fn gb_i2_ring_write(a: *const c_void, s: *mut c_void) -> i32;
        pub fn gb_i2_conv_commit(a: *const c_void, s: *mut c_void) -> i32;
        pub fn gb_i2_conv_commit_layers(a: *const c_void, tab: *const c_void, layers: i32, s: *mut c_void) -> i32;
    }
}

fn i(v: usize) -> i32 {
    i32::try_from(v).expect("inkling2_attn: a size past i32")
}

/// A strided bf16 matrix on the device: row `r` starts at element `off + r * ld` of `buf` (a projection's columns inside a fused
/// GEMM output, for instance).
#[derive(Clone, Copy)]
pub struct Mat<'a> {
    pub buf: &'a DevBuf,
    /// Elements from the buffer's start to row 0's first column.
    pub off: usize,
    /// Elements between consecutive rows.
    pub ld: usize,
}

impl<'a> Mat<'a> {
    pub fn new(buf: &'a DevBuf, off: usize, ld: usize) -> Self {
        Mat { buf, off, ld }
    }

    /// A dense `[rows][ld]` matrix from the buffer's start.
    pub fn dense(buf: &'a DevBuf, ld: usize) -> Self {
        Mat { buf, off: 0, ld }
    }

    fn check(&self, rows: usize, cols: usize, what: &str) -> *mut c_void {
        assert!(cols <= self.ld, "inkling2_attn {what}: {cols} columns over a stride of {}", self.ld);
        let end = (self.off + (rows - 1) * self.ld + cols) * 2;
        assert!(self.buf.bytes() >= end, "inkling2_attn {what}: buffer of {} bytes, need {end}", self.buf.bytes());
        self.buf.ptr_at(self.off * 2)
    }
}

/// One step's projection outputs for the rows of a [`Rows`] (bf16 rows, any stride): q `[12 x 128]`, r `[12 x 16]`, gate
/// `[12 x 128]`, sink `[12]`, k and v raw `[2 x 128]`, and on global layers the dynamic-conv taps `[2 heads x 4 lags]` of K and of V
/// (`x_k . weight_proj^T` and `x_v . weight_proj^T`, the rank's 8 rows each).
#[derive(Clone, Copy)]
pub struct Proj<'a> {
    pub q: Mat<'a>,
    pub r: Mat<'a>,
    pub gate: Mat<'a>,
    pub sink: Mat<'a>,
    pub k: Mat<'a>,
    pub v: Mat<'a>,
    pub dyn_k: Option<Mat<'a>>,
    pub dyn_v: Option<Mat<'a>>,
}

/// One layer's attention weights on the device, bf16, the rank's slices: `q_l2_clip.scale` `[12][128]`, `rel_l2_clip.scale`
/// `[12][16]`, `rel_logits_proj.proj` `[16][1024]`, and the K and V conv weights: local `k/v_sconv.weight` `[256][4]` (tap 3 is the
/// current token), global `k/v_sconv.static_w` `[4][256]` (row = backward distance).
#[derive(Clone, Copy)]
pub struct LayerWeights<'a> {
    pub kind: LayerKind,
    pub q_scale: &'a DevBuf,
    pub r_scale: &'a DevBuf,
    pub rel_proj: &'a DevBuf,
    pub k_conv: &'a DevBuf,
    pub v_conv: &'a DevBuf,
}

/// The rows of one step (every layer's): `(slot, absolute position)` per row, and the plan the kernels share (segments, row blocks,
/// chunk-partial offsets), computed on the device by [`Rows::upload_on`]. The rows of one slot must be contiguous in the call and at
/// consecutive positions (a segment: a prefill chunk, a decode row, a verify window).
#[derive(Debug)]
pub struct Rows {
    slot: DevBuf,
    pos: DevBuf,
    plan: DevBuf,
    rows: usize,
    rb: usize,
    host_slot: Vec<i32>,
    host_pos: Vec<i32>,
    /// Bounds of the uploaded rows (host arithmetic, same as the plan kernel's), or the floors a captured graph was built for.
    blocks: usize,
    partials: [usize; 2],
    chunk_bound: [usize; 2],
}

impl Rows {
    /// Device buffers for up to `capacity` rows, reused by every step (a captured graph keeps reading the same buffers).
    pub fn with_capacity(capacity: usize) -> Result<Self, CudaError> {
        assert!((1..=MAX_ROWS).contains(&capacity), "inkling2_attn Rows of {capacity} rows (1..={MAX_ROWS})");
        Ok(Rows {
            slot: DevBuf::zeroed(capacity * 4)?,
            pos: DevBuf::zeroed(capacity * 4)?,
            plan: DevBuf::zeroed(Self::plan_bytes(capacity))?,
            rows: 0,
            rb: 8,
            host_slot: Vec::with_capacity(capacity),
            host_pos: Vec::with_capacity(capacity),
            blocks: 0,
            partials: [0; 2],
            chunk_bound: [0; 2],
        })
    }

    /// Bytes of the plan of `rows` rows: a header, segment starts and lengths, two partial-offset arrays, a block pair a row.
    pub const fn plan_bytes(rows: usize) -> usize {
        (PLAN_HDR + 6 * rows) * 4
    }

    pub fn capacity(&self) -> usize {
        self.slot.bytes() / 4
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    /// The row block size of the plan (8 or 16 rows of one segment a CTA).
    pub fn rb(&self) -> usize {
        self.rb
    }

    /// The rows as last uploaded.
    pub fn host_rows(&self) -> (&[i32], &[i32]) {
        (&self.host_slot, &self.host_pos)
    }

    /// The default row block: 8 rows for decode-sized calls, 16 for prefill.
    pub fn default_rb(rows: usize) -> usize {
        if rows > 128 {
            16
        } else {
            8
        }
    }

    /// Uploads the rows in stream order and plans them on the device (row block [`Rows::default_rb`]).
    pub fn upload_on(&mut self, slots: &[i32], pos: &[i32], st: &Stream) -> Result<(), CudaError> {
        self.upload_rb(slots, pos, Self::default_rb(pos.len()), st)
    }

    /// [`Rows::upload_on`] with an explicit row block of 8 or 16 rows (the bits do not depend on it).
    pub fn upload_rb(&mut self, slots: &[i32], pos: &[i32], rb: usize, st: &Stream) -> Result<(), CudaError> {
        let n = pos.len();
        assert!(n > 0 && slots.len() == n, "inkling2_attn Rows needs one slot and one position per row");
        assert!(n <= self.capacity(), "inkling2_attn Rows of capacity {} given {n} rows", self.capacity());
        assert!(rb == 8 || rb == 16, "inkling2_attn row block of {rb} (8 or 16)");
        check_segments(slots, pos);
        // SAFETY: both buffers hold at least `n` i32 and the sources are `n` readable i32
        unsafe {
            st.memcpy_h2d_async(self.slot.ptr(), slots.as_ptr() as *const u8, n * 4)?;
            st.memcpy_h2d_async(self.pos.ptr(), pos.as_ptr() as *const u8, n * 4)?;
        }
        self.rows = n;
        self.rb = rb;
        self.host_slot.clear();
        self.host_slot.extend_from_slice(slots);
        self.host_pos.clear();
        self.host_pos.extend_from_slice(pos);
        let plan = HostPlan::new(slots, pos, rb);
        self.blocks = plan.blocks;
        self.partials = [plan.partials(LayerKind::Local), plan.partials(LayerKind::Global)];
        self.chunk_bound = [MAX_LOCAL_CHUNKS, pos.iter().map(|&p| p as usize / CHUNK_GLOBAL + 1).max().unwrap_or(1)];
        CudaError::check(unsafe { ffi::gb_i2_plan(self.slot.ptr(), self.pos.ptr(), i(n), i(rb), self.plan.ptr(), st.raw()) })
    }

    /// Raises the launch bounds to at least `blocks` row blocks and `global_chunks` global chunks until the next upload (a captured
    /// graph is launched for its bucket; a launch made for more gives the same bits).
    pub fn set_bounds(&mut self, blocks: usize, global_chunks: usize) {
        self.blocks = self.blocks.max(blocks);
        self.chunk_bound[1] = self.chunk_bound[1].max(global_chunks);
    }

    /// Chunk partials a [`Mode::Partial`] attention over these rows writes on a `kind` layer.
    pub fn partials(&self, kind: LayerKind) -> usize {
        self.partials[kind as usize]
    }

    fn kind_idx(kind: LayerKind) -> usize {
        kind as usize
    }
}

/// The plan's arithmetic on the host: the row blocks and the partial counts the device plan will have.
struct HostPlan {
    blocks: usize,
    pos: Vec<usize>,
}

impl HostPlan {
    fn new(slots: &[i32], pos: &[i32], rb: usize) -> Self {
        let mut blocks = 0;
        let mut start = 0;
        for r in 0..pos.len() {
            if r == 0 || slots[r - 1] != slots[r] || pos[r - 1] + 1 != pos[r] {
                start = r;
            }
            if (r - start) % rb == 0 {
                blocks += 1;
            }
        }
        HostPlan { blocks, pos: pos.iter().map(|&p| p as usize).collect() }
    }

    fn partials(&self, kind: LayerKind) -> usize {
        self.pos.iter().map(|&p| kind.chunks_of(p).1 - kind.chunks_of(p).0 + 1).sum()
    }
}

/// Every slot's rows contiguous, at consecutive positions; positions not negative.
fn check_segments(slots: &[i32], pos: &[i32]) {
    let mut seen = std::collections::HashSet::new();
    for r in 0..pos.len() {
        assert!(pos[r] >= 0 && slots[r] >= 0, "inkling2_attn row {r}: slot {} position {}", slots[r], pos[r]);
        if r > 0 && slots[r - 1] == slots[r] {
            assert_eq!(pos[r], pos[r - 1] + 1, "inkling2_attn row {r}: a slot's rows are at consecutive positions");
        } else {
            assert!(seen.insert(slots[r]), "inkling2_attn row {r}: slot {} has two runs of rows in one call", slots[r]);
        }
    }
}

/// One layer's conv state of the K and V streams: per slot the raw inputs at the 3 positions before the slot's next row, oldest
/// first, `[slots][3][512]` bf16 (K 256 | V 256). Zero at a sequence's start.
#[derive(Debug)]
pub struct ConvState {
    pub buf: DevBuf,
    pub slots: usize,
}

impl ConvState {
    /// Bytes a slot holds.
    pub const SLOT_BYTES: usize = CONV_TAPS * KV_ROW * 2;

    pub fn new(slots: usize) -> Result<Self, CudaError> {
        Ok(ConvState { buf: DevBuf::zeroed(slots * Self::SLOT_BYTES)?, slots })
    }

    /// Zeroes slot `s` (a new sequence), in stream order.
    pub fn reset_slot(&mut self, s: usize, st: &Stream) -> Result<(), CudaError> {
        assert!(s < self.slots);
        self.buf.memset_range_async(s * Self::SLOT_BYTES, Self::SLOT_BYTES, 0, st)
    }
}

/// One local layer's ring: per slot `rows` positions of k/v, `[slots][rows][512]` bf16, position `p` at row `p mod rows`.
#[derive(Debug)]
pub struct Ring {
    pub buf: DevBuf,
    pub slots: usize,
    pub rows: usize,
}

impl Ring {
    pub const fn bytes_for(slots: usize, rows: usize) -> usize {
        slots * rows * KV_ROW * 2
    }

    /// A ring of [`RING_ROWS`] rows a slot.
    pub fn new(slots: usize) -> Result<Self, CudaError> {
        Self::with_rows(slots, RING_ROWS)
    }

    /// A ring of `rows` rows a slot: at least the window plus the widest verify window less one.
    pub fn with_rows(slots: usize, rows: usize) -> Result<Self, CudaError> {
        assert!(rows >= WINDOW, "inkling2_attn ring of {rows} rows (the window is {WINDOW})");
        Ok(Ring { buf: DevBuf::zeroed(Self::bytes_for(slots, rows))?, slots, rows })
    }
}

/// The step's buffers: the q rows after the prologue, the relative-bias tables, the k/v rows, and the chunk partials of
/// [`Mode::Partial`].
#[derive(Debug)]
pub struct Scratch {
    q_hat: DevBuf,
    bias: DevBuf,
    kv_hat: DevBuf,
    part_ml: DevBuf,
    part_o: DevBuf,
    rows: usize,
    part_cap: usize,
}

impl Scratch {
    /// bf16 bias table of one row: 12 heads x 1,024 distances (24 KiB).
    pub const BIAS_ROW_BYTES: usize = N_Q_HEADS * REL_EXTENT * 2;
    /// One chunk partial: 12 query heads of `(m, l)` and `o[128]`, fp32.
    pub const PARTIAL_BYTES: usize = N_Q_HEADS * (8 + HEAD_DIM * 4);

    pub fn new(rows: usize, part_cap: usize) -> Result<Self, CudaError> {
        assert!(rows > 0, "inkling2_attn scratch of no rows");
        Ok(Scratch {
            q_hat: DevBuf::alloc(rows * Q_ROW * 2)?,
            bias: DevBuf::alloc(rows * Self::BIAS_ROW_BYTES)?,
            kv_hat: DevBuf::alloc(rows * KV_ROW * 2)?,
            part_ml: DevBuf::alloc(part_cap.max(1) * N_Q_HEADS * 8)?,
            part_o: DevBuf::alloc(part_cap.max(1) * N_Q_HEADS * HEAD_DIM * 4)?,
            rows,
            part_cap,
        })
    }

    /// Bytes [`Scratch::new`] allocates.
    pub const fn bytes_for(rows: usize, part_cap: usize) -> usize {
        let p = if part_cap == 0 { 1 } else { part_cap };
        rows * (Q_ROW * 2 + Self::BIAS_ROW_BYTES + KV_ROW * 2) + p * Self::PARTIAL_BYTES
    }

    /// Partials a decode-sized call of `rows` rows at positions below `max_context` needs on a global layer (the larger kind).
    pub const fn partials_for(rows: usize, max_context: usize) -> usize {
        rows * max_context.div_ceil(CHUNK_GLOBAL)
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn part_cap(&self) -> usize {
        self.part_cap
    }

    /// The step's k/v rows after the prologue, `[rows][512]` bf16.
    pub fn kv_hat(&self) -> &DevBuf {
        &self.kv_hat
    }

    /// The q rows after the prologue, `[rows][12][128]` bf16.
    pub fn q_hat(&self) -> &DevBuf {
        &self.q_hat
    }

    /// The relative-bias tables, `[rows][12][1024]` bf16, by key: entry `j` of a row at position `p` is the bias of the key in
    /// `[p - 1023, p]` congruent to `j` mod 1024 (`inkling2_attn_ref::bias_table_by_key`).
    pub fn bias(&self) -> &DevBuf {
        &self.bias
    }

    /// Fills the partials with a NaN pattern (tests: a merge that read an unwritten partial would show).
    pub fn poison(&mut self, st: &Stream) -> Result<(), CudaError> {
        self.part_ml.memset_async(0xFF, st)?;
        self.part_o.memset_async(0xFF, st)
    }
}

/// The int8 KV of a global layer (`--kv-dtype int8` pages of [`kv8`]: the Nemotron format at the same 2 KV heads x 128).
pub fn new_global_kv(n_blocks: usize) -> Result<NemoKv, CudaError> {
    NemoKv::new_typed(n_blocks, KvDtype::Int8)
}

/// Where a layer's K/V live.
pub enum Kv<'a> {
    Local(&'a Ring),
    Global(&'a NemoKv, &'a BlockTable),
}

impl Kv<'_> {
    fn kind(&self) -> LayerKind {
        match self {
            Kv::Local(_) => LayerKind::Local,
            Kv::Global(..) => LayerKind::Global,
        }
    }

    fn fill(&self, a: &mut Args) {
        match self {
            Kv::Local(ring) => {
                a.ring = ring.buf.ptr();
                a.ring_rows = i(ring.rows);
            }
            Kv::Global(kv, table) => {
                assert_eq!(kv.dtype, KvDtype::Int8, "inkling2_attn global layers keep int8 pages");
                a.kc = kv.k.ptr();
                a.vc = kv.v.ptr();
                a.table = table.buf.ptr();
                a.max_blocks = i(table.max_blocks);
            }
        }
        a.global = (self.kind() == LayerKind::Global) as i32;
    }
}

/// The prologue of one layer's step: q and r rows, the relative-bias tables and the k/v rows into `scratch`, the raw K/V inputs of
/// each row into `rec` (`[rows][512]` bf16: the window record [`conv_commit`] reads), and on a global layer the K/V into the int8 pages
/// at each row's position (the pages must be in the table). Reads `conv` (not written). Launches on `st`.
#[allow(clippy::too_many_arguments)]
pub fn prologue(
    w: &LayerWeights,
    proj: &Proj,
    rows: &Rows,
    conv: &ConvState,
    kv: &Kv,
    scratch: &mut Scratch,
    rec: &mut DevBuf,
    st: &Stream,
) -> Result<(), CudaError> {
    let n = rows.rows;
    assert!(n > 0 && n <= scratch.rows, "inkling2_attn prologue of {n} rows on a scratch of {}", scratch.rows);
    assert_eq!(w.kind, kv.kind(), "inkling2_attn prologue: weights and KV of different layer kinds");
    assert!(rec.bytes() >= n * KV_ROW * 2, "inkling2_attn prologue: record buffer too small");
    if let Some(&m) = rows.host_slot.iter().max() {
        assert!((m as usize) < conv.slots, "inkling2_attn prologue: slot {m} past the conv state's {}", conv.slots);
    }
    let mut a = Args::new(rows);
    kv.fill(&mut a);
    a.q = proj.q.check(n, Q_ROW, "q");
    a.ld_q = i(proj.q.ld);
    a.r = proj.r.check(n, N_Q_HEADS * D_REL, "r");
    a.ld_r = i(proj.r.ld);
    a.k_raw = proj.k.check(n, KV_ROW / 2, "k");
    a.ld_k = i(proj.k.ld);
    a.v_raw = proj.v.check(n, KV_ROW / 2, "v");
    a.ld_v = i(proj.v.ld);
    if w.kind == LayerKind::Global {
        let (dk, dv) = (proj.dyn_k.expect("global layers need dyn_k"), proj.dyn_v.expect("global layers need dyn_v"));
        a.dyn_k = dk.check(n, 8, "dyn_k");
        a.ld_dk = i(dk.ld);
        a.dyn_v = dv.check(n, 8, "dyn_v");
        a.ld_dv = i(dv.ld);
    }
    for (b, need, what) in [
        (w.q_scale, Q_ROW, "q_scale"),
        (w.r_scale, N_Q_HEADS * D_REL, "r_scale"),
        (w.rel_proj, D_REL * REL_EXTENT, "rel_proj"),
        (w.k_conv, 4 * 256, "k_conv"),
        (w.v_conv, 4 * 256, "v_conv"),
    ] {
        assert!(b.bytes() >= need * 2, "inkling2_attn {what}: {} bytes, need {}", b.bytes(), need * 2);
    }
    a.q_scale = w.q_scale.ptr();
    a.r_scale = w.r_scale.ptr();
    a.rel_proj = w.rel_proj.ptr();
    a.k_w = w.k_conv.ptr();
    a.v_w = w.v_conv.ptr();
    a.conv = conv.buf.ptr();
    a.conv_ld = i(CONV_TAPS * KV_ROW);
    a.q_hat = scratch.q_hat.ptr();
    a.bias = scratch.bias.ptr();
    a.kv_hat = scratch.kv_hat.ptr();
    a.rec = rec.ptr();
    CudaError::check(unsafe { ffi::gb_i2_prologue(&a as *const Args as *const c_void, st.raw()) })
}

/// The mode [`attention`] picks when asked for none: [`Mode::Fold`] for prefill-sized calls (more than 128 rows) or when the scratch
/// cannot hold the partials, else [`Mode::Partial`].
pub fn auto_mode(rows: &Rows, kind: LayerKind, scratch: &Scratch) -> Mode {
    if rows.rows > 128 || rows.partials(kind) > scratch.part_cap {
        Mode::Fold
    } else {
        Mode::Partial
    }
}

/// Attention of one layer's step after its [`prologue`]: `out` `[rows][ld_out]` bf16 (columns `0..1536` written, the 12 heads'
/// gated outputs ready for the `wo` GEMM). `proj` supplies the gate and the sink; local layers read the ring (positions before each
/// slot's first row) and the step's k/v rows, global layers the pages. Launches on `st`.
#[allow(clippy::too_many_arguments)]
pub fn attention(
    proj: &Proj,
    rows: &Rows,
    kv: &Kv,
    scratch: &mut Scratch,
    mode: Option<Mode>,
    out: &mut DevBuf,
    ld_out: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    let n = rows.rows;
    let kind = kv.kind();
    assert!(n > 0 && n <= scratch.rows, "inkling2_attn attention of {n} rows on a scratch of {}", scratch.rows);
    assert!(ld_out >= Q_ROW && out.bytes() >= ((n - 1) * ld_out + Q_ROW) * 2, "inkling2_attn attention: output too small");
    let mode = mode.unwrap_or_else(|| auto_mode(rows, kind, scratch));
    if mode == Mode::Partial {
        assert!(
            rows.partials(kind) <= scratch.part_cap,
            "inkling2_attn attention: {} partials on a scratch of {}",
            rows.partials(kind),
            scratch.part_cap
        );
    }
    let mut a = Args::new(rows);
    kv.fill(&mut a);
    a.fold = (mode == Mode::Fold) as i32;
    a.chunk_bound = i(rows.chunk_bound[Rows::kind_idx(kind)]);
    a.gate = proj.gate.check(n, Q_ROW, "gate");
    a.ld_gate = i(proj.gate.ld);
    a.sink = proj.sink.check(n, N_Q_HEADS, "sink");
    a.ld_sink = i(proj.sink.ld);
    a.q_hat = scratch.q_hat.ptr();
    a.bias = scratch.bias.ptr();
    a.kv_hat = scratch.kv_hat.ptr();
    a.part_ml = scratch.part_ml.ptr();
    a.part_o = scratch.part_o.ptr();
    a.part_cap = i(scratch.part_cap);
    a.out = out.ptr();
    a.ld_out = i(ld_out);
    CudaError::check(unsafe { ffi::gb_i2_attn(&a as *const Args as *const c_void, i(rows.rb), i(rows.blocks), st.raw()) })
}

/// After a local layer's [`attention`]: the step's k/v rows into the ring at `position mod ring rows` (a segment longer than the
/// ring writes its last ring-full). Rejected rows of a verify window are written too and are overwritten before anything reads them.
pub fn ring_write(rows: &Rows, scratch: &Scratch, ring: &mut Ring, st: &Stream) -> Result<(), CudaError> {
    let mut a = Args::new(rows);
    a.ring = ring.buf.ptr();
    a.ring_rows = i(ring.rows);
    a.kv_hat = scratch.kv_hat.ptr();
    if let Some(&m) = rows.host_slot.iter().max() {
        assert!((m as usize) < ring.slots, "inkling2_attn ring_write: slot {m} past the ring's {}", ring.slots);
    }
    CudaError::check(unsafe { ffi::gb_i2_ring_write(&a as *const Args as *const c_void, st.raw()) })
}

/// Advances each slot's conv state past the rows it keeps: the state becomes the raw inputs of the 3 positions before
/// `first position + kept`, from `rec` (the [`prologue`]'s records of these same rows) and, for fewer than 3 kept rows, the old state.
/// `keep`: per row, i32, read at each segment's first row (the rows of the segment kept, 0..=its length); `None` keeps every row.
pub fn conv_commit(rows: &Rows, rec: &DevBuf, keep: Option<&DevBuf>, conv: &mut ConvState, st: &Stream) -> Result<(), CudaError> {
    assert!(rec.bytes() >= rows.rows * KV_ROW * 2, "inkling2_attn conv_commit: record buffer too small");
    let mut a = Args::new(rows);
    a.rec = rec.ptr();
    a.conv = conv.buf.ptr();
    a.conv_ld = i(CONV_TAPS * KV_ROW);
    if let Some(k) = keep {
        assert!(k.bytes() >= rows.rows * 4, "inkling2_attn conv_commit: keep holds fewer than one i32 a row");
        a.keep = k.ptr();
    }
    CudaError::check(unsafe { ffi::gb_i2_conv_commit(&a as *const Args as *const c_void, st.raw()) })
}

/// The (window record, conv state) device addresses of every layer, for [`conv_commit_layers`]: 16 bytes a layer. The buffers must outlive it
/// (device allocations never move).
pub struct KvCommitTable {
    tab: DevBuf,
    layers: usize,
    min_rec_bytes: usize,
}

impl KvCommitTable {
    pub fn new(layers: &[(&DevBuf, &ConvState)]) -> Result<Self, CudaError> {
        let mut b = Vec::with_capacity(layers.len() * 16);
        for (rec, conv) in layers {
            b.extend((rec.ptr() as usize as u64).to_le_bytes());
            b.extend((conv.buf.ptr() as usize as u64).to_le_bytes());
        }
        Ok(Self {
            tab: DevBuf::from_slice(&b)?,
            layers: layers.len(),
            min_rec_bytes: layers.iter().map(|(r, _)| r.bytes()).min().unwrap_or(0),
        })
    }
}

/// [`conv_commit`] for every layer of `table` in one launch (one row plan and one `keep` for all of them): each layer's conv state becomes what its
/// own [`conv_commit`] gives.
pub fn conv_commit_layers(rows: &Rows, table: &KvCommitTable, keep: Option<&DevBuf>, st: &Stream) -> Result<(), CudaError> {
    assert!(table.min_rec_bytes >= rows.rows * KV_ROW * 2, "inkling2_attn conv_commit_layers: a record buffer is too small");
    let mut a = Args::new(rows);
    a.conv_ld = i(CONV_TAPS * KV_ROW);
    if let Some(k) = keep {
        assert!(k.bytes() >= rows.rows * 4, "inkling2_attn conv_commit_layers: keep holds fewer than one i32 a row");
        a.keep = k.ptr();
    }
    CudaError::check(unsafe {
        ffi::gb_i2_conv_commit_layers(&a as *const Args as *const c_void, table.tab.ptr(), table.layers as i32, st.raw())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn args_layout_matches_the_kernel_struct() {
        // 4 ints, then pointers and ints in the order of csrc/inkling2_attn.cu's `struct Args` (C layout: 8-byte pointers, padding
        // after an odd int count before a pointer)
        assert_eq!(core::mem::offset_of!(Args, slot), 16);
        assert_eq!(core::mem::offset_of!(Args, ld_q), 16 + 11 * 8);
        assert_eq!(core::mem::offset_of!(Args, q_scale), 16 + 11 * 8 + 32);
        assert_eq!(core::mem::size_of::<Args>() % 8, 0);
    }

    #[test]
    fn host_plan_counts_blocks_and_partials() {
        // slot 0: 20 rows from 0 (3 blocks of 8), slot 1: one row at 5000, slot 2: 8 rows from 1020
        let mut slots = vec![0; 20];
        let mut pos: Vec<i32> = (0..20).collect();
        slots.push(1);
        pos.push(5000);
        slots.extend([2; 8]);
        pos.extend(1020..1028);
        let p = HostPlan::new(&slots, &pos, 8);
        assert_eq!(p.blocks, 3 + 1 + 1);
        assert_eq!(LayerKind::Local.chunks_of(5000), (3976 / 256, 5000 / 256));
        assert_eq!(LayerKind::Global.chunks_of(5000), (0, 9));
        // slot 0: one chunk a row; slot 1: 10; slot 2: rows 1020..1023 two chunks, 1024..1027 three
        assert_eq!(p.partials(LayerKind::Global), 20 + 10 + 4 * 2 + 4 * 3);
    }

    #[test]
    #[should_panic(expected = "two runs")]
    fn a_slot_split_in_two_runs_is_refused() {
        check_segments(&[0, 1, 0], &[5, 9, 6]);
    }
}
