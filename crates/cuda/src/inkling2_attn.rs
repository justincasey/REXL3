//! The attention of one Inkling 2 rank (`csrc/inkling2_attn.cu`; the port spec 3.4-3.11 and the numerics notes in the lab notes): head
//! dim 128, no RoPE, causal, with the learned relative-distance bias, the input-conditioned sink and the per-element sigmoid output
//! gate, at two shapes ([`Shape`]): the Small's tensor-parallel rank (12 query heads over 2 KV heads, GQA 6, the defaults of every
//! constructor below) and the Mini's one rank (24 over 8, GQA 3: the `*_for` / `with_shape` constructors). Two components of the
//! family's `REQUIRED` list:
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
//! # The Mini (24 query heads, 8 KV heads)
//!
//! A [`Scratch`], [`ConvState`], [`Ring`] or [`PagedKv`] built `for` [`Shape::MINI`] makes every call take that shape (the calls assert
//! that the pieces they are given agree). The row block is 16 or 32 ([`Shape::row_blocks`]), the prologue runs two CTAs a row, K/V rows
//! are 2,048 elements, a conv-state slot 12,288 bytes, an int8 page 264,192 bytes for K and again for V (`csrc/inkling2_kv8_mini.cuh`),
//! and the log scaling's floor comes from the shape (the config's `log_scaling_n_floor`, 8,192). [`VisitState`] is the loop's state
//! sized by VISIT (48 conv states and records, 40 rings, 8 page pools), not by layer.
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

/// Chunks of 256 keys a sliding row reads at most (a window of 1,024 keys starting at any offset in a chunk touches 5; the grid's bound is 6).
pub const LOCAL_PARTIALS: usize = 5;

/// The geometry of one attention instance: its query and KV heads and the log scaling of its global layers. [`Shape::SMALL`] is one
/// rank of the Small, [`Shape::MINI`] the Mini; the kernels are built for exactly these two.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape {
    pub nq: usize,
    pub nkv: usize,
    /// `n_floor` of `tau = 1 + alpha ln(max((p + 1) / n_floor, 1))` (global layers): the config's `log_scaling_n_floor`.
    pub log_floor: f64,
    /// `alpha` of the same formula: the config's `log_scaling_alpha`.
    pub log_alpha: f64,
}

impl Shape {
    /// One tensor-parallel rank of the Small: 12 query heads over 2 KV heads, `n_floor` 128,000.
    pub const SMALL: Shape = Shape { nq: N_Q_HEADS, nkv: N_KV_HEADS, log_floor: 128_000.0, log_alpha: 0.1 };
    /// The Mini at TP1: 24 query heads over 8 KV heads, `n_floor` 8,192.
    pub const MINI: Shape = Shape { nq: 24, nkv: 8, log_floor: 8_192.0, log_alpha: 0.1 };

    /// Query heads a KV head serves.
    pub const fn grp(&self) -> usize {
        self.nq / self.nkv
    }
    /// bf16 elements of the q (and gate, and output) row.
    pub const fn q_row(&self) -> usize {
        self.nq * HEAD_DIM
    }
    /// Channels of K (or of V): the KV heads side by side.
    pub const fn kv_dim(&self) -> usize {
        self.nkv * HEAD_DIM
    }
    /// bf16 elements of one row of K and V (K heads, then V heads): a step's k/v row, a ring row, a raw record, a conv-state tap.
    pub const fn kv_row(&self) -> usize {
        2 * self.kv_dim()
    }
    /// Bytes of a conv-state slot: 3 taps of a K/V row (Small 3,072, Mini 12,288).
    pub const fn slot_bytes(&self) -> usize {
        CONV_TAPS * self.kv_row() * 2
    }
    /// Bytes of one row's bias table: every query head x 1,024 distances, bf16 (Small 24,576, Mini 49,152).
    pub const fn bias_row_bytes(&self) -> usize {
        self.nq * REL_EXTENT * 2
    }
    /// Bytes of one chunk partial: every query head's `(m, l)` and `o[128]` in fp32 (Small 6,240, Mini 12,480).
    pub const fn partial_bytes(&self) -> usize {
        self.nq * (8 + HEAD_DIM * 4)
    }
    /// Bytes of one int8 page of K (or of V): [`PAGE_TOKENS`] tokens of `nkv` heads x 128 values and one exponent byte a (token, head)
    /// (Small 66,048, Mini 264,192).
    pub const fn page_bytes(&self) -> usize {
        PAGE_TOKENS * self.nkv * (HEAD_DIM + 1)
    }
    /// Offset of a page's exponent bytes (after the values).
    pub const fn page_exp_offset(&self) -> usize {
        PAGE_TOKENS * self.nkv * HEAD_DIM
    }
    /// Bytes of one layer's page: K and V (Mini 528,384).
    pub const fn layer_page_bytes(&self) -> usize {
        2 * self.page_bytes()
    }
    /// int8 KV bytes a token costs one layer (Small 516, Mini 2,064): 8 global visits cost the Mini 16,512 a token.
    pub const fn kv8_token_bytes(&self) -> usize {
        2 * self.nkv * (HEAD_DIM + 1)
    }
    /// The row block sizes the kernels are built for (whole m16 tiles of (row, query head) pairs within the shared-memory limit).
    pub const fn row_blocks(&self) -> [usize; 2] {
        if self.grp() == 6 {
            [8, 16]
        } else {
            [16, 32]
        }
    }
    /// The row block of a call of `rows` rows: the smaller for decode-sized calls (up to 128 rows), the larger for prefill.
    pub const fn default_rb(&self, rows: usize) -> usize {
        let b = self.row_blocks();
        if rows > 128 {
            b[1]
        } else {
            b[0]
        }
    }
    /// Panics unless this is one of the two shapes the kernels are built for.
    pub fn assert_supported(&self) {
        let ok = (self.nq, self.nkv) == (N_Q_HEADS, N_KV_HEADS) || (self.nq, self.nkv) == (24, 8);
        assert!(ok && self.log_floor > 0.0, "inkling2_attn: no kernel for {self:?} (12 / 2 or 24 / 8 heads)");
    }
}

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
    nkv: i32,
    grp: i32,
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
    log_floor: f64,
    log_alpha: f64,
}

impl Args {
    fn new(rows: &Rows, shape: Shape) -> Self {
        shape.assert_supported();
        let null = core::ptr::null_mut::<c_void>();
        Args {
            rows: rows.rows as i32,
            global: 0,
            fold: 0,
            chunk_bound: 0,
            nkv: shape.nkv as i32,
            grp: shape.grp() as i32,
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
            log_floor: shape.log_floor,
            log_alpha: shape.log_alpha,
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

    /// [`Rows::upload_on`] with the row block [`Shape::default_rb`] of `shape` (the Mini's is 16 or 32).
    pub fn upload_for(&mut self, shape: Shape, slots: &[i32], pos: &[i32], st: &Stream) -> Result<(), CudaError> {
        self.upload_rb(slots, pos, shape.default_rb(pos.len()), st)
    }

    /// [`Rows::upload_on`] with an explicit row block (the bits do not depend on it; [`attention`] checks it against the shape: 8 or
    /// 16 at the Small's, 16 or 32 at the Mini's).
    pub fn upload_rb(&mut self, slots: &[i32], pos: &[i32], rb: usize, st: &Stream) -> Result<(), CudaError> {
        let n = pos.len();
        assert!(n > 0 && slots.len() == n, "inkling2_attn Rows needs one slot and one position per row");
        assert!(n <= self.capacity(), "inkling2_attn Rows of capacity {} given {n} rows", self.capacity());
        assert!(matches!(rb, 8 | 16 | 32), "inkling2_attn row block of {rb} (8, 16 or 32)");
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

    /// The launch bounds the rows as last uploaded give (plus any [`Rows::set_bounds`] floor): `(row blocks, global chunks)`. A captured
    /// graph bakes these into its grids.
    pub fn bounds(&self) -> (usize, usize) {
        (self.blocks, self.chunk_bound[1])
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

/// One layer's (one visit's) conv state of the K and V streams: per slot the raw inputs at the 3 positions before the slot's next row,
/// oldest first, `[slots][3][kv_row]` bf16 (K | V; Small 512 elements a tap, Mini 2,048). Zero at a sequence's start.
#[derive(Debug)]
pub struct ConvState {
    pub buf: DevBuf,
    pub slots: usize,
    pub shape: Shape,
}

impl ConvState {
    /// Bytes a Small slot holds (the Mini's is [`Shape::slot_bytes`], 12,288).
    pub const SLOT_BYTES: usize = CONV_TAPS * KV_ROW * 2;

    /// A Small conv state.
    pub fn new(slots: usize) -> Result<Self, CudaError> {
        Self::with_shape(Shape::SMALL, slots)
    }

    pub fn with_shape(shape: Shape, slots: usize) -> Result<Self, CudaError> {
        shape.assert_supported();
        Ok(ConvState { buf: DevBuf::zeroed(slots * shape.slot_bytes())?, slots, shape })
    }

    /// Bytes a slot holds.
    pub fn slot_bytes(&self) -> usize {
        self.shape.slot_bytes()
    }

    /// Zeroes slot `s` (a new sequence), in stream order.
    pub fn reset_slot(&mut self, s: usize, st: &Stream) -> Result<(), CudaError> {
        assert!(s < self.slots);
        let b = self.slot_bytes();
        self.buf.memset_range_async(s * b, b, 0, st)
    }
}

/// One local layer's (one sliding visit's) ring: per slot `rows` positions of k/v, `[slots][rows][kv_row]` bf16, position `p` at row
/// `p mod rows`.
#[derive(Debug)]
pub struct Ring {
    pub buf: DevBuf,
    pub slots: usize,
    pub rows: usize,
    pub shape: Shape,
}

impl Ring {
    /// Bytes of a Small ring of `slots` slots of `rows` rows.
    pub const fn bytes_for(slots: usize, rows: usize) -> usize {
        Self::bytes_for_shape(Shape::SMALL, slots, rows)
    }

    pub const fn bytes_for_shape(shape: Shape, slots: usize, rows: usize) -> usize {
        slots * rows * shape.kv_row() * 2
    }

    /// A Small ring of [`RING_ROWS`] rows a slot.
    pub fn new(slots: usize) -> Result<Self, CudaError> {
        Self::with_rows(slots, RING_ROWS)
    }

    /// A Small ring of `rows` rows a slot: at least the window plus the widest verify window less one.
    pub fn with_rows(slots: usize, rows: usize) -> Result<Self, CudaError> {
        Self::with_rows_for(Shape::SMALL, slots, rows)
    }

    /// A ring of [`RING_ROWS`] rows a slot at `shape` (the Mini's: 1,031 rows of 4,096 B = 4,222,976 B a slot; 40 sliding visits make
    /// the spec's 168,919,040 B).
    pub fn new_for(shape: Shape, slots: usize) -> Result<Self, CudaError> {
        Self::with_rows_for(shape, slots, RING_ROWS)
    }

    pub fn with_rows_for(shape: Shape, slots: usize, rows: usize) -> Result<Self, CudaError> {
        shape.assert_supported();
        assert!(rows >= WINDOW, "inkling2_attn ring of {rows} rows (the window is {WINDOW})");
        Ok(Ring { buf: DevBuf::zeroed(Self::bytes_for_shape(shape, slots, rows))?, slots, rows, shape })
    }
}

/// The step's buffers: the q rows after the prologue, the relative-bias tables, the k/v rows, and the chunk partials of
/// [`Mode::Partial`]. It carries the [`Shape`] every call of the step uses.
#[derive(Debug)]
pub struct Scratch {
    q_hat: DevBuf,
    bias: DevBuf,
    kv_hat: DevBuf,
    part_ml: DevBuf,
    part_o: DevBuf,
    rows: usize,
    part_cap: usize,
    shape: Shape,
}

impl Scratch {
    /// bf16 bias table of one Small row: 12 heads x 1,024 distances (24 KiB; [`Shape::bias_row_bytes`]).
    pub const BIAS_ROW_BYTES: usize = N_Q_HEADS * REL_EXTENT * 2;
    /// One Small chunk partial: 12 query heads of `(m, l)` and `o[128]`, fp32 ([`Shape::partial_bytes`]).
    pub const PARTIAL_BYTES: usize = N_Q_HEADS * (8 + HEAD_DIM * 4);

    /// A Small scratch.
    pub fn new(rows: usize, part_cap: usize) -> Result<Self, CudaError> {
        Self::with_shape(Shape::SMALL, rows, part_cap)
    }

    pub fn with_shape(shape: Shape, rows: usize, part_cap: usize) -> Result<Self, CudaError> {
        shape.assert_supported();
        assert!(rows > 0, "inkling2_attn scratch of no rows");
        Ok(Scratch {
            q_hat: DevBuf::alloc(rows * shape.q_row() * 2)?,
            bias: DevBuf::alloc(rows * shape.bias_row_bytes())?,
            kv_hat: DevBuf::alloc(rows * shape.kv_row() * 2)?,
            part_ml: DevBuf::alloc(part_cap.max(1) * shape.nq * 8)?,
            part_o: DevBuf::alloc(part_cap.max(1) * shape.nq * HEAD_DIM * 4)?,
            rows,
            part_cap,
            shape,
        })
    }

    /// Bytes [`Scratch::new`] allocates.
    pub const fn bytes_for(rows: usize, part_cap: usize) -> usize {
        Self::bytes_for_shape(Shape::SMALL, rows, part_cap)
    }

    /// Bytes [`Scratch::with_shape`] allocates.
    pub const fn bytes_for_shape(shape: Shape, rows: usize, part_cap: usize) -> usize {
        let p = if part_cap == 0 { 1 } else { part_cap };
        rows * (shape.q_row() * 2 + shape.bias_row_bytes() + shape.kv_row() * 2) + p * shape.partial_bytes()
    }

    /// Partials a decode-sized call of `rows` rows at positions below `max_context` needs on a global layer (the larger kind).
    ///
    /// The larger kind is a global row's chunks of 512 at a context past 2,048 and a sliding row's up to 5 chunks of 256 (a window of 1,024 keys
    /// starting anywhere in a chunk) below it: at a context of 2,048 or less a sliding row needs more than a global one, and a graph bakes the
    /// attention mode from the positions it was captured at, so the bound must hold for every position a replay can meet.
    pub const fn partials_for(rows: usize, max_context: usize) -> usize {
        let global = max_context.div_ceil(CHUNK_GLOBAL);
        rows * if global > LOCAL_PARTIALS { global } else { LOCAL_PARTIALS }
    }

    pub fn shape(&self) -> Shape {
        self.shape
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn part_cap(&self) -> usize {
        self.part_cap
    }

    /// The step's k/v rows after the prologue, `[rows][kv_row]` bf16.
    pub fn kv_hat(&self) -> &DevBuf {
        &self.kv_hat
    }

    /// The q rows after the prologue, `[rows][nq][128]` bf16.
    pub fn q_hat(&self) -> &DevBuf {
        &self.q_hat
    }

    /// The relative-bias tables, `[rows][nq][1024]` bf16, by key: entry `j` of a row at position `p` is the bias of the key in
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

/// The int8 KV of a Small global layer (`--kv-dtype int8` pages of [`kv8`]: the Nemotron format at the same 2 KV heads x 128).
pub fn new_global_kv(n_blocks: usize) -> Result<NemoKv, CudaError> {
    NemoKv::new_typed(n_blocks, KvDtype::Int8)
}

/// The int8 pages of one global layer (one global visit) at any [`Shape`]: K and V pools of `n_blocks` pages of [`PAGE_TOKENS`]
/// tokens, `[page][256 tokens][nkv][128]` int8 then `[256][nkv]` exponent bytes (`csrc/inkling2_kv8_mini.cuh`). At [`Shape::SMALL`]
/// the bytes are those of [`new_global_kv`]; at [`Shape::MINI`] a page is 264,192 bytes.
#[derive(Debug)]
pub struct PagedKv {
    pub k: DevBuf,
    pub v: DevBuf,
    pub n_blocks: usize,
    pub shape: Shape,
}

impl PagedKv {
    /// Zeroed pools (a never-written tail of a page hashes the same in every run).
    pub fn new(shape: Shape, n_blocks: usize) -> Result<Self, CudaError> {
        shape.assert_supported();
        let bytes = n_blocks * shape.page_bytes();
        Ok(PagedKv { k: DevBuf::zeroed(bytes)?, v: DevBuf::zeroed(bytes)?, n_blocks, shape })
    }

    /// Bytes of both pools.
    pub fn bytes(&self) -> usize {
        2 * self.n_blocks * self.shape.page_bytes()
    }
}

/// Where a layer's K/V live.
pub enum Kv<'a> {
    Local(&'a Ring),
    /// The Small's int8 pages (the Nemotron pool type).
    Global(&'a NemoKv, &'a BlockTable),
    /// int8 pages at any [`Shape`] ([`PagedKv`]).
    Paged(&'a PagedKv, &'a BlockTable),
}

impl Kv<'_> {
    fn kind(&self) -> LayerKind {
        match self {
            Kv::Local(_) => LayerKind::Local,
            Kv::Global(..) | Kv::Paged(..) => LayerKind::Global,
        }
    }

    /// The shape of the layer's state.
    pub fn shape(&self) -> Shape {
        match self {
            Kv::Local(ring) => ring.shape,
            Kv::Global(..) => Shape::SMALL,
            Kv::Paged(kv, _) => kv.shape,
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
            Kv::Paged(kv, table) => {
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
/// each row into `rec` (`[rows][kv_row]` bf16: the window record [`conv_commit`] reads), and on a global layer the K/V into the int8
/// pages at each row's position (the pages must be in the table). Reads `conv` (not written). The shape is `scratch`'s; `conv` and
/// `kv` must be of it. Launches on `st`.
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
    let shape = scratch.shape;
    assert!(n > 0 && n <= scratch.rows, "inkling2_attn prologue of {n} rows on a scratch of {}", scratch.rows);
    assert_eq!(w.kind, kv.kind(), "inkling2_attn prologue: weights and KV of different layer kinds");
    assert!(conv.shape == shape && kv.shape() == shape, "inkling2_attn prologue: scratch, conv state and KV of different shapes");
    assert!(rec.bytes() >= n * shape.kv_row() * 2, "inkling2_attn prologue: record buffer too small");
    if let Some(&m) = rows.host_slot.iter().max() {
        assert!((m as usize) < conv.slots, "inkling2_attn prologue: slot {m} past the conv state's {}", conv.slots);
    }
    let mut a = Args::new(rows, shape);
    kv.fill(&mut a);
    a.q = proj.q.check(n, shape.q_row(), "q");
    a.ld_q = i(proj.q.ld);
    a.r = proj.r.check(n, shape.nq * D_REL, "r");
    a.ld_r = i(proj.r.ld);
    a.k_raw = proj.k.check(n, shape.kv_dim(), "k");
    a.ld_k = i(proj.k.ld);
    a.v_raw = proj.v.check(n, shape.kv_dim(), "v");
    a.ld_v = i(proj.v.ld);
    if w.kind == LayerKind::Global {
        let (dk, dv) = (proj.dyn_k.expect("global layers need dyn_k"), proj.dyn_v.expect("global layers need dyn_v"));
        a.dyn_k = dk.check(n, shape.nkv * 4, "dyn_k");
        a.ld_dk = i(dk.ld);
        a.dyn_v = dv.check(n, shape.nkv * 4, "dyn_v");
        a.ld_dv = i(dv.ld);
    }
    for (b, need, what) in [
        (w.q_scale, shape.q_row(), "q_scale"),
        (w.r_scale, shape.nq * D_REL, "r_scale"),
        (w.rel_proj, D_REL * REL_EXTENT, "rel_proj"),
        (w.k_conv, 4 * shape.kv_dim(), "k_conv"),
        (w.v_conv, 4 * shape.kv_dim(), "v_conv"),
    ] {
        assert!(b.bytes() >= need * 2, "inkling2_attn {what}: {} bytes, need {}", b.bytes(), need * 2);
    }
    a.q_scale = w.q_scale.ptr();
    a.r_scale = w.r_scale.ptr();
    a.rel_proj = w.rel_proj.ptr();
    a.k_w = w.k_conv.ptr();
    a.v_w = w.v_conv.ptr();
    a.conv = conv.buf.ptr();
    a.conv_ld = i(CONV_TAPS * shape.kv_row());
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

/// Attention of one layer's step after its [`prologue`]: `out` `[rows][ld_out]` bf16 (columns `0..q_row` written, the query heads'
/// gated outputs ready for the `wo` GEMM). `proj` supplies the gate and the sink; local layers read the ring (positions before each
/// slot's first row) and the step's k/v rows, global layers the pages. The plan's row block ([`Rows::upload_for`]) must be one of
/// [`Shape::row_blocks`]. Launches on `st`.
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
    let shape = scratch.shape;
    let kind = kv.kind();
    assert!(n > 0 && n <= scratch.rows, "inkling2_attn attention of {n} rows on a scratch of {}", scratch.rows);
    assert!(kv.shape() == shape, "inkling2_attn attention: scratch and KV of different shapes");
    assert!(
        shape.row_blocks().contains(&rows.rb),
        "inkling2_attn attention: row block {} at {} query / {} KV heads (one of {:?})",
        rows.rb,
        shape.nq,
        shape.nkv,
        shape.row_blocks()
    );
    assert!(ld_out >= shape.q_row() && out.bytes() >= ((n - 1) * ld_out + shape.q_row()) * 2, "inkling2_attn attention: output too small");
    let mode = mode.unwrap_or_else(|| auto_mode(rows, kind, scratch));
    if mode == Mode::Partial {
        assert!(
            rows.partials(kind) <= scratch.part_cap,
            "inkling2_attn attention: {} partials on a scratch of {}",
            rows.partials(kind),
            scratch.part_cap
        );
    }
    let mut a = Args::new(rows, shape);
    kv.fill(&mut a);
    a.fold = (mode == Mode::Fold) as i32;
    a.chunk_bound = i(rows.chunk_bound[Rows::kind_idx(kind)]);
    a.gate = proj.gate.check(n, shape.q_row(), "gate");
    a.ld_gate = i(proj.gate.ld);
    a.sink = proj.sink.check(n, shape.nq, "sink");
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
    assert!(ring.shape == scratch.shape, "inkling2_attn ring_write: scratch and ring of different shapes");
    let mut a = Args::new(rows, ring.shape);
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
    let shape = conv.shape;
    assert!(rec.bytes() >= rows.rows * shape.kv_row() * 2, "inkling2_attn conv_commit: record buffer too small");
    let mut a = Args::new(rows, shape);
    a.rec = rec.ptr();
    a.conv = conv.buf.ptr();
    a.conv_ld = i(CONV_TAPS * shape.kv_row());
    if let Some(k) = keep {
        assert!(k.bytes() >= rows.rows * 4, "inkling2_attn conv_commit: keep holds fewer than one i32 a row");
        a.keep = k.ptr();
    }
    CudaError::check(unsafe { ffi::gb_i2_conv_commit(&a as *const Args as *const c_void, st.raw()) })
}

/// The (window record, conv state) device addresses of every layer (every visit), for [`conv_commit_layers`]: 16 bytes a layer. The
/// buffers must outlive it (device allocations never move).
pub struct KvCommitTable {
    tab: DevBuf,
    layers: usize,
    min_rec_bytes: usize,
    shape: Shape,
}

impl KvCommitTable {
    pub fn new(layers: &[(&DevBuf, &ConvState)]) -> Result<Self, CudaError> {
        let shape = layers.first().map_or(Shape::SMALL, |(_, c)| c.shape);
        assert!(layers.iter().all(|(_, c)| c.shape == shape), "inkling2_attn KvCommitTable: conv states of different shapes");
        let mut b = Vec::with_capacity(layers.len() * 16);
        for (rec, conv) in layers {
            b.extend((rec.ptr() as usize as u64).to_le_bytes());
            b.extend((conv.buf.ptr() as usize as u64).to_le_bytes());
        }
        Ok(Self {
            tab: DevBuf::from_slice(&b)?,
            layers: layers.len(),
            min_rec_bytes: layers.iter().map(|(r, _)| r.bytes()).min().unwrap_or(0),
            shape,
        })
    }

    pub fn layers(&self) -> usize {
        self.layers
    }
}

/// [`conv_commit`] for every layer of `table` in one launch (one row plan and one `keep` for all of them): each layer's conv state becomes what its
/// own [`conv_commit`] gives.
pub fn conv_commit_layers(rows: &Rows, table: &KvCommitTable, keep: Option<&DevBuf>, st: &Stream) -> Result<(), CudaError> {
    let shape = table.shape;
    assert!(table.min_rec_bytes >= rows.rows * shape.kv_row() * 2, "inkling2_attn conv_commit_layers: a record buffer is too small");
    let mut a = Args::new(rows, shape);
    a.conv_ld = i(CONV_TAPS * shape.kv_row());
    if let Some(k) = keep {
        assert!(k.bytes() >= rows.rows * 4, "inkling2_attn conv_commit_layers: keep holds fewer than one i32 a row");
        a.keep = k.ptr();
    }
    CudaError::check(unsafe {
        ffi::gb_i2_conv_commit_layers(&a as *const Args as *const c_void, table.tab.ptr(), table.layers as i32, st.raw())
    })
}

/// The attention state of a looped model, sized by VISIT: a layer that runs in several passes has a separate state in each (spec
/// section 6: pages and rings are owned by `(slot, visit)`, the weights are shared). `kinds[v]` is visit `v`'s layer kind; every visit
/// has a [`ConvState`] and a window record, a sliding visit a [`Ring`], a global visit a [`PagedKv`] pool. Nothing here is indexed by
/// layer; the Mini's 48 visits are 8 global and 40 sliding.
pub struct VisitState {
    shape: Shape,
    kinds: Vec<LayerKind>,
    conv: Vec<ConvState>,
    rec: Vec<DevBuf>,
    rings: Vec<Ring>,
    pages: Vec<PagedKv>,
    /// Index of visit `v` in `rings` (sliding visits) or `pages` (global visits).
    slot_of: Vec<usize>,
    commit: KvCommitTable,
}

impl VisitState {
    /// State for `kinds.len()` visits and `slots` slots: rings of `ring_rows` rows, `kv_blocks` int8 pages a global visit, a window
    /// record of `record_rows` rows a visit (the widest call whose conv state is committed after acceptance: 8 for a verify window).
    pub fn new(
        shape: Shape,
        kinds: &[LayerKind],
        slots: usize,
        ring_rows: usize,
        kv_blocks: usize,
        record_rows: usize,
    ) -> Result<Self, CudaError> {
        let (mut conv, mut rec, mut rings, mut pages, mut slot_of) = (vec![], vec![], vec![], vec![], vec![]);
        for &k in kinds {
            conv.push(ConvState::with_shape(shape, slots)?);
            rec.push(DevBuf::zeroed(record_rows * shape.kv_row() * 2)?);
            match k {
                LayerKind::Local => {
                    slot_of.push(rings.len());
                    rings.push(Ring::with_rows_for(shape, slots, ring_rows)?);
                }
                LayerKind::Global => {
                    slot_of.push(pages.len());
                    pages.push(PagedKv::new(shape, kv_blocks)?);
                }
            }
        }
        let pairs: Vec<(&DevBuf, &ConvState)> = rec.iter().zip(&conv).collect();
        let commit = KvCommitTable::new(&pairs)?;
        Ok(VisitState { shape, kinds: kinds.to_vec(), conv, rec, rings, pages, slot_of, commit })
    }

    /// Bytes [`VisitState::new`] allocates (the commit table's 16 bytes a visit excluded).
    pub fn bytes_for(shape: Shape, kinds: &[LayerKind], slots: usize, ring_rows: usize, kv_blocks: usize, record_rows: usize) -> usize {
        kinds
            .iter()
            .map(|k| {
                slots * shape.slot_bytes()
                    + record_rows * shape.kv_row() * 2
                    + match k {
                        LayerKind::Local => Ring::bytes_for_shape(shape, slots, ring_rows),
                        LayerKind::Global => kv_blocks * shape.layer_page_bytes(),
                    }
            })
            .sum()
    }

    pub fn shape(&self) -> Shape {
        self.shape
    }

    /// Visits.
    pub fn len(&self) -> usize {
        self.kinds.len()
    }

    pub fn is_empty(&self) -> bool {
        self.kinds.is_empty()
    }

    pub fn kind(&self, v: usize) -> LayerKind {
        self.kinds[v]
    }

    /// Sliding visits (rings) and global visits (page pools).
    pub fn counts(&self) -> (usize, usize) {
        (self.rings.len(), self.pages.len())
    }

    pub fn conv(&self, v: usize) -> &ConvState {
        &self.conv[v]
    }

    pub fn conv_mut(&mut self, v: usize) -> &mut ConvState {
        &mut self.conv[v]
    }

    /// Visit `v`'s window record `[record_rows][kv_row]` (written by its prologue, read by the conv commit).
    pub fn rec(&self, v: usize) -> &DevBuf {
        &self.rec[v]
    }

    /// The ring of sliding visit `v`.
    pub fn ring(&self, v: usize) -> Option<&Ring> {
        (self.kinds[v] == LayerKind::Local).then(|| &self.rings[self.slot_of[v]])
    }

    /// The page pool of global visit `v`.
    pub fn pages(&self, v: usize) -> Option<&PagedKv> {
        (self.kinds[v] == LayerKind::Global).then(|| &self.pages[self.slot_of[v]])
    }

    /// The ring of sliding visit `v`, for the prefix cache's snapshot and restore copies.
    pub fn ring_mut(&mut self, v: usize) -> Option<&mut Ring> {
        (self.kinds[v] == LayerKind::Local).then(|| &mut self.rings[self.slot_of[v]])
    }

    /// The page pool of global visit `v`, for the prefix cache's copy of a partial page.
    pub fn pages_mut(&mut self, v: usize) -> Option<&mut PagedKv> {
        (self.kinds[v] == LayerKind::Global).then(|| &mut self.pages[self.slot_of[v]])
    }

    /// Visit `v`'s KV as the kernels take it (`table` is the block table every global visit shares).
    pub fn kv<'a>(&'a self, v: usize, table: &'a BlockTable) -> Kv<'a> {
        match self.kinds[v] {
            LayerKind::Local => Kv::Local(&self.rings[self.slot_of[v]]),
            LayerKind::Global => Kv::Paged(&self.pages[self.slot_of[v]], table),
        }
    }

    /// The [`prologue`] of visit `v` with its conv state, KV and record.
    #[allow(clippy::too_many_arguments)]
    pub fn prologue(
        &mut self,
        v: usize,
        w: &LayerWeights,
        proj: &Proj,
        rows: &Rows,
        table: &BlockTable,
        scratch: &mut Scratch,
        st: &Stream,
    ) -> Result<(), CudaError> {
        let kv = match self.kinds[v] {
            LayerKind::Local => Kv::Local(&self.rings[self.slot_of[v]]),
            LayerKind::Global => Kv::Paged(&self.pages[self.slot_of[v]], table),
        };
        prologue(w, proj, rows, &self.conv[v], &kv, scratch, &mut self.rec[v], st)
    }

    /// The [`attention`] of visit `v` after its prologue.
    #[allow(clippy::too_many_arguments)]
    pub fn attention(
        &self,
        v: usize,
        proj: &Proj,
        rows: &Rows,
        table: &BlockTable,
        scratch: &mut Scratch,
        mode: Option<Mode>,
        out: &mut DevBuf,
        ld_out: usize,
        st: &Stream,
    ) -> Result<(), CudaError> {
        attention(proj, rows, &self.kv(v, table), scratch, mode, out, ld_out, st)
    }

    /// The [`ring_write`] of sliding visit `v` after its attention (a global visit writes its pages in the prologue: nothing to do).
    pub fn ring_write(&mut self, v: usize, rows: &Rows, scratch: &Scratch, st: &Stream) -> Result<(), CudaError> {
        match self.kinds[v] {
            LayerKind::Local => ring_write(rows, scratch, &mut self.rings[self.slot_of[v]], st),
            LayerKind::Global => Ok(()),
        }
    }

    /// [`conv_commit`] of visit `v` alone.
    pub fn commit_visit(&mut self, v: usize, rows: &Rows, keep: Option<&DevBuf>, st: &Stream) -> Result<(), CudaError> {
        conv_commit(rows, &self.rec[v], keep, &mut self.conv[v], st)
    }

    /// [`conv_commit_layers`]: every visit's conv state advances in one launch.
    pub fn commit(&self, rows: &Rows, keep: Option<&DevBuf>, st: &Stream) -> Result<(), CudaError> {
        conv_commit_layers(rows, &self.commit, keep, st)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn args_layout_matches_the_kernel_struct() {
        // every field's offset: csrc/inkling2_attn.cu `static_assert`s the same table against its `struct Args`, so a field added on one side
        // only, or reordered, fails a build of one side or this test
        macro_rules! at { ($($f:ident = $o:expr),* $(,)?) => { $( assert_eq!(core::mem::offset_of!(Args, $f), $o, stringify!($f)); )* }; }
        at!(rows = 0, global = 4, fold = 8, chunk_bound = 12, nkv = 16, grp = 20, slot = 24, pos = 32, plan = 40, q = 48, r = 56, gate = 64, sink = 72,
            k_raw = 80, v_raw = 88, dyn_k = 96, dyn_v = 104, ld_q = 112, ld_r = 116, ld_gate = 120, ld_sink = 124, ld_k = 128, ld_v = 132,
            ld_dk = 136, ld_dv = 140, q_scale = 144, r_scale = 152, rel_proj = 160, k_w = 168, v_w = 176, conv = 184, conv_ld = 192,
            ring_rows = 196, ring = 200, kc = 208, vc = 216, table = 224, max_blocks = 232, part_cap = 236, q_hat = 240, bias = 248,
            kv_hat = 256, rec = 264, part_ml = 272, part_o = 280, out = 288, ld_out = 296, keep = 304, log_floor = 312, log_alpha = 320);
        assert_eq!(core::mem::size_of::<Args>(), 328);
    }

    #[test]
    fn shapes_give_the_spec_sizes() {
        let (s, m) = (Shape::SMALL, Shape::MINI);
        assert_eq!((s.q_row(), s.kv_row(), s.slot_bytes(), s.bias_row_bytes(), s.partial_bytes()), (Q_ROW, KV_ROW, 3_072, 24_576, 6_240));
        assert_eq!((m.q_row(), m.kv_row(), m.slot_bytes(), m.bias_row_bytes(), m.partial_bytes()), (3_072, 2_048, 12_288, 49_152, 12_480));
        assert_eq!(ConvState::SLOT_BYTES, s.slot_bytes());
        assert_eq!(Scratch::BIAS_ROW_BYTES, s.bias_row_bytes());
        assert_eq!(Scratch::PARTIAL_BYTES, s.partial_bytes());
        // the Small's page is the Nemotron page; the Mini's is 264,192 bytes (the memory-fit notes: 528,384 a layer page, 16,512 a token over 8 visits)
        assert_eq!((s.page_bytes(), s.page_exp_offset()), (kv8::PAGE_BYTES, kv8::EXP_OFF));
        assert_eq!((m.page_bytes(), m.page_exp_offset(), m.layer_page_bytes()), (264_192, 262_144, 528_384));
        assert_eq!((s.kv8_token_bytes(), m.kv8_token_bytes(), 8 * m.kv8_token_bytes()), (516, 2_064, 16_512));
        assert_eq!(40 * Ring::bytes_for_shape(m, 1, RING_ROWS), 168_919_040);
        // a 4,096-row chunk's bias tables: 192 MiB at the Mini
        assert_eq!(4096 * m.bias_row_bytes(), 192 << 20);
        assert_eq!((s.row_blocks(), m.row_blocks()), ([8, 16], [16, 32]));
        assert_eq!((m.default_rb(8), m.default_rb(129), s.default_rb(8), s.default_rb(129)), (16, 32, 8, 16));
        for sh in [s, m] {
            // whole m16 tiles of (row, query head) pairs at both row blocks
            assert!(sh.row_blocks().iter().all(|rb| rb * sh.grp() % 16 == 0));
        }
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
