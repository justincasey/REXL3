//! `bf16_linear_bf16_in` (`csrc/inkling2_linear.cu`): `y [m, n] = x [m, k] @ w [n, k]^T` with bf16 `x` and `w`, fp32 accumulation on
//! the bf16 tensor cores, one output rounding (NUMERICS U3). The K order is fixed by `k` alone ([`segments`]); the decode (narrow) and
//! prefill (wide) kernels compute the same per-element sum, so a row's bits do not depend on the row count, its neighbours or the kernel.
//!
//! Layouts: `x` bf16 `[m, ldx]` (the first `k` columns used), `w` bf16 `[n, k]` row-major (the checkpoint's `[out, in]`; a TP slice is a
//! contiguous row range, or a column slice copied out at load), `y` `[m, ldy]` per [`LinOut`]. Constraints: `k % 32 == 0`,
//! `ldx % 8 == 0`, 16-byte aligned `x` and `w`. No scratch.
#![allow(clippy::too_many_arguments)]

use super::{check, INVALID};
use crate::rt::{CudaError, DevBuf, Stream};

mod ffi {
    use core::ffi::c_void;
    crate::launchers! {
        pub fn gb_inkling2_lin_segments(k: i32) -> i32;
        pub fn gb_pdl_set_mask(mask: i32) -> i32;
        pub fn gb_inkling2_lab_spin(cycles: i64, stream: *mut c_void) -> i32;
        pub fn gb_inkling2_l2_warm(p: *const c_void, bytes: i64, stream: *mut c_void) -> i32;
        pub fn gb_inkling2_lin(
            x: *const c_void,
            ldx: i32,
            w: *const c_void,
            y: *mut c_void,
            ldy: i32,
            m: i32,
            k: i32,
            n: i32,
            mode: i32,
            cap: f32,
            col_base: i32,
            valid: i32,
            wide: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_inkling2_lin_i8(
            x: *const c_void,
            ldx: i32,
            wq: *const c_void,
            ws: *const c_void,
            y: *mut c_void,
            ldy: i32,
            m: i32,
            k: i32,
            n: i32,
            mode: i32,
            cap: f32,
            col_base: i32,
            valid: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_inkling2_dequant_i8(wq: *const c_void, ws: *const c_void, out: *mut c_void, n: i32, k: i32, stream: *mut c_void) -> i32;
    }
}

/// The families of launches that carry the programmatic-dependent-launch attribute (`csrc/pdl.cuh`, mask bits): 4 the routed MoE decode chain, 8 Inkling
/// 2's dense decode chain (narrow linears, mix, conv, attention, router select, vocabulary, all-reduce sum). A launch with the attribute may start while
/// its predecessor runs; every such kernel waits for the predecessor (`griddepcontrol.wait`) before it reads or writes anything, so only the timing
/// changes, never a bit (the pin, spec, cache and chunk gates and the kernel tests with the mask on hold it).
pub const PDL_DECODE_CHAIN: i32 = 4 | 8;

/// Sets the PDL mask of the process to `mask` unless the environment names one (`REXL3_GLM_PDL`, which wins, `0` included). Call it before the
/// first launch: the mask is read once.
pub fn use_pdl_unless_env_says_otherwise(mask: i32) {
    if std::env::var_os("REXL3_GLM_PDL").is_none() {
        // SAFETY: a plain store of the mask word; no launch is in flight (the caller is a rank's constructor)
        unsafe { ffi::gb_pdl_set_mask(mask) };
    }
}

/// What the linear stores.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LinOut {
    /// bf16 `y` (every projection that feeds another op).
    Bf16,
    /// f32 `y`, unrounded (the router logits).
    F32,
    /// f32 holding `bf16(y)`: a TP rank's partial (`wo`), ready for the fp32 rank-order all-reduce.
    F32OfBf16,
    /// f32 `cap * tanh(y / cap)`, `-inf` where `col_base + col >= valid`: the unembed tail on a vocabulary shard (cap 30, col_base the
    /// shard's first global row, valid 200,058).
    F32Softcap { cap: f32, col_base: usize, valid: usize },
}

impl LinOut {
    fn bytes(self) -> usize {
        match self {
            LinOut::Bf16 => 2,
            _ => 4,
        }
    }
}

/// Which kernel runs: the default picks the 8-column narrow kernel up to 64 rows and the wide one above; all give the same bits (tests force
/// each).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinKernel {
    Auto,
    /// The 16-column narrow kernel (the default is the 8-column one, `NarrowThin`).
    Narrow,
    Wide,
    /// The narrow kernel with 8-column blocks.
    NarrowThin,
    /// The first wide kernel (the default one is the staged `lin_wide2_kernel` where k and its segments are multiples of 64).
    WideV1,
}

/// The K segments of a `k` (the summation order's only parameter): 8, 4, 2 or 1; 0 for a `k` the kernels do not take.
pub fn segments(k: usize) -> usize {
    unsafe { ffi::gb_inkling2_lin_segments(k as i32).max(0) as usize }
}

/// `y = x @ w^T` (see the module doc). Asynchronous on `st`.
pub fn linear(
    x: &DevBuf,
    ldx: usize,
    w: &DevBuf,
    y: &mut DevBuf,
    ldy: usize,
    m: usize,
    k: usize,
    n: usize,
    out: LinOut,
    st: &Stream,
) -> Result<(), CudaError> {
    linear_with(x, ldx, w, y, ldy, m, k, n, out, LinKernel::Auto, st)
}

/// [`linear`] with the kernel chosen.
pub fn linear_with(
    x: &DevBuf,
    ldx: usize,
    w: &DevBuf,
    y: &mut DevBuf,
    ldy: usize,
    m: usize,
    k: usize,
    n: usize,
    out: LinOut,
    kernel: LinKernel,
    st: &Stream,
) -> Result<(), CudaError> {
    if m == 0 {
        return Ok(());
    }
    if n == 0
        || k == 0
        || k % 32 != 0
        || ldx < k
        || ldx % 8 != 0
        || ldy < n
        || x.bytes() < ((m - 1) * ldx + k) * 2
        || w.bytes() < n * k * 2
        || y.bytes() < ((m - 1) * ldy + n) * out.bytes()
        || m > i32::MAX as usize / ldx.max(ldy)
    {
        return Err(INVALID);
    }
    let (mode, cap, col_base, valid) = match out {
        LinOut::Bf16 => (0, 0.0, 0, 0),
        LinOut::F32 => (1, 0.0, 0, 0),
        LinOut::F32OfBf16 => (2, 0.0, 0, 0),
        LinOut::F32Softcap { cap, col_base, valid } => (3, cap, col_base as i32, valid as i32),
    };
    let wide = match kernel {
        LinKernel::Auto => -1,
        LinKernel::Narrow => 0,
        LinKernel::Wide => 1,
        LinKernel::NarrowThin => 2,
        LinKernel::WideV1 => 3,
    };
    unsafe {
        check(ffi::gb_inkling2_lin(
            x.ptr(),
            ldx as i32,
            w.ptr(),
            y.ptr(),
            ldy as i32,
            m as i32,
            k as i32,
            n as i32,
            mode,
            cap,
            col_base,
            valid,
            wide,
            st.raw(),
        ))
    }
}

/// A plain BF16 linear's weight on the device: `[n, k]` bf16 row-major.
pub struct Bf16Linear {
    pub w: DevBuf,
    pub n: usize,
    pub k: usize,
}

impl Bf16Linear {
    /// From the bf16 bits `[n, k]` (a TP rank's row slice of the checkpoint tensor).
    pub fn new(w_bf16: &[u16], n: usize, k: usize) -> Result<Self, CudaError> {
        if w_bf16.len() != n * k || segments(k) == 0 {
            return Err(INVALID);
        }
        Ok(Self { w: DevBuf::from_slice(w_bf16)?, n, k })
    }

    /// From a device buffer the loader filled.
    pub fn from_device(w: DevBuf, n: usize, k: usize) -> Result<Self, CudaError> {
        if w.bytes() < n * k * 2 || segments(k) == 0 {
            return Err(INVALID);
        }
        Ok(Self { w, n, k })
    }

    /// `y [m, n] = x [m, k] @ w^T` with contiguous `x` and `y`.
    pub fn forward(&self, x: &DevBuf, y: &mut DevBuf, m: usize, out: LinOut, st: &Stream) -> Result<(), CudaError> {
        linear(x, self.k, &self.w, y, self.n, m, self.k, self.n, out, st)
    }
}

/// An MXINT8 linear's weight on the device ([`super::mxint8`]: int8 codes in the pair-interleaved layout, one scale byte per 32 `k`): `n * k` bytes of codes
/// and `n * k / 32` of scales, half the bf16 weight's bytes plus 3%.
pub struct Int8Linear {
    pub q: DevBuf,
    pub s: DevBuf,
    pub n: usize,
    pub k: usize,
    /// Unique among the weights of the process: what [`DequantCache`] tags its slots with.
    id: u64,
}

impl Int8Linear {
    /// Uploads quantized weights; `k % 64 == 0` and its K segments a multiple of 64 (the narrow int8 kernel's pairs).
    pub fn new(p: &super::mxint8::Packed) -> Result<Self, CudaError> {
        static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let seg = segments(p.k);
        if seg == 0 || p.k % 64 != 0 || (p.k / seg) % 64 != 0 || p.q.len() != p.n * p.k || p.s.len() != p.n * p.k / 32 {
            return Err(INVALID);
        }
        let id = NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(Self { q: DevBuf::from_slice(&p.q)?, s: DevBuf::from_slice(&p.s)?, n: p.n, k: p.k, id })
    }

    /// Device bytes of the codes and the scales.
    pub fn bytes(&self) -> usize {
        self.n * self.k + self.n * self.k / 32
    }
}

/// `y = x @ w^T` with MXINT8 weights: the narrow kernel at any row count; every output is [`linear`]'s on the dequantized weights (the bf16 bits
/// [`super::mxint8::dequantize`] gives), at every row count. Asynchronous on `st`. For a prefill chunk, [`dequantize_into`] and [`linear`] are faster.
pub fn linear_i8(
    x: &DevBuf,
    ldx: usize,
    w: &Int8Linear,
    y: &mut DevBuf,
    ldy: usize,
    m: usize,
    out: LinOut,
    st: &Stream,
) -> Result<(), CudaError> {
    if m == 0 {
        return Ok(());
    }
    let (n, k) = (w.n, w.k);
    if ldx < k
        || ldx % 8 != 0
        || ldy < n
        || x.bytes() < ((m - 1) * ldx + k) * 2
        || w.q.bytes() < n * k
        || w.s.bytes() < n * k / 32
        || y.bytes() < ((m - 1) * ldy + n) * out.bytes()
        || m > i32::MAX as usize / ldx.max(ldy)
    {
        return Err(INVALID);
    }
    let (mode, cap, col_base, valid) = match out {
        LinOut::Bf16 => (0, 0.0, 0, 0),
        LinOut::F32 => (1, 0.0, 0, 0),
        LinOut::F32OfBf16 => (2, 0.0, 0, 0),
        LinOut::F32Softcap { cap, col_base, valid } => (3, cap, col_base as i32, valid as i32),
    };
    unsafe {
        check(ffi::gb_inkling2_lin_i8(
            x.ptr(),
            ldx as i32,
            w.q.ptr(),
            w.s.ptr(),
            y.ptr(),
            ldy as i32,
            m as i32,
            k as i32,
            n as i32,
            mode,
            cap,
            col_base,
            valid,
            st.raw(),
        ))
    }
}

/// Writes the dequantized weights `[n, k]` bf16 row-major into `out` (at least `n * k * 2` bytes): the exact values [`linear_i8`] reads.
pub fn dequantize_into(w: &Int8Linear, out: &mut DevBuf, st: &Stream) -> Result<(), CudaError> {
    if out.bytes() < w.n * w.k * 2 {
        return Err(INVALID);
    }
    unsafe { check(ffi::gb_inkling2_dequant_i8(w.q.ptr(), w.s.ptr(), out.ptr(), w.n as i32, w.k as i32, st.raw())) }
}

/// A dense weight of the core as the engine holds it: bf16 `[n, k]`, or MXINT8 (half the bytes read from DRAM; a decode step is bound by them).
pub enum Weight {
    Bf16(DevBuf),
    Int8(Int8Linear),
}

impl Weight {
    /// Device bytes the weight holds.
    pub fn bytes(&self) -> usize {
        match self {
            Weight::Bf16(b) => b.bytes(),
            Weight::Int8(f) => f.bytes(),
        }
    }

    /// The buffer a decode window's L2 warm loads the first bytes of (the codes of an MXINT8 weight).
    pub fn warm_buf(&self) -> &DevBuf {
        match self {
            Weight::Bf16(b) => b,
            Weight::Int8(f) => &f.q,
        }
    }

    /// Whether the weight holds at least `n` rows of `k` (a bf16 buffer by its bytes, an MXINT8 weight by its shape).
    pub fn holds(&self, n: usize, k: usize) -> bool {
        match self {
            Weight::Bf16(b) => b.bytes() >= n * k * 2,
            Weight::Int8(f) => f.n >= n && f.k == k,
        }
    }

    /// `y = x @ w^T` for `[n, k]` weights in either format: bf16 weights take [`linear`]'s default kernel choice, MXINT8 weights the narrow int8 kernel at
    /// any row count (the right call for a vocabulary shard, whose dequantized copy would not fit; [`DequantCache::linear`] is the prefill's).
    pub fn linear_narrow(
        &self,
        x: &DevBuf,
        ldx: usize,
        y: &mut DevBuf,
        ldy: usize,
        m: usize,
        k: usize,
        n: usize,
        out: LinOut,
        st: &Stream,
    ) -> Result<(), CudaError> {
        match self {
            Weight::Bf16(w) => linear(x, ldx, w, y, ldy, m, k, n, out, st),
            Weight::Int8(w) if w.n == n && w.k == k => linear_i8(x, ldx, w, y, ldy, m, out, st),
            Weight::Int8(_) => Err(INVALID),
        }
    }
}

/// Dequantized copies of MXINT8 weights for the prefill's wide kernels, one slot per weight shape in use. A chunk of many rows reads each weight once per
/// launch from the wide kernels, which take bf16: the slot is filled by the dequantizing kernel the first time a weight is asked for and kept while the
/// next linears ask for the same weight (the two lanes of a chunk, each its own launch, share one dequantization). Every launch is on one stream, in
/// order, so a slot is never read after another weight has replaced it; the engine uses a cache from one stream only.
pub struct DequantCache {
    buf: DevBuf,
    slots: Vec<(usize, usize)>,
    tags: Vec<u64>,
}

impl DequantCache {
    /// A cache with a slot of `slot_bytes[i]` bytes for each entry (a multiple of 16).
    pub fn new(slot_bytes: &[usize]) -> Result<Self, CudaError> {
        let mut at = 0;
        let slots: Vec<(usize, usize)> = slot_bytes
            .iter()
            .map(|&b| {
                let s = (at, b);
                at += b;
                s
            })
            .collect();
        Ok(Self { buf: DevBuf::zeroed_view(at.max(16))?, tags: vec![0; slots.len()], slots })
    }

    /// Device bytes of all the slots.
    pub fn bytes(&self) -> usize {
        self.buf.bytes()
    }

    /// `y = x @ w^T`: bf16 weights, or at most 64 rows, go straight to [`linear`] / [`linear_i8`]; more rows with MXINT8 weights run the wide kernels on
    /// the dequantized weights of slot `slot` (refilled when another weight was there). The bits are the same on every route.
    pub fn linear(
        &mut self,
        slot: usize,
        x: &DevBuf,
        ldx: usize,
        w: &Weight,
        y: &mut DevBuf,
        ldy: usize,
        m: usize,
        k: usize,
        n: usize,
        out: LinOut,
        st: &Stream,
    ) -> Result<(), CudaError> {
        let Weight::Int8(f) = w else { return w.linear_narrow(x, ldx, y, ldy, m, k, n, out, st) };
        if m <= 64 {
            return w.linear_narrow(x, ldx, y, ldy, m, k, n, out, st);
        }
        let (off, bytes) = *self.slots.get(slot).ok_or(INVALID)?;
        if f.n != n || f.k != k || n * k * 2 > bytes {
            return Err(INVALID);
        }
        let mut view = self.buf.subview(off, n * k * 2);
        if self.tags[slot] != f.id {
            dequantize_into(f, &mut view, st)?;
            self.tags[slot] = f.id;
        }
        linear(x, ldx, &view, y, ldy, m, k, n, out, st)
    }
}

/// LAB: a kernel that spins `cycles` SM clocks (stands in for a collective in timing tests).
pub fn lab_spin(cycles: i64, st: &Stream) -> Result<(), CudaError> {
    // SAFETY: a one-thread kernel with no operands
    unsafe { check(ffi::gb_inkling2_lab_spin(cycles, st.raw())) }
}

/// Queues loads of the first `bytes` bytes of `buf` (a multiple of 16) through L2 on `st` and returns at once: a second stream does it during a
/// collective so that the next linear finds the lines in L2 (it changes no value, only where the linear reads them from).
pub fn l2_warm(buf: &DevBuf, bytes: usize, st: &Stream) -> Result<(), CudaError> {
    if bytes == 0 {
        return Ok(());
    }
    if bytes > buf.bytes() || bytes % 16 != 0 {
        return Err(INVALID);
    }
    // SAFETY: `buf` is a live device allocation of at least `bytes` bytes; the kernel only reads it
    unsafe { check(ffi::gb_inkling2_l2_warm(buf.ptr(), bytes as i64, st.raw())) }
}
