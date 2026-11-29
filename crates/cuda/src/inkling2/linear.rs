//! `bf16_linear_bf16_in` (`csrc/inkling2_linear.cu`): `y [m, n] = x [m, k] @ w [n, k]^T` with bf16 `x` and `w`, fp32 accumulation on
//! the bf16 tensor cores, one output rounding (the numerics notes U3). The K order is fixed by `k` alone ([`segments`]); the decode (narrow) and
//! prefill (wide) kernels compute the same per-element sum, so a row's bits do not depend on the row count, its neighbours or the kernel.
//!
//! Layouts: `x` bf16 `[m, ldx]` (the first `k` columns used), `w` bf16 `[n, k]` row-major (the checkpoint's `[out, in]`; a TP slice is a
//! contiguous row range, or a column slice copied out at load), `y` `[m, ldy]` per [`LinOut`]. Constraints: `k % 32 == 0`,
//! `ldx % 8 == 0`, 16-byte aligned `x` and `w`. No scratch.
//!
//! The Mini's 6-bit attention, unembed and vision tensors are dense EXL3 groups, not bf16 matrices: [`exl3_project`] launches one (the
//! decode kernel up to 128 rows, the large-row kernel above, the same bits for every row) and `vocab::unembed_exl3` finishes the unembed.
#![allow(clippy::too_many_arguments)]

use super::{check, INVALID};
use crate::exl3_linear::{Dtype, Exl3Weights, MAX_DECODE_ROWS};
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
        pub fn gb_inkling2_lin2(
            x: *const c_void,
            ldx: i32,
            w0: *const c_void,
            w1: *const c_void,
            y0: *mut c_void,
            y1: *mut c_void,
            ldy: i32,
            m: i32,
            k: i32,
            n: i32,
            mode: i32,
            stream: *mut c_void,
        ) -> i32;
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

/// Two bf16 linears on the one `x` in one launch: `y0 = x @ w0^T` and `y1 = x @ w1^T`, both `LinOut::F32`, the same `[m, ldy]` output layout
/// (the loop controller's `gain` and `forget`). Every element is the [`linear`] element: the narrow decode kernel with block z picking the
/// matrix, the same tile (x, y) of that matrix's single launch, so the bits are two `linear` calls'. Up to 64 rows (above them the two
/// launches the wide kernel needs, made here). Asynchronous on `st`.
pub fn linear_pair(
    x: &DevBuf,
    ldx: usize,
    w0: &DevBuf,
    w1: &DevBuf,
    y0: &mut DevBuf,
    y1: &mut DevBuf,
    ldy: usize,
    m: usize,
    k: usize,
    n: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    if m == 0 {
        return Ok(());
    }
    if m > 64 {
        linear(x, ldx, w0, y0, ldy, m, k, n, LinOut::F32, st)?;
        return linear(x, ldx, w1, y1, ldy, m, k, n, LinOut::F32, st);
    }
    if n == 0
        || k == 0
        || segments(k) == 0
        || ldx < k
        || ldx % 8 != 0
        || ldy < n
        || x.bytes() < ((m - 1) * ldx + k) * 2
        || w0.bytes() < n * k * 2
        || w1.bytes() < n * k * 2
        || y0.bytes() < ((m - 1) * ldy + n) * 4
        || y1.bytes() < ((m - 1) * ldy + n) * 4
    {
        return Err(INVALID);
    }
    // SAFETY: every buffer is checked above for the extent the kernel touches
    unsafe {
        check(ffi::gb_inkling2_lin2(
            x.ptr(),
            ldx as i32,
            w0.ptr(),
            w1.ptr(),
            y0.ptr(),
            y1.ptr(),
            ldy as i32,
            m as i32,
            k as i32,
            n as i32,
            1,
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

// ---------------------------------------------------------------------------------------------------------------------------------
// Dense EXL3 linears (the Mini's 6-bit attention, unembed and vision tensors)

/// What a dense EXL3 projection stores.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Exl3Out {
    /// bf16 `y` (every projection that feeds another op).
    Bf16,
    /// f32 `y`, unrounded (the unembed's raw logits).
    F32,
}

impl Exl3Out {
    fn dtype(self) -> Dtype {
        match self {
            Exl3Out::Bf16 => Dtype::BF16,
            Exl3Out::F32 => Dtype::F32,
        }
    }
}

/// Bytes of the workspace [`exl3_project`] needs for `rows` rows of `w`: the decode path's up to 128 rows, the large-row path's above.
pub fn exl3_workspace_bytes(w: &Exl3Weights, rows: usize) -> usize {
    if rows <= MAX_DECODE_ROWS {
        w.workspace_bytes(rows)
    } else {
        w.big_workspace_bytes(rows)
    }
}

/// `y [rows, w.n] = layer(x [rows, w.k])` for one dense EXL3 tensor (each of `wq_du`, `wk_dv`, `wv_dv`, `wo_ud`, `gate_attn`, `wr_du`, the
/// unembed and the vision linears has its own `suh` and `svh`, so each is its own launch: there is nothing to fuse). `x` is bf16, contiguous.
/// Up to 128 rows run the decode kernel and above that the large-row kernel; the two give every row the same bits (`exl3_big.rs` contract),
/// so a prefill chunk, a verify window and a single decode row agree bit for bit. `ws` needs [`exl3_workspace_bytes`] bytes (its contents on
/// entry do not matter). Asynchronous on `st`.
pub fn exl3_project(
    w: &Exl3Weights,
    x: &DevBuf,
    y: &mut DevBuf,
    rows: usize,
    out: Exl3Out,
    ws: &mut DevBuf,
    st: &Stream,
) -> Result<(), CudaError> {
    if rows == 0 {
        return Ok(());
    }
    if rows <= MAX_DECODE_ROWS {
        w.forward(x, y, rows, Dtype::BF16, out.dtype(), ws, st)
    } else {
        w.forward_big(x, y, rows, Dtype::BF16, out.dtype(), ws, st)
    }
}
