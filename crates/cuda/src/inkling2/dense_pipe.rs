//! The Mini's dense EXL3 prefill path, pipelined (`csrc/inkling2_dense_pipe.cu`). LAB half: the replicas of `exl3_big.cu`'s rotation and GEMM
//! kernels with switches that take one part of the work out (garbage outputs on purpose) and the first pipelined variants, timed and compared
//! bit for bit with [`Exl3Weights::forward_big`] by `tests/inkling2_dense_pipe.rs`.
#![allow(clippy::too_many_arguments)]

use super::{check, INVALID};
use crate::exl3_linear::{Dtype, Exl3Weights};
use crate::rt::{CudaError, DevBuf, Stream};

mod ffi {
    use core::ffi::c_void;
    crate::launchers! {
        pub fn gb_dp_lab_l2read(buf: *const c_void, bytes: usize, reps: i32, blocks: i32, out: *mut c_void, stream: *mut c_void) -> i32;
        pub fn gb_dp_lab_dp(
            variant: i32,
            xf: *const c_void,
            trellis: *const c_void,
            svh: *const c_void,
            bias: *const c_void,
            y: *mut c_void,
            y_dtype: i32,
            m: i32,
            k: i32,
            n: i32,
            rot_x: *const c_void,
            rot_suh: *const c_void,
            rot_xf: *mut c_void,
            rot_k: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_dp_lab_rot(x: *const c_void, x_dtype: i32, suh: *const c_void, xf: *mut c_void, k: i32, m: i32, stream: *mut c_void) -> i32;
        pub fn gb_dp_lab_gemm(
            variant: i32,
            xf: *const c_void,
            trellis: *const c_void,
            svh: *const c_void,
            bias: *const c_void,
            y: *mut c_void,
            y_dtype: i32,
            m: i32,
            k: i32,
            n: i32,
            stream: *mut c_void,
        ) -> i32;
    }
}

/// LAB: the rotation of `x` (bf16 `[rows, w.k]`) by `w`'s `suh`, in fragment order, into `xf` (`w.big_workspace_bytes(rows)` bytes).
pub fn lab_rot(w: &Exl3Weights, x: &DevBuf, xf: &mut DevBuf, rows: usize, st: &Stream) -> Result<(), CudaError> {
    if rows == 0 || x.bytes() < rows * w.k * 2 || xf.bytes() < w.big_workspace_bytes(rows) {
        return Err(INVALID);
    }
    // SAFETY: every buffer is a live device allocation of the checked size
    unsafe { check(ffi::gb_dp_lab_rot(x.ptr(), Dtype::BF16 as i32, w.suh.ptr(), xf.ptr(), w.k as i32, rows as i32, st.raw())) }
}

/// LAB: the GEMM of `w` on a rotated input `xf` (bf16 `y [rows, w.n]`), variant `variant` of the replica.
pub fn lab_gemm(variant: i32, w: &Exl3Weights, xf: &DevBuf, y: &mut DevBuf, rows: usize, st: &Stream) -> Result<(), CudaError> {
    if rows == 0 || xf.bytes() < w.big_workspace_bytes(rows) || y.bytes() < rows * w.n * 2 {
        return Err(INVALID);
    }
    // SAFETY: every buffer is a live device allocation of the checked size
    unsafe {
        check(ffi::gb_dp_lab_gemm(
            variant,
            xf.ptr(),
            w.trellis.ptr(),
            w.svh.ptr(),
            w.bias.as_ref().map_or(core::ptr::null(), |b| b.ptr() as *const _),
            y.ptr(),
            Dtype::BF16 as i32,
            rows as i32,
            w.k as i32,
            w.n as i32,
            st.raw(),
        ))
    }
}

/// LAB: `blocks` blocks each read the first `bytes` bytes of `buf` `reps` times (L2 read bandwidth); `out` is a scratch of at least `4 * blocks` bytes.
pub fn lab_l2read(buf: &DevBuf, bytes: usize, reps: usize, blocks: usize, out: &mut DevBuf, st: &Stream) -> Result<(), CudaError> {
    if bytes % 16 != 0 || bytes > buf.bytes() || out.bytes() < 4 * blocks {
        return Err(INVALID);
    }
    // SAFETY: both buffers are live device allocations of the checked size
    unsafe { check(ffi::gb_dp_lab_l2read(buf.ptr(), bytes, reps as i32, blocks as i32, out.ptr(), st.raw())) }
}

/// LAB: the production kernel's variant `variant` on a rotated input `xf`, hosting the rotation of `host` (`x` bf16 `[rows, hw.k]` by `hw`'s `suh`
/// into `host_xf`) if given.
pub fn lab_dp(
    variant: i32,
    w: &Exl3Weights,
    xf: &DevBuf,
    y: &mut DevBuf,
    rows: usize,
    host: Option<(&Exl3Weights, &DevBuf, &mut DevBuf)>,
    st: &Stream,
) -> Result<(), CudaError> {
    if rows == 0 || xf.bytes() < w.big_workspace_bytes(rows) || y.bytes() < rows * w.n * 2 {
        return Err(INVALID);
    }
    let (rx, rs, rf, rk) = match host {
        Some((hw, x, hxf)) => {
            if x.bytes() < rows * hw.k * 2 || hxf.bytes() < hw.big_workspace_bytes(rows) {
                return Err(INVALID);
            }
            (x.ptr() as *const _, hw.suh.ptr() as *const _, hxf.ptr(), hw.k as i32)
        }
        None => (core::ptr::null(), core::ptr::null(), core::ptr::null_mut(), 0),
    };
    // SAFETY: every buffer is a live device allocation of the checked size
    unsafe {
        check(ffi::gb_dp_lab_dp(
            variant,
            xf.ptr(),
            w.trellis.ptr(),
            w.svh.ptr(),
            w.bias.as_ref().map_or(core::ptr::null(), |b| b.ptr() as *const _),
            y.ptr(),
            Dtype::BF16 as i32,
            rows as i32,
            w.k as i32,
            w.n as i32,
            rx,
            rs,
            rf,
            rk,
            st.raw(),
        ))
    }
}
