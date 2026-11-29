//! The Mini's dense EXL3 projections of a prefill chunk, pipelined (`csrc/inkling2_dense_pipe.cu`; the design, the arithmetic argument and the
//! measurements are in its header and `docs/PREFILL-SPEED.md` of the lab notes). Every output bit is the shipped large-row path's
//! ([`exl3_project`], `exl3_big.cu`): the rotation is the same arithmetic, done once for the tensors that share an input; the GEMM runs the decode
//! plan's chains in the same order, one warp per column tile, with the A fragments staged by `cp.async` behind mbarriers.
//!
//! [`project_shared`] is the one entry: it takes the tensors that share an input `x` (the q, gate and r projections of a visit; k and v when their
//! inputs are q's; each of k, v and o alone otherwise), rotates `x` once for all of them and runs each tensor's GEMM. It runs the shipped path
//! tensor by tensor when the pipe is off (`REXL3_INKLING2_LOOP_DENSE_PIPE=0`, read once), for fewer rows than the decode kernel takes, or for a
//! tensor this build does not take (anything but the Mini's 6-bit `mul1` attention shapes).
#![allow(clippy::too_many_arguments)]

use super::linear::{exl3_project, exl3_workspace_bytes, Exl3Out};
use super::{check, INVALID};
use crate::exl3_linear::{Dtype, Exl3Weights, MAX_DECODE_ROWS};
use crate::rt::{CudaError, DevBuf, Stream};
use gb_exl3::Codebook;
use std::sync::OnceLock;

mod ffi {
    use core::ffi::c_void;
    crate::launchers! {
        pub fn gb_inkling2_dense_gemm_ok(k: i32, n: i32, bits: i32, codebook: i32) -> i32;
        pub fn gb_inkling2_dense_rot(
            x: *const c_void,
            suh: *const *const c_void,
            xf: *const *mut c_void,
            nout: i32,
            m: i32,
            k: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_inkling2_dense_gemm(
            xf: *const c_void,
            trellis: *const c_void,
            svh: *const c_void,
            bias: *const c_void,
            y: *mut c_void,
            y_dtype: i32,
            m: i32,
            k: i32,
            n: i32,
            bits: i32,
            codebook: i32,
            stream: *mut c_void,
        ) -> i32;
    }
}

/// `REXL3_INKLING2_LOOP_DENSE_PIPE=0` (also `off`, `false`, `no`) runs every dense projection of a prefill chunk through the shipped large-row
/// kernels instead (read once): the A/B switch of the dense pipe.
pub const ENV: &str = "REXL3_INKLING2_LOOP_DENSE_PIPE";

/// Most tensors one rotation pass serves.
pub const MAX_SHARED: usize = 3;

/// Whether the pipe is on (the default; [`ENV`] turns it off).
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !matches!(std::env::var(ENV).as_deref(), Ok("0" | "off" | "false" | "no")))
}

/// Whether the pipe runs `w` at `rows` rows: on, above the decode kernel's rows, and a shape and width this build takes.
pub fn takes(w: &Exl3Weights, rows: usize) -> bool {
    enabled() && takes_shape(w, rows)
}

fn takes_shape(w: &Exl3Weights, rows: usize) -> bool {
    rows > MAX_DECODE_ROWS
        && w.bits == 6
        && w.codebook == Codebook::Mul1
        // SAFETY: a pure function of its arguments
        && unsafe { ffi::gb_inkling2_dense_gemm_ok(w.k as i32, w.n as i32, w.bits as i32, 2) } == 1
}

/// Bytes of one rotated input of `rows` rows and width `k` in fragment order (whole 16-row tiles of fp16, 256-byte aligned: the shipped path's
/// `big_workspace_bytes` for one tensor).
pub const fn xf_bytes(rows: usize, k: usize) -> usize {
    (rows.div_ceil(16) * 16 * k * 2 + 255) & !255
}

/// Bytes of the workspace [`project_shared`] needs for `w` in a group of up to `slots` tensors at `rows` rows: the shipped path's, or `slots` rotated
/// inputs when the pipe takes it. Independent of the switch, so the memory plan prices the pipe whichever way it is set.
pub fn workspace_bytes(w: &Exl3Weights, rows: usize, slots: usize) -> usize {
    let shipped = exl3_workspace_bytes(w, rows);
    if takes_shape(w, rows) {
        shipped.max(slots * xf_bytes(rows, w.k))
    } else {
        shipped
    }
}

/// `outs[i] [rows, ws[i].n] = layer ws[i] (x [rows, ws[i].k])`, bf16, for 1 to [`MAX_SHARED`] tensors of the same width `k` that share the input `x`
/// (bf16, contiguous), each row the bits the shipped path gives it (`exl3_project`). `scratch` needs the largest [`workspace_bytes`] of the group
/// with `slots` = the group's size. Asynchronous on `st`.
pub fn project_shared(
    ws: &[&Exl3Weights],
    x: &DevBuf,
    outs: &mut [&mut DevBuf],
    rows: usize,
    scratch: &mut DevBuf,
    st: &Stream,
) -> Result<(), CudaError> {
    if rows == 0 {
        return Ok(());
    }
    if ws.is_empty() || ws.len() != outs.len() || ws.len() > MAX_SHARED || ws.iter().any(|w| w.k != ws[0].k) {
        return Err(INVALID);
    }
    let k = ws[0].k;
    if !(enabled() && ws.iter().all(|w| takes_shape(w, rows))) {
        for (w, out) in ws.iter().zip(outs.iter_mut()) {
            exl3_project(w, x, out, rows, Exl3Out::Bf16, scratch, st)?;
        }
        return Ok(());
    }
    let slot = xf_bytes(rows, k);
    if x.bytes() < rows * k * 2 || scratch.bytes() < ws.len() * slot || ws.iter().zip(outs.iter()).any(|(w, o)| o.bytes() < rows * w.n * 2) {
        return Err(INVALID);
    }
    let mut suh = [core::ptr::null::<core::ffi::c_void>(); MAX_SHARED];
    let mut xf = [core::ptr::null_mut::<core::ffi::c_void>(); MAX_SHARED];
    for (i, w) in ws.iter().enumerate() {
        suh[i] = w.suh.ptr() as *const _;
        xf[i] = scratch.ptr_at(i * slot);
    }
    // SAFETY: x, every suh and every xf slot are live device allocations of the sizes checked above
    unsafe { check(ffi::gb_inkling2_dense_rot(x.ptr(), suh.as_ptr(), xf.as_ptr(), ws.len() as i32, rows as i32, k as i32, st.raw()))? };
    for (i, (w, out)) in ws.iter().zip(outs.iter_mut()).enumerate() {
        // SAFETY: the rotated input is slot i of the scratch, the weights and the output are live device allocations of the checked sizes
        unsafe {
            check(ffi::gb_inkling2_dense_gemm(
                scratch.ptr_at(i * slot),
                w.trellis.ptr(),
                w.svh.ptr(),
                w.bias.as_ref().map_or(core::ptr::null(), |b| b.ptr() as *const _),
                out.ptr(),
                Dtype::BF16 as i32,
                rows as i32,
                w.k as i32,
                w.n as i32,
                w.bits as i32,
                2,
                st.raw(),
            ))?
        };
    }
    Ok(())
}
