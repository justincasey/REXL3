//! `inkling2_attn_res_mix` (the port spec §3.2, `csrc/inkling2_mix.cu`): the block attention residual mix of up to 9 bf16 sources (the
//! completed blocks, then the running partial `P`; with an addend `a` the last source is `fp32(P) + fp32(a)`, rounded to fp32 and never
//! to bf16), under 1..3 fp32 pseudo-queries pre-scaled by `fp32(4608^-1/2)` at load ([`prescale_query`]), fused with the following
//! sublayer's RMSNorm (gamma bf16), bf16 out. A global layer's q/k/v inputs are one launch with 3 queries.
//!
//! Buffers: each source and the addend bf16 `[rows, lds]`; `q` f32 `[nq, hidden]`; each gamma bf16 `[hidden]`; each output bf16
//! `[rows, ldo]`. No scratch.
#![allow(clippy::too_many_arguments)]

use super::{check, INVALID};
use crate::rt::{CudaError, DevBuf, Stream};

mod ffi {
    use core::ffi::c_void;
    crate::launchers! {
        pub fn gb_inkling2_mix(
            src: *const *const c_void,
            n: i32,
            addend: *const c_void,
            q: *const c_void,
            nq: i32,
            gamma: *const *const c_void,
            out: *const *mut c_void,
            rows: i32,
            h: i32,
            lds: i32,
            ldo: i32,
            stream: *mut c_void,
        ) -> i32;
    }
    crate::launchers! {
        pub fn gb_inkling2_mix_raw(
            src: *const *const c_void,
            n: i32,
            addend: *const c_void,
            q: *const c_void,
            nq: i32,
            out: *const *mut c_void,
            rows: i32,
            h: i32,
            lds: i32,
            ldo: i32,
            stream: *mut c_void,
        ) -> i32;
    }
}

/// Most sources a mix takes (8 completed blocks and the partial at the final mix).
pub const MAX_SOURCES: usize = 9;
/// Most queries one launch takes (a global layer's q, k, v).
pub const MAX_QUERIES: usize = 3;
/// Most sources of a [`mix_raw`] (the port spec A.13: at most 5 a mix).
pub const MAX_SOURCES_RAW: usize = 5;
/// Most queries of a [`mix_raw`] (the loop message mix: q, k, v, mlp).
pub const MAX_QUERIES_RAW: usize = 4;

/// The checkpoint's fp32 query (`attn_res.*_queries.N`, `[nq, hidden]` flattened) pre-scaled once: `fp32(q * fp32(hidden^-1/2))`
/// (the numerics notes U10).
pub fn prescale_query(q: &[f32], hidden: usize) -> Vec<f32> {
    let s = (hidden as f64).powf(-0.5) as f32;
    q.iter().map(|&v| v * s).collect()
}

/// `out[j] = rmsnorm(mix(sources (+ addend) | q_j), gamma[j])` for `j < nq`, `nq = gammas.len() = outs.len()`. Asynchronous on `st`.
pub fn mix(
    sources: &[&DevBuf],
    addend: Option<&DevBuf>,
    q: &DevBuf,
    gammas: &[&DevBuf],
    outs: &mut [&mut DevBuf],
    rows: usize,
    hidden: usize,
    lds: usize,
    ldo: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    let (n, nq) = (sources.len(), gammas.len());
    if rows == 0 {
        return Ok(());
    }
    let span = |ld: usize| ((rows - 1) * ld + hidden) * 2;
    if n == 0
        || n > MAX_SOURCES
        || nq == 0
        || nq > MAX_QUERIES
        || outs.len() != nq
        || hidden % 256 != 0
        || hidden > 4608
        || lds < hidden
        || ldo < hidden
        || lds % 8 != 0
        || ldo % 8 != 0
        || sources.iter().any(|s| s.bytes() < span(lds))
        || addend.is_some_and(|a| a.bytes() < span(lds))
        || q.bytes() < nq * hidden * 4
        || gammas.iter().any(|g| g.bytes() < hidden * 2)
        || outs.iter().any(|o| o.bytes() < span(ldo))
    {
        return Err(INVALID);
    }
    let src: Vec<*const core::ffi::c_void> = sources.iter().map(|s| s.ptr() as *const _).collect();
    let gam: Vec<*const core::ffi::c_void> = gammas.iter().map(|g| g.ptr() as *const _).collect();
    let out: Vec<*mut core::ffi::c_void> = outs.iter().map(|o| o.ptr()).collect();
    unsafe {
        check(ffi::gb_inkling2_mix(
            src.as_ptr(),
            n as i32,
            addend.map_or(core::ptr::null(), |a| a.ptr() as *const _),
            q.ptr(),
            nq as i32,
            gam.as_ptr(),
            out.as_ptr(),
            rows as i32,
            hidden as i32,
            lds as i32,
            ldo as i32,
            st.raw(),
        ))
    }
}

/// `out[j] = mix(sources (+ addend) | q_j)` as fp32, unrounded, for `j < outs.len()` (1..=4 queries, 1..=5 sources): the same sums as [`mix`]
/// up to the mixed vector, then no RMSNorm and no gamma. This is the fp32 value the port spec 3.3 and 3.4 hand to a controller (the destination
/// `dest`) and the message mix of a loop layer (4 queries over the 2-source bank). Buffers: sources and addend bf16 `[rows, lds]`, `q` f32
/// `[nq, hidden]`, each output f32 `[rows, ldo]` (16-byte aligned). Asynchronous on `st`.
pub fn mix_raw(
    sources: &[&DevBuf],
    addend: Option<&DevBuf>,
    q: &DevBuf,
    outs: &mut [&mut DevBuf],
    rows: usize,
    hidden: usize,
    lds: usize,
    ldo: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    let (n, nq) = (sources.len(), outs.len());
    if rows == 0 {
        return Ok(());
    }
    let span = |ld: usize, elt: usize| ((rows - 1) * ld + hidden) * elt;
    if n == 0
        || n > MAX_SOURCES_RAW
        || nq == 0
        || nq > MAX_QUERIES_RAW
        || hidden % 256 != 0
        || hidden > 4608
        || lds < hidden
        || ldo < hidden
        || lds % 8 != 0
        || ldo % 8 != 0
        || sources.iter().any(|s| s.bytes() < span(lds, 2))
        || addend.is_some_and(|a| a.bytes() < span(lds, 2))
        || q.bytes() < nq * hidden * 4
        || outs.iter().any(|o| o.bytes() < span(ldo, 4))
    {
        return Err(INVALID);
    }
    let src: Vec<*const core::ffi::c_void> = sources.iter().map(|s| s.ptr() as *const _).collect();
    let out: Vec<*mut core::ffi::c_void> = outs.iter().map(|o| o.ptr()).collect();
    unsafe {
        check(ffi::gb_inkling2_mix_raw(
            src.as_ptr(),
            n as i32,
            addend.map_or(core::ptr::null(), |a| a.ptr() as *const _),
            q.ptr(),
            nq as i32,
            out.as_ptr(),
            rows as i32,
            hidden as i32,
            lds as i32,
            ldo as i32,
            st.raw(),
        ))
    }
}
