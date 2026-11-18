//! `router_sigmoid_bias_f32` (the port spec §3.13): `logit = fp32(x . W_gate^T)` by [`super::linear`] (bf16 in, f32 out), then
//! `csrc/inkling2_router.cu`: `score = 1 / (1 + exp(-logit))`, top-k of `score + bias` (ties to the lower expert index, NaN as -inf),
//! `w = (score / (sum of the picked scores + 1e-20)) * scale`, all fp32. Replicated on every rank: each rank routes every token and its
//! MoE keeps the picks it owns.
//!
//! Buffers: `x` bf16 `[rows, hidden]`; `logits` f32 `[rows, experts]` (scratch, [`Router::logits_bytes`]); `pick` i32 `[rows, topk]`
//! (global ids, selection order); `wts` f32 `[rows, topk]`; `sel` (optional) f32 `[rows, topk]` the selection scores.
#![allow(clippy::too_many_arguments)]

use super::linear::{linear, LinOut};
use super::{check, INVALID};
use crate::rt::{CudaError, DevBuf, Stream};

mod ffi {
    use core::ffi::c_void;
    crate::launchers! {
        pub fn gb_inkling2_router_select(
            logits: *const c_void,
            bias: *const c_void,
            pick: *mut c_void,
            wts: *mut c_void,
            sel: *mut c_void,
            rows: i32,
            e: i32,
            k: i32,
            scale: f32,
            stream: *mut c_void,
        ) -> i32;
    }
}

/// One layer's router: `gate` bf16 `[experts, hidden]` (`mlp.gate.weight`), `bias` f32 `[experts]` (`mlp.gate.bias`, as stored).
pub struct Router {
    pub gate: DevBuf,
    pub bias: DevBuf,
    pub hidden: usize,
    pub experts: usize,
    pub topk: usize,
    pub scale: f32,
}

impl Router {
    pub fn new(gate_bf16: &[u16], bias: &[f32], hidden: usize, topk: usize, scale: f32) -> Result<Self, CudaError> {
        let experts = bias.len();
        if gate_bf16.len() != experts * hidden {
            return Err(INVALID);
        }
        Self::from_device(DevBuf::from_slice(gate_bf16)?, DevBuf::from_slice(bias)?, hidden, topk, scale)
    }

    pub fn from_device(gate: DevBuf, bias: DevBuf, hidden: usize, topk: usize, scale: f32) -> Result<Self, CudaError> {
        let experts = bias.bytes() / 4;
        if experts == 0
            || experts > 512
            || topk == 0
            || topk > 16
            || topk > experts
            || gate.bytes() < experts * hidden * 2
            || hidden % 32 != 0
        {
            return Err(INVALID);
        }
        Ok(Self { gate, bias, hidden, experts, topk, scale })
    }

    /// Bytes of the logits scratch for `rows` rows.
    pub fn logits_bytes(&self, rows: usize) -> usize {
        rows * self.experts * 4
    }

    /// The fp32 logits into `logits`, then the selection. Asynchronous on `st`.
    pub fn route(
        &self,
        x: &DevBuf,
        rows: usize,
        logits: &mut DevBuf,
        pick: &mut DevBuf,
        wts: &mut DevBuf,
        sel: Option<&mut DevBuf>,
        st: &Stream,
    ) -> Result<(), CudaError> {
        if rows == 0 {
            return Ok(());
        }
        linear(x, self.hidden, &self.gate, logits, self.experts, rows, self.hidden, self.experts, LinOut::F32, st)?;
        self.select(logits, rows, pick, wts, sel, st)
    }

    /// The selection alone, on fp32 `logits` `[rows, experts]`.
    pub fn select(
        &self,
        logits: &DevBuf,
        rows: usize,
        pick: &mut DevBuf,
        wts: &mut DevBuf,
        sel: Option<&mut DevBuf>,
        st: &Stream,
    ) -> Result<(), CudaError> {
        let p = rows * self.topk;
        if logits.bytes() < rows * self.experts * 4
            || pick.bytes() < p * 4
            || wts.bytes() < p * 4
            || sel.as_ref().is_some_and(|s| s.bytes() < p * 4)
        {
            return Err(INVALID);
        }
        unsafe {
            check(ffi::gb_inkling2_router_select(
                logits.ptr(),
                self.bias.ptr(),
                pick.ptr(),
                wts.ptr(),
                sel.map_or(core::ptr::null_mut(), |s| s.ptr()),
                rows as i32,
                self.experts as i32,
                self.topk as i32,
                self.scale,
                st.raw(),
            ))
        }
    }
}
