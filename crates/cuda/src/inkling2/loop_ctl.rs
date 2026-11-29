//! The loop's message controllers (the port spec 3.4, the numerics notes "Loop messages" and engine rules 2 and 3; `csrc/inkling2_loop.cu`).
//!
//! One [`Controller`] is one stream (`attn` = the query stream, `k`, `v`, `mlp`) of one core layer: its three bf16 matrices `down`
//! `[RANK, 2 * hidden]`, `gain` and `forget` `[hidden, RANK]` with `RANK = 64` (`loop_config.gate_rank`). For `dest` (the fp32,
//! unrounded AttnRes mix of the stream, [`super::mix::mix_raw`]) and `msg` (the fp32 message, the same op over the previous pass's bank
//! with the 4 message queries) it computes, row by row,
//!
//! ```text
//! pair   = bf16([ rms(dest), rms(msg) ])          plain RMSNorm, eps 1e-6, one bf16 rounding of the concatenation   (pair kernel)
//! hdn    = bf16(pair . down^T)                    the bf16 linear
//! gain   = fp32(hdn . W_gain^T), forget = fp32(hdn . W_forget^T)                                                      the bf16 linear, f32
//! blend  = (1 - tanh(forget)) * dest + tanh(gain) * msg      fp32, every product and the sum rounded on their own (no FMA)
//! out    = bf16((blend * rsqrt(mean(blend^2) + 1e-6)) * gamma)            the layer's RMSNorm, fused (blend kernel)
//! ```
//!
//! so a sliding core layer's one destination is blended three times (`q`, `k`, `v` streams, their own messages and controllers) and the one
//! `attn_norm` gamma normalizes all three; a global layer's three destinations take their own `*_input_norm` gammas; the MLP stream takes
//! `mlp_norm`. Each row reads its own row only, so a row's bits are the same at every row count. The three matrix products are the existing
//! bf16 linear ([`super::linear`], K order fixed by `k` alone): the controllers' summation order is that kernel's.
#![allow(clippy::too_many_arguments)]

use super::linear::{linear, linear_pair, LinOut};
use super::{check, EPS, INVALID};
use crate::rt::{CudaError, DevBuf, Stream};

/// The glue-chain fusions a boot may enable, one bit each, `REXL3_INKLING2_LOOP_GLUE=<name>[,<name>]` or `all` (a lab A/B switch: every
/// fusion keeps its chain's fp32 sequence and rounding points, so the bits are the unfused chain's — the family's tests hold it).
pub const GLUE_GAIN_FORGET: u32 = 1 << 0;

/// Every fusion [`set_glue`] / the environment can name.
pub const GLUE_ALL: u32 = GLUE_GAIN_FORGET;

const GLUE_LOADED: u32 = 1 << 31;
static GLUE: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);

/// The fusions enabled now: `REXL3_INKLING2_LOOP_GLUE` (read once) unless [`set_glue`] set them.
pub fn glue() -> u32 {
    let v = GLUE.load(core::sync::atomic::Ordering::Relaxed);
    if v & GLUE_LOADED != 0 {
        return v & !GLUE_LOADED;
    }
    let mask = mask_of(std::env::var("REXL3_INKLING2_LOOP_GLUE").ok().as_deref()) | GLUE_LOADED;
    GLUE.store(mask, core::sync::atomic::Ordering::Relaxed);
    mask & !GLUE_LOADED
}

/// LAB: sets the fusions of this process (the server reads `REXL3_INKLING2_LOOP_GLUE` once; the tests switch here).
pub fn set_glue(mask: u32) {
    GLUE.store(mask | GLUE_LOADED, core::sync::atomic::Ordering::Relaxed);
}

/// The mask of `REXL3_INKLING2_LOOP_GLUE` (`""`/unset: none; `all`: every fusion; a comma list of names; an unknown name is an error).
fn mask_of(spec: Option<&str>) -> u32 {
    let Some(spec) = spec else { return 0 };
    let mut mask = 0u32;
    for name in spec.split(',').map(str::trim).filter(|n| !n.is_empty()) {
        mask |= match name {
            "all" => GLUE_ALL,
            "gainforget" => GLUE_GAIN_FORGET,
            other => panic!("REXL3_INKLING2_LOOP_GLUE: unknown fusion {other}"),
        };
    }
    mask
}

mod ffi {
    use core::ffi::c_void;
    crate::launchers! {
        pub fn gb_inkling2_loop_pair(dest: *const c_void, msg: *const c_void, pair: *mut c_void, rows: i32, h: i32, stream: *mut c_void) -> i32;
        pub fn gb_inkling2_loop_blend_norm(
            dest: *const c_void,
            msg: *const c_void,
            gain: *const c_void,
            forget: *const c_void,
            gamma: *const c_void,
            out: *mut c_void,
            blend_out: *mut c_void,
            rows: i32,
            h: i32,
            ldo: i32,
            stream: *mut c_void,
        ) -> i32;
    }
}

/// The controllers' hidden width (`loop_config.gate_rank`).
pub const RANK: usize = super::mini::GATE_RANK;

/// The streams of a core layer, in the order of the four message queries (q, k, v, mlp); the pack calls the first `attn`.
pub const STREAMS: [&str; 4] = ["attn", "k", "v", "mlp"];

/// The RMSNorm epsilon the kernels use (the model's `rms_norm_eps`).
pub const NORM_EPS: f32 = EPS;

/// One stream's controller weights on the device, bf16 as stored.
pub struct Controller {
    down: DevBuf,
    gain: DevBuf,
    forget: DevBuf,
    pub hidden: usize,
}

/// Device scratch of [`Controller::forward`] for up to `rows` rows (any number of controllers shares one, one launch at a time).
pub struct Scratch {
    pair: DevBuf,
    hdn: DevBuf,
    gain: DevBuf,
    forget: DevBuf,
    rows: usize,
    hidden: usize,
}

impl Scratch {
    /// Bytes [`Scratch::new`] allocates for `rows` rows at `hidden`.
    pub fn bytes(rows: usize, hidden: usize) -> usize {
        rows * (2 * hidden * 2 + RANK * 2 + 2 * hidden * 4)
    }

    pub fn new(rows: usize, hidden: usize) -> Result<Self, CudaError> {
        if rows == 0 || hidden == 0 {
            return Err(INVALID);
        }
        Ok(Self {
            pair: DevBuf::zeroed(rows * 2 * hidden * 2)?,
            hdn: DevBuf::zeroed(rows * RANK * 2)?,
            gain: DevBuf::zeroed(rows * hidden * 4)?,
            forget: DevBuf::zeroed(rows * hidden * 4)?,
            rows,
            hidden,
        })
    }

    /// The intermediates of the last launch (tests): the bf16 pair `[rows, 2 * hidden]`, bf16 `hdn` `[rows, RANK]`, f32 `gain` and
    /// `forget` `[rows, hidden]`.
    pub fn parts(&self) -> (&DevBuf, &DevBuf, &DevBuf, &DevBuf) {
        (&self.pair, &self.hdn, &self.gain, &self.forget)
    }
}

impl Controller {
    /// From the bf16 bits of the pack's `down_weight` `[RANK, 2 * hidden]`, `gain_weight` and `forget_weight` `[hidden, RANK]`.
    pub fn new(down: &[u16], gain: &[u16], forget: &[u16], hidden: usize) -> Result<Self, CudaError> {
        if hidden % 256 != 0
            || hidden > 4608
            || down.len() != RANK * 2 * hidden
            || gain.len() != hidden * RANK
            || forget.len() != hidden * RANK
        {
            return Err(INVALID);
        }
        Ok(Self { down: DevBuf::from_slice(down)?, gain: DevBuf::from_slice(gain)?, forget: DevBuf::from_slice(forget)?, hidden })
    }

    /// Bytes of the three matrices.
    pub fn weight_bytes(&self) -> usize {
        self.down.bytes() + self.gain.bytes() + self.forget.bytes()
    }

    /// `out [rows, ldo]` bf16 = the layer's RMSNorm (`gamma` bf16 `[hidden]`) of the blend of `dest` and `msg` (f32 `[rows, hidden]`,
    /// contiguous, 16-byte aligned); `blend` (f32 `[rows, hidden]`) receives the unrounded blend when given. Five launches (pair-norm, three
    /// linears, blend + norm) on `st`, asynchronous.
    pub fn forward(
        &self,
        dest: &DevBuf,
        msg: &DevBuf,
        gamma: &DevBuf,
        out: &mut DevBuf,
        blend: Option<&mut DevBuf>,
        rows: usize,
        ldo: usize,
        scratch: &mut Scratch,
        st: &Stream,
    ) -> Result<(), CudaError> {
        let h = self.hidden;
        if rows == 0 {
            return Ok(());
        }
        if scratch.hidden != h
            || scratch.rows < rows
            || ldo < h
            || ldo % 8 != 0
            || dest.bytes() < rows * h * 4
            || msg.bytes() < rows * h * 4
            || gamma.bytes() < h * 2
            || out.bytes() < ((rows - 1) * ldo + h) * 2
            || blend.as_ref().is_some_and(|b| b.bytes() < rows * h * 4)
        {
            return Err(INVALID);
        }
        // SAFETY: every buffer is checked above for the extent the kernel touches; the launches are asynchronous on `st`
        unsafe {
            check(ffi::gb_inkling2_loop_pair(
                dest.ptr() as *const _,
                msg.ptr() as *const _,
                scratch.pair.ptr(),
                rows as i32,
                h as i32,
                st.raw(),
            ))?;
        }
        linear(&scratch.pair, 2 * h, &self.down, &mut scratch.hdn, RANK, rows, 2 * h, RANK, LinOut::Bf16, st)?;
        if glue() & GLUE_GAIN_FORGET != 0 {
            // gain and forget read the one `hdn`: one launch, each element the same mma chain as its own launch (the fused kernel)
            linear_pair(&scratch.hdn, RANK, &self.gain, &self.forget, &mut scratch.gain, &mut scratch.forget, h, rows, RANK, h, st)?;
        } else {
            linear(&scratch.hdn, RANK, &self.gain, &mut scratch.gain, h, rows, RANK, h, LinOut::F32, st)?;
            linear(&scratch.hdn, RANK, &self.forget, &mut scratch.forget, h, rows, RANK, h, LinOut::F32, st)?;
        }
        unsafe {
            check(ffi::gb_inkling2_loop_blend_norm(
                dest.ptr() as *const _,
                msg.ptr() as *const _,
                scratch.gain.ptr() as *const _,
                scratch.forget.ptr() as *const _,
                gamma.ptr() as *const _,
                out.ptr(),
                blend.map_or(core::ptr::null_mut(), |b| b.ptr()),
                rows as i32,
                h as i32,
                ldo as i32,
                st.raw(),
            ))
        }
    }
}
