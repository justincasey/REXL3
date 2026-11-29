//! `inkling2_short_conv` (the port spec §3.4, the numerics notes U4/U12, `csrc/inkling2_conv.cu`): the static causal 4-tap conv with a per-slot
//! state of the last 3 raw inputs, `y_t = bf16((fmaf chain of w[c, k] * x_{t-3+k}, oldest first) + x_t) * fp32(5^-1/2))`, optionally
//! fused with the residual update of the `mlp_sconv` (§3.2): `P = bf16((fp32(P) + fp32(a)) + y)` (or `bf16(fp32(a) + y)` on a block's
//! first layer). The same primitive serves the 4608-wide `attn_sconv` / `mlp_sconv` streams (replicated) and the local layers' 256-wide
//! `k_sconv` / `v_sconv` (a rank's slice).
//!
//! The conv never writes the state; [`commit`] moves it forward by the ACCEPTED rows of a window, from the conv's input (a prompt chunk)
//! or from the window record the conv writes (a verify window, any accepted prefix): rollback is committing fewer rows. Each output
//! element reads only its own taps, so streaming == batch == any chunking.
//!
//! Buffers:
//! - `x` `[T, ldx]` bf16, or f32 (an fp32 all-reduce sum, rounded to bf16 as read: the reduction's one bf16 rounding);
//! - `desc` [`RowDesc`] `[T]`: (state slot, position in the window); a window's rows contiguous and in order;
//! - `state` bf16 `[slots, 3, C]` (oldest first), zero at a sequence's start;
//! - `w` bf16 `[C, 4]` (the checkpoint's `[C, 1, 4]`, tap 3 = the current token);
//! - `y` bf16 `[T, ldy]`; residual `p` / `a` / `p_out` bf16 `[T, ldr]` (`p_out` may be `p`);
//! - `rec` bf16 `[slots, rec_rows, C]`: row `(slot, j)` = the raw input of window row `j` (the window record; the family's memory model
//!   prices it as `window_record_bytes_per_row`).
#![allow(clippy::too_many_arguments)]

use super::{check, INVALID};
use crate::rt::{CudaError, DevBuf, Stream};

mod ffi {
    use core::ffi::c_void;
    crate::launchers! {
        pub fn gb_inkling2_conv(
            x: *const c_void,
            x_f32: i32,
            ldx: i32,
            desc: *const c_void,
            state: *const c_void,
            w: *const c_void,
            y: *mut c_void,
            ldy: i32,
            res_p: *const c_void,
            res_a: *const c_void,
            p_out: *mut c_void,
            ldr: i32,
            rec: *mut c_void,
            rec_rows: i32,
            t: i32,
            c: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_inkling2_conv_commit(
            src: *const c_void,
            src_f32: i32,
            ld: i32,
            desc: *const c_void,
            state: *mut c_void,
            n: i32,
            c: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_inkling2_conv_commit_layers(
            tab: *const c_void,
            entries: i32,
            src_f32: i32,
            ld: i32,
            desc: *const c_void,
            n: i32,
            c: i32,
            stream: *mut c_void,
        ) -> i32;
    }
}

/// Taps of the static conv; the state holds `TAPS - 1` rows.
pub const TAPS: usize = 4;
pub const STATE_ROWS: usize = TAPS - 1;

/// One input row's place: its slot's state and its position `j` in the window (rows `t - b` with `b <= j` are the same window's).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RowDesc {
    pub slot: i32,
    pub j: i32,
}

/// One slot's commit: `state[slot]` = the last 3 of (`state[slot]` ++ source rows `row0 .. row0 + accepted`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CommitDesc {
    pub slot: i32,
    pub row0: i32,
    pub accepted: i32,
    pub _pad: i32,
}

/// The descriptors of a batch of windows `(slot, rows)`, in order: every row's [`RowDesc`].
pub fn row_descs(windows: &[(usize, usize)]) -> Vec<RowDesc> {
    windows.iter().flat_map(|&(slot, n)| (0..n).map(move |j| RowDesc { slot: slot as i32, j: j as i32 })).collect()
}

/// The input's dtype.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvIn {
    Bf16,
    /// f32, rounded to bf16 when read.
    F32,
}

impl ConvIn {
    fn size(self) -> usize {
        match self {
            ConvIn::Bf16 => 2,
            ConvIn::F32 => 4,
        }
    }
    fn code(self) -> i32 {
        (self == ConvIn::F32) as i32
    }
}

/// The fused residual: `p_out = bf16((fp32(p) + fp32(a)) + y)`, `p = None` on a block's first layer.
pub struct Residual<'a> {
    pub p: Option<&'a DevBuf>,
    pub a: &'a DevBuf,
    pub p_out: &'a mut DevBuf,
    pub ld: usize,
}

/// One conv's weight `[C, 4]` bf16 on the device.
pub struct ShortConv {
    pub w: DevBuf,
    pub channels: usize,
}

impl ShortConv {
    /// From the checkpoint's `[C, 1, 4]` bf16 bits (a rank's channel slice for the k/v convs).
    pub fn new(w_bf16: &[u16], channels: usize) -> Result<Self, CudaError> {
        if w_bf16.len() != channels * TAPS || channels % 8 != 0 {
            return Err(INVALID);
        }
        Ok(Self { w: DevBuf::from_slice(w_bf16)?, channels })
    }

    /// Bytes of a state for `slots` slots.
    pub fn state_bytes(&self, slots: usize) -> usize {
        slots * STATE_ROWS * self.channels * 2
    }

    /// The conv of `t` rows (see the module doc). `y` and/or `res` must be given. Asynchronous on `st`.
    pub fn forward(
        &self,
        x: &DevBuf,
        x_in: ConvIn,
        ldx: usize,
        desc: &DevBuf,
        state: &DevBuf,
        y: Option<(&mut DevBuf, usize)>,
        res: Option<Residual<'_>>,
        rec: Option<(&mut DevBuf, usize)>,
        t: usize,
        st: &Stream,
    ) -> Result<(), CudaError> {
        let c = self.channels;
        if t == 0 {
            return Ok(());
        }
        let span = |ld: usize, sz: usize| ((t - 1) * ld + c) * sz;
        if ldx < c
            || ldx % 8 != 0
            || x.bytes() < span(ldx, x_in.size())
            || desc.bytes() < t * 8
            || state.bytes() < STATE_ROWS * c * 2
            || (y.is_none() && res.is_none())
            || y.as_ref().is_some_and(|(b, ld)| *ld < c || ld % 8 != 0 || b.bytes() < span(*ld, 2))
            || res.as_ref().is_some_and(|r| {
                r.ld < c
                    || r.ld % 8 != 0
                    || r.a.bytes() < span(r.ld, 2)
                    || r.p.is_some_and(|p| p.bytes() < span(r.ld, 2))
                    || r.p_out.bytes() < span(r.ld, 2)
            })
            || rec.as_ref().is_some_and(|(b, rows)| *rows == 0 || b.bytes() < rows * c * 2)
        {
            return Err(INVALID);
        }
        let null = core::ptr::null_mut();
        let (yp, ldy) = y.map_or((null, 0), |(b, ld)| (b.ptr(), ld));
        let (rp, ra, po, ldr) = res.map_or((null as *const _, null as *const _, null, 0), |r| {
            (r.p.map_or(null as *const _, |p| p.ptr() as *const _), r.a.ptr() as *const _, r.p_out.ptr(), r.ld)
        });
        let (recp, rec_rows) = rec.map_or((null, 0), |(b, rows)| (b.ptr(), rows));
        unsafe {
            check(ffi::gb_inkling2_conv(
                x.ptr(),
                x_in.code(),
                ldx as i32,
                desc.ptr(),
                state.ptr(),
                self.w.ptr(),
                yp,
                ldy as i32,
                rp,
                ra,
                po,
                ldr as i32,
                recp,
                rec_rows as i32,
                t as i32,
                c as i32,
                st.raw(),
            ))
        }
    }
}

/// Moves `n` slots' states forward (see [`CommitDesc`]); `src` `[*, ld]` bf16 or f32: the conv's input, or the window record viewed as
/// `[slots * rec_rows, C]`. No two entries may name one slot. Asynchronous on `st`.
pub fn commit(
    src: &DevBuf,
    src_in: ConvIn,
    ld: usize,
    desc: &DevBuf,
    state: &mut DevBuf,
    n: usize,
    channels: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    if n == 0 {
        return Ok(());
    }
    if channels == 0
        || channels % 8 != 0
        || ld < channels
        || ld % 8 != 0
        || desc.bytes() < n * 16
        || state.bytes() < STATE_ROWS * channels * 2
    {
        return Err(INVALID);
    }
    unsafe {
        check(ffi::gb_inkling2_conv_commit(
            src.ptr(),
            src_in.code(),
            ld as i32,
            desc.ptr(),
            state.ptr(),
            n as i32,
            channels as i32,
            st.raw(),
        ))
    }
}

/// One entry of a [`commit_layers`] table, as the kernel reads it (device addresses).
pub const LAYER_ENTRY_BYTES: usize = 16;

/// The table of [`commit_layers`] from `(src, state)` buffer pairs: 16 bytes an entry, the two device addresses (the buffers must outlive the
/// table and never move: device allocations do not).
pub fn layer_table(pairs: &[(&DevBuf, &DevBuf)]) -> Result<DevBuf, CudaError> {
    let mut b = Vec::with_capacity(pairs.len() * LAYER_ENTRY_BYTES);
    for (src, state) in pairs {
        b.extend((src.ptr() as usize as u64).to_le_bytes());
        b.extend((state.ptr() as usize as u64).to_le_bytes());
    }
    DevBuf::from_slice(&b)
}

/// [`commit`] for `entries` convs in one launch: `tab` is a [`layer_table`] of their (window record, state) pairs; every entry is committed with the
/// same `desc` (`n` entries), `ld` and `channels`, and gets what its own [`commit`] gives. Asynchronous on `st`.
pub fn commit_layers(
    tab: &DevBuf,
    entries: usize,
    src_in: ConvIn,
    ld: usize,
    desc: &DevBuf,
    n: usize,
    channels: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    if n == 0 || entries == 0 {
        return Ok(());
    }
    if channels == 0
        || channels % 8 != 0
        || ld < channels
        || ld % 8 != 0
        || desc.bytes() < n * 16
        || tab.bytes() < entries * LAYER_ENTRY_BYTES
    {
        return Err(INVALID);
    }
    unsafe {
        check(ffi::gb_inkling2_conv_commit_layers(
            tab.ptr(),
            entries as i32,
            src_in.code(),
            ld as i32,
            desc.ptr(),
            n as i32,
            channels as i32,
            st.raw(),
        ))
    }
}
