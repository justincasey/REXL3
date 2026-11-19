//! `moe_softcap_swiglu` (PORT-SPEC §2, §3.14, NUMERICS U2/U11): Inkling 2's routed experts on REXL3's grouped EXL3 MoE kernels
//! (decode `csrc/moe_experts.cu`, prefill `csrc/moe_prefill.cu`), with the softcapped activation as an epilogue variant
//! (`inkling2_act.cuh`; the SiLU epilogues and every other family's bits are untouched) and a rank-partial combine:
//!
//! ```text
//! g, u   = the expert's EXL3 gate / up outputs (fp32; REXL3's rotated fp16 input path)
//! act    = bf16(softcap(g, 4) * sigmoid(g) * softcap(u, 25))           sigmoid on the raw g
//! y_j    = act . W_down_j                                               (REXL3's down path: * suh_down, H, fp16, GEMM, H, * svh_down)
//! out_r  = bf16(fmaf chain over the row's slots in slot order of w_j * y_j, from 0)   only the slots rank r owns
//! ```
//!
//! Ownership is `E mod ranks` ([`ownership`]: rank r holds 96 of the 384 experts a layer at TP4, a bank built with
//! [`MoeExperts::from_groups_owned`] / [`MoeExperts::from_region_owned`]). The router runs replicated ([`super::router`]) and writes the
//! GLOBAL picks; the remap kernel turns them into local ids (`-1` = another rank's), which the expert kernels skip. Each rank's `out`
//! (f32 holding the bf16-rounded partial) then goes through the family's fp32 rank-order all-reduce, whose sum is rounded to bf16 by
//! the `mlp_sconv` that reads it ([`super::conv::ConvIn::F32`]). The routing weight is applied after the down projection (U2).
//!
//! Decode (1..=128 rows) and prefill (1..=4096 rows) give the same bits for a row (tested), as REXL3's two paths do.
//!
//! Scratch: a [`MoeScratch`] (decode) or [`PrefillScratch`] (prefill) of [`dims`], plus one [`OwnScratch`] (`pick_local`) shared by
//! both; the router's `pick` i32 `[rows, 8]` and `wts` f32 `[rows, 8]`; `out` f32 `[rows, 4608]`.
#![allow(clippy::too_many_arguments)]

use super::{check, EXPERTS, GATE_CAP, HIDDEN, INTER, INVALID, ROUTE_SCALE, TOPK, UP_CAP};
use crate::exl3_linear::Dtype;
use crate::moe::{MoeDims, MoeExperts, MoeScratch};
use crate::moe_owned::{ExpertOwnership, OwnScratch, OwnershipError};
use crate::moe_prefill::{class_grid, PrefillScratch};
use crate::rt::{CudaError, DevBuf, Stream};
use gb_exl3::Codebook;

mod ffi {
    use core::ffi::c_void;
    crate::launchers! {
        pub fn gb_moe_own_remap(pick: *const c_void, local_of: *const c_void, pick_local: *mut c_void, y: *mut c_void, p: i32, d: i32,
                                e: i32, stream: *mut c_void) -> i32;
        pub fn gb_moe_group(pick: *const c_void, uids: *mut c_void, ucount: *mut c_void, mcount: *mut c_void, members: *mut c_void,
                            rows: i32, topk: i32, e: i32, stream: *mut c_void) -> i32;
        pub fn gb_moe_rot_in(x: *const c_void, x_dtype: i32, pick: *const c_void, suh0: *const c_void, suh1: *const c_void,
                             out0: *mut c_void, out1: *mut c_void, rows: i32, topk: i32, k: i32, e: i32, stream: *mut c_void) -> i32;
        pub fn gb_moe_gemv(x0: *const c_void, x1: *const c_void, tp0: *const c_void, tp1: *const c_void, uids: *const c_void,
                           ucount: *const c_void, mcount: *const c_void, members: *const c_void, z: *mut c_void, mats: i32, k: i32,
                           n: i32, p: i32, bits: i32, codebook: i32, sk: i32, wk: i32, umax: i32, stream: *mut c_void) -> i32;
        pub fn gb_moe_gateup_epilogue_softcap(z: *const c_void, pick: *const c_void, svh_g: *const c_void, svh_u: *const c_void,
                                              suh_d: *const c_void, xd: *mut c_void, rows: i32, topk: i32, n: i32, sk: i32, e: i32,
                                              gate_cap: f32, up_cap: f32, stream: *mut c_void) -> i32;
        pub fn gb_moe_down_combine_f32w_bf16(z: *const c_void, pick: *const c_void, svh_d: *const c_void, wts: *const c_void,
                                             shared: *const c_void, y_pairs: *mut c_void, out: *mut c_void, rows: i32, topk: i32,
                                             d: i32, sk: i32, e: i32, stream: *mut c_void) -> i32;
        pub fn gb_moe_pf_rot_in(x: *const c_void, x_dtype: i32, pick: *const c_void, spair: *const c_void, nitems: *const c_void,
                                suh0: *const c_void, suh1: *const c_void, xs0: *mut c_void, xs1: *mut c_void, rows: i32, topk: i32,
                                k: i32, e: i32, stream: *mut c_void) -> i32;
        pub fn gb_moe_pf_gateup_softcap(xs0: *const c_void, xs1: *const c_void, tp0: *const c_void, tp1: *const c_void,
                                        items: *const c_void, nitems: *const c_void, svh_g: *const c_void, svh_u: *const c_void,
                                        suh_d: *const c_void, xd: *mut c_void, k: i32, n: i32, bits: i32, codebook: i32, sk: i32,
                                        wk: i32, cap: i32, grid_a: i32, grid_b: i32, grid_c: i32, gate_cap: f32, up_cap: f32,
                                        stream: *mut c_void) -> i32;
        pub fn gb_moe_pf_down_sized(xd: *const c_void, tp: *const c_void, items: *const c_void, nitems: *const c_void, svh_d: *const c_void,
                                    spair: *const c_void, y: *mut c_void, k: i32, n: i32, bits: i32, codebook: i32, sk: i32, wk: i32,
                                    cap: i32, grid_a: i32, grid_b: i32, grid_c: i32, stream: *mut c_void) -> i32;
        pub fn gb_moe_pf_combine_f32_bf16(y: *const c_void, pick: *const c_void, wts: *const c_void, shared: *const c_void,
                                          out: *mut c_void, rows: i32, topk: i32, d: i32, e: i32, stream: *mut c_void) -> i32;
    }
}

/// The MoE shapes (`limit` unused: the softcaps replace the SwiGLU clamp).
pub fn dims() -> MoeDims {
    MoeDims { hidden: HIDDEN, inter: INTER, experts: EXPERTS, topk: TOPK, scale: ROUTE_SCALE, limit: 0.0 }
}

/// Rank `rank`'s experts of `experts`: every `e` with `e % ranks == rank` (PORT-SPEC §2 as decided: 96 a layer at TP4).
pub fn ownership(experts: usize, rank: usize, ranks: usize) -> Result<ExpertOwnership, OwnershipError> {
    let table: Vec<u32> = (0..experts).map(|e| (e % ranks.max(1)) as u32).collect();
    ExpertOwnership::from_table(&table, rank, ranks)
}

/// The activation's caps.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoftcapAct {
    pub gate_cap: f32,
    pub up_cap: f32,
}

impl SoftcapAct {
    pub const INKLING2: SoftcapAct = SoftcapAct { gate_cap: GATE_CAP, up_cap: UP_CAP };
}

fn codebook_code(cb: Codebook) -> i32 {
    match cb {
        Codebook::Inst3 => 0,
        Codebook::Mcg => 1,
        Codebook::Mul1 => 2,
    }
}

impl MoeExperts {
    fn own_table<'a>(&'a self, os: &'a OwnScratch) -> &'a DevBuf {
        self.own.as_ref().map_or(&os.identity, |o| &o.local_of)
    }

    fn softcap_args_ok(&self, x: &DevBuf, rows: usize, pick: &DevBuf, wts: &DevBuf, os: &OwnScratch, out: &DevBuf) -> bool {
        let d = self.dims;
        let p = rows * d.topk;
        rows > 0
            && rows <= os.max_rows
            && os.dims.experts == d.experts
            && os.dims.topk == d.topk
            && self.bands.len() == 1
            && self.bits_u == self.bits_gu
            && !self.split_gu
            && x.bytes() >= rows * d.hidden * 2
            && pick.bytes() >= p * 4
            && wts.bytes() >= p * 4
            && out.bytes() >= rows * d.hidden * 4
    }

    /// The decode path (1..=`s.max_rows` rows): this rank's bf16 partial of the softcapped experts into `out` f32 `[rows, hidden]`.
    /// `x` bf16 `[rows, hidden]`; `pick` i32 / `wts` f32 `[rows, topk]` the router's global picks. Clobbers `s` and `os.pick_local`.
    pub fn run_softcap_partial(
        &self,
        x: &DevBuf,
        rows: usize,
        pick: &DevBuf,
        wts: &DevBuf,
        act: SoftcapAct,
        s: &mut MoeScratch,
        os: &mut OwnScratch,
        out: &mut DevBuf,
        st: &Stream,
    ) -> Result<(), CudaError> {
        let d = self.dims;
        let p = rows * d.topk;
        let plans = (self.plan_gu, self.plan_d);
        if !self.softcap_args_ok(x, rows, pick, wts, os, out) || rows > s.max_rows || !s.fits_plans(&d, plans) {
            return Err(INVALID);
        }
        let ((sk_gu, wk_gu), (sk_d, wk_d)) = plans;
        let el = self.experts_local();
        let umax = p.min(el);
        let cb = codebook_code(self.codebook);
        unsafe {
            check(ffi::gb_moe_own_remap(
                pick.ptr(),
                self.own_table(os).ptr(),
                os.pick_local.ptr(),
                core::ptr::null_mut(),
                p as i32,
                d.hidden as i32,
                d.experts as i32,
                st.raw(),
            ))?;
            let pl = os.pick_local.ptr();
            check(ffi::gb_moe_group(
                pl,
                s.uids.ptr(),
                s.ucount.ptr(),
                s.mcount.ptr(),
                s.members.ptr(),
                rows as i32,
                d.topk as i32,
                el as i32,
                st.raw(),
            ))?;
            check(ffi::gb_moe_rot_in(
                x.ptr(),
                Dtype::BF16 as i32,
                pl,
                self.suh_g.ptr(),
                self.suh_u.ptr(),
                s.xg.ptr(),
                s.xu.ptr(),
                rows as i32,
                d.topk as i32,
                d.hidden as i32,
                el as i32,
                st.raw(),
            ))?;
            check(ffi::gb_moe_gemv(
                s.xg.ptr(),
                s.xu.ptr(),
                self.gate_ptrs.ptr(),
                self.up_ptrs.ptr(),
                s.uids.ptr(),
                s.ucount.ptr(),
                s.mcount.ptr(),
                s.members.ptr(),
                s.z.ptr(),
                2,
                d.hidden as i32,
                d.inter as i32,
                p as i32,
                self.bits_gu as i32,
                cb,
                sk_gu as i32,
                wk_gu as i32,
                umax as i32,
                st.raw(),
            ))?;
            check(ffi::gb_moe_gateup_epilogue_softcap(
                s.z.ptr(),
                pl,
                self.svh_g.ptr(),
                self.svh_u.ptr(),
                self.suh_d.ptr(),
                s.xd.ptr(),
                rows as i32,
                d.topk as i32,
                d.inter as i32,
                sk_gu as i32,
                el as i32,
                act.gate_cap,
                act.up_cap,
                st.raw(),
            ))?;
            check(ffi::gb_moe_gemv(
                s.xd.ptr(),
                s.xd.ptr(),
                self.down_ptrs.ptr(),
                self.down_ptrs.ptr(),
                s.uids.ptr(),
                s.ucount.ptr(),
                s.mcount.ptr(),
                s.members.ptr(),
                s.z.ptr(),
                1,
                d.inter as i32,
                d.hidden as i32,
                p as i32,
                self.bits_d as i32,
                cb,
                sk_d as i32,
                wk_d as i32,
                umax as i32,
                st.raw(),
            ))?;
            check(ffi::gb_moe_down_combine_f32w_bf16(
                s.z.ptr(),
                pl,
                self.svh_d.ptr(),
                wts.ptr(),
                core::ptr::null(),
                core::ptr::null_mut(),
                out.ptr(),
                rows as i32,
                d.topk as i32,
                d.hidden as i32,
                sk_d as i32,
                el as i32,
                st.raw(),
            ))
        }
    }

    /// The prefill path (1..=`s.max_rows` rows, mcg codebook): [`MoeExperts::run_softcap_partial`]'s bits through the sorted-pair
    /// kernels. Clobbers `s` (its `y_pairs` holds each owned pair's `y`) and `os.pick_local`.
    pub fn run_prefill_softcap_partial(
        &self,
        x: &DevBuf,
        rows: usize,
        pick: &DevBuf,
        wts: &DevBuf,
        act: SoftcapAct,
        s: &mut PrefillScratch,
        os: &mut OwnScratch,
        out: &mut DevBuf,
        st: &Stream,
    ) -> Result<(), CudaError> {
        let d = self.dims;
        let p = rows * d.topk;
        if !self.softcap_args_ok(x, rows, pick, wts, os, out)
            || rows > s.max_rows
            || !s.fits(&d)
            || self.codebook != Codebook::Mcg
        {
            return Err(INVALID);
        }
        let (sk_gu, wk_gu) = self.plan_gu;
        let (sk_d, wk_d) = self.plan_d;
        let cb = codebook_code(self.codebook);
        let el = self.experts_local();
        // the blocks each class's launch needs along its items: what the chunk's picks can fill, not the scratch's 4,096-row capacity (a short prompt's
        // chunk launched 17,766 and 35,532 blocks a class, almost all returning at once)
        // LAB: REXL3_INKLING2_MOE_GRID_FULL=1 launches the old capacity-sized grids (for an A/B in one build)
        static FULL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let full = *FULL.get_or_init(|| std::env::var("REXL3_INKLING2_MOE_GRID_FULL").is_ok_and(|v| v == "1"));
        let [ga, gb, gc] = if full { [s.cap as i32; 3] } else { class_grid(p, el).map(|g| g.min(s.cap) as i32) };
        unsafe {
            check(ffi::gb_moe_own_remap(
                pick.ptr(),
                self.own_table(os).ptr(),
                os.pick_local.ptr(),
                core::ptr::null_mut(),
                p as i32,
                d.hidden as i32,
                d.experts as i32,
                st.raw(),
            ))?;
            let pl = os.pick_local.ptr();
            s.run_plan(pl, rows, el as i32, st)?;
            check(ffi::gb_moe_pf_rot_in(
                x.ptr(),
                Dtype::BF16 as i32,
                pl,
                s.spair.ptr(),
                s.nitems.ptr(),
                self.suh_g.ptr(),
                self.suh_u.ptr(),
                s.xs_g.ptr(),
                s.xs_u.ptr(),
                rows as i32,
                d.topk as i32,
                d.hidden as i32,
                el as i32,
                st.raw(),
            ))?;
            check(ffi::gb_moe_pf_gateup_softcap(
                s.xs_g.ptr(),
                s.xs_u.ptr(),
                self.gate_ptrs.ptr(),
                self.up_ptrs.ptr(),
                s.items.ptr(),
                s.nitems.ptr(),
                self.svh_g.ptr(),
                self.svh_u.ptr(),
                self.suh_d.ptr(),
                s.xd.ptr(),
                d.hidden as i32,
                d.inter as i32,
                self.bits_gu as i32,
                cb,
                sk_gu as i32,
                wk_gu as i32,
                s.cap as i32,
                ga,
                gb,
                gc,
                act.gate_cap,
                act.up_cap,
                st.raw(),
            ))?;
            check(ffi::gb_moe_pf_down_sized(
                s.xd.ptr(),
                self.down_ptrs.ptr(),
                s.items.ptr(),
                s.nitems.ptr(),
                self.svh_d.ptr(),
                s.spair.ptr(),
                s.y_pairs.ptr(),
                d.inter as i32,
                d.hidden as i32,
                self.bits_d as i32,
                cb,
                sk_d as i32,
                wk_d as i32,
                s.cap as i32,
                ga,
                gb,
                gc,
                st.raw(),
            ))?;
            check(ffi::gb_moe_pf_combine_f32_bf16(
                s.y_pairs.ptr(),
                pl,
                wts.ptr(),
                core::ptr::null(),
                out.ptr(),
                rows as i32,
                d.topk as i32,
                d.hidden as i32,
                el as i32,
                st.raw(),
            ))
        }
    }
}
