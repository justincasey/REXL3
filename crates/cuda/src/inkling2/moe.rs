//! `moe_softcap_swiglu` (the port spec §2, §3.14, the numerics notes U2/U11): Inkling 2's routed experts on REXL3's grouped EXL3 MoE kernels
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
//! Mixed widths inside one layer (the Mini: 4-bit and 5-bit experts side by side, `from_groups` partitions a layer into one band per
//! (gate/up bits, down bits, codebook) triple): [`MoeExperts::run_softcap_bands`] and [`MoeExperts::run_prefill_softcap_bands`] run the
//! single-band chain below once per band on the band's own tables, picks remapped to the band's local ids (`-1` outside it), each band's down
//! stage writing the y of the pairs it owns into `y_pairs` (a pair belongs to exactly one band), and then ONE combine over all picks in slot
//! order. The combine is the single-band path's own last step, so a band split changes no pair's bits and the sum is taken in the same order.
//! A pick outside `0..experts` belongs to no band: its `y_pairs` row is not written and the combine skips it. TP1 only (no ownership table).
//!
//! Scratch: a [`MoeScratch`] (decode) or [`PrefillScratch`] (prefill) of [`dims`], plus one [`OwnScratch`] (`pick_local`) shared by
//! both; the router's `pick` i32 `[rows, 8]` and `wts` f32 `[rows, 8]`; `out` f32 `[rows, 4608]`.
#![allow(clippy::too_many_arguments)]

use super::{check, EXPERTS, GATE_CAP, HIDDEN, INTER, INVALID, ROUTE_SCALE, TOPK, UP_CAP};
use crate::exl3_linear::Dtype;
use crate::moe::{MoeBand, MoeDims, MoeExperts, MoeScratch};
use crate::moe_owned::{ExpertOwnership, OwnScratch, OwnershipError};
use crate::moe_prefill::{class_grid, class_grid_fused, PrefillScratch};
use crate::graph::{fork, join};
use crate::rt::{CudaError, DevBuf, Event, Stream};
use gb_exl3::Codebook;

/// The columns a decode window's `moe_gemv` block owns (128 for prefill's plan; 64 here: twice the blocks a launch for the same bytes — the
/// measured decode tile of the 2026-11-29 `moe-occupancy` record, every output column's sum still a chain over k alone).
pub const MOE_GEMV_COLS: usize = 64;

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
                           n: i32, p: i32, bits: i32, codebook: i32, sk: i32, wk: i32, umax: i32, cols: i32, stream: *mut c_void) -> i32;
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

/// Rank `rank`'s experts of `experts`: every `e` with `e % ranks == rank` (the port spec §2 as decided: 96 a layer at TP4).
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

/// Whether the softcapped prefill gate/up kernel (`gb_moe_pf_gateup_softcap`) has an instantiation: mcg at every width, mul1 at 4 and 5 bits.
pub fn softcap_prefill_has(cb: Codebook, bits: usize) -> bool {
    match cb {
        Codebook::Mcg => true,
        Codebook::Mul1 => bits == 4 || bits == 5,
        Codebook::Inst3 => false,
    }
}

/// What one launch chain runs on: a layer's whole single-band tables (the Small's legacy fields) or one band of a mixed layer.
struct BandView<'a> {
    bits_gu: usize,
    bits_d: usize,
    codebook: Codebook,
    plan_gu: (usize, usize),
    plan_d: (usize, usize),
    /// Experts the tables hold (the band's members, or the rank's local count).
    members: usize,
    /// `[experts]`: the table the remap kernel turns the router's global picks into this view's local ids with (`-1`: absent).
    local_of: &'a DevBuf,
    gate_ptrs: &'a DevBuf,
    up_ptrs: &'a DevBuf,
    down_ptrs: &'a DevBuf,
    suh_g: &'a DevBuf,
    suh_u: &'a DevBuf,
    svh_g: &'a DevBuf,
    svh_u: &'a DevBuf,
    suh_d: &'a DevBuf,
    svh_d: &'a DevBuf,
}

impl<'a> BandView<'a> {
    fn whole(m: &'a MoeExperts, local_of: &'a DevBuf) -> Self {
        Self {
            bits_gu: m.bits_gu,
            bits_d: m.bits_d,
            codebook: m.codebook,
            plan_gu: m.plan_gu,
            plan_d: m.plan_d,
            members: m.experts_local(),
            local_of,
            gate_ptrs: &m.gate_ptrs,
            up_ptrs: &m.up_ptrs,
            down_ptrs: &m.down_ptrs,
            suh_g: &m.suh_g,
            suh_u: &m.suh_u,
            svh_g: &m.svh_g,
            svh_u: &m.svh_u,
            suh_d: &m.suh_d,
            svh_d: &m.svh_d,
        }
    }

    fn of_band(b: &'a MoeBand) -> Self {
        Self {
            bits_gu: b.bits_gu,
            bits_d: b.bits_d,
            codebook: b.codebook,
            plan_gu: b.plan_gu,
            plan_d: b.plan_d,
            members: b.members.len(),
            local_of: &b.local_of,
            gate_ptrs: &b.gate_ptrs,
            up_ptrs: &b.up_ptrs,
            down_ptrs: &b.down_ptrs,
            suh_g: &b.suh_g,
            suh_u: &b.suh_u,
            svh_g: &b.svh_g,
            svh_u: &b.svh_u,
            suh_d: &b.suh_d,
            svh_d: &b.svh_d,
        }
    }
}

/// The decode chain (remap, group, rotate, gate/up GEMV, softcap epilogue, down GEMV, down + combine) on one view: its experts' contribution
/// to `out` f32 `[rows, hidden]` (the combine sums only the picks the view holds) and, when `y_pairs` is not null, each held pick's y at
/// `y_pairs[pick index]`. `pick_local` is the remap's output.
fn decode_chain(
    d: &MoeDims,
    v: &BandView,
    x: &DevBuf,
    rows: usize,
    pick: &DevBuf,
    wts: &DevBuf,
    act: SoftcapAct,
    s: &MoeScratch,
    pick_local: &DevBuf,
    y_pairs: *mut core::ffi::c_void,
    out: &mut DevBuf,
    st: &Stream,
) -> Result<(), CudaError> {
    let p = rows * d.topk;
    let ((sk_gu, wk_gu), (sk_d, wk_d)) = (v.plan_gu, v.plan_d);
    let el = v.members;
    let umax = p.min(el);
    let cb = codebook_code(v.codebook);
    unsafe {
        check(ffi::gb_moe_own_remap(
            pick.ptr(),
            v.local_of.ptr(),
            pick_local.ptr(),
            core::ptr::null_mut(),
            p as i32,
            d.hidden as i32,
            d.experts as i32,
            st.raw(),
        ))?;
        let pl = pick_local.ptr();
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
            v.suh_g.ptr(),
            v.suh_u.ptr(),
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
            v.gate_ptrs.ptr(),
            v.up_ptrs.ptr(),
            s.uids.ptr(),
            s.ucount.ptr(),
            s.mcount.ptr(),
            s.members.ptr(),
            s.z.ptr(),
            2,
            d.hidden as i32,
            d.inter as i32,
            p as i32,
            v.bits_gu as i32,
            cb,
            sk_gu as i32,
            wk_gu as i32,
            umax as i32,
            MOE_GEMV_COLS as i32,
            st.raw(),
        ))?;
        check(ffi::gb_moe_gateup_epilogue_softcap(
            s.z.ptr(),
            pl,
            v.svh_g.ptr(),
            v.svh_u.ptr(),
            v.suh_d.ptr(),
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
            v.down_ptrs.ptr(),
            v.down_ptrs.ptr(),
            s.uids.ptr(),
            s.ucount.ptr(),
            s.mcount.ptr(),
            s.members.ptr(),
            s.z.ptr(),
            1,
            d.inter as i32,
            d.hidden as i32,
            p as i32,
            v.bits_d as i32,
            cb,
            sk_d as i32,
            wk_d as i32,
            umax as i32,
            MOE_GEMV_COLS as i32,
            st.raw(),
        ))?;
        check(ffi::gb_moe_down_combine_f32w_bf16(
            s.z.ptr(),
            pl,
            v.svh_d.ptr(),
            wts.ptr(),
            core::ptr::null(),
            y_pairs,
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

/// The prefill chain (remap, plan, rotate, gate/up GEMM with the softcap epilogue, down GEMM) on one view: each held pick's y into
/// `s.y_pairs[pick index]`. Leaves the view's local picks in `pick_local` (the caller's combine may read them).
fn prefill_chain(
    d: &MoeDims,
    v: &BandView,
    x: &DevBuf,
    rows: usize,
    pick: &DevBuf,
    act: SoftcapAct,
    s: &PrefillScratch,
    pick_local: &DevBuf,
    st: &Stream,
) -> Result<(), CudaError> {
    let p = rows * d.topk;
    let (sk_gu, wk_gu) = v.plan_gu;
    let (sk_d, wk_d) = v.plan_d;
    let cb = codebook_code(v.codebook);
    let el = v.members;
    // the blocks each class's launch needs along its items: what the chunk's picks can fill, not the scratch's 4,096-row capacity (a short prompt's
    // chunk launched 17,766 and 35,532 blocks a class, almost all returning at once)
    let grids = if s.fused_groups() { class_grid_fused(p, el) } else { class_grid(p, el) };
    let [ga, gb, gc] = grids.map(|g| g.min(s.cap) as i32);
    unsafe {
        check(ffi::gb_moe_own_remap(
            pick.ptr(),
            v.local_of.ptr(),
            pick_local.ptr(),
            core::ptr::null_mut(),
            p as i32,
            d.hidden as i32,
            d.experts as i32,
            st.raw(),
        ))?;
        let pl = pick_local.ptr();
        s.run_plan(pl, rows, el as i32, st)?;
        check(ffi::gb_moe_pf_rot_in(
            x.ptr(),
            Dtype::BF16 as i32,
            pl,
            s.spair.ptr(),
            s.nitems.ptr(),
            v.suh_g.ptr(),
            v.suh_u.ptr(),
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
            v.gate_ptrs.ptr(),
            v.up_ptrs.ptr(),
            s.items.ptr(),
            s.nitems.ptr(),
            v.svh_g.ptr(),
            v.svh_u.ptr(),
            v.suh_d.ptr(),
            s.xd.ptr(),
            d.hidden as i32,
            d.inter as i32,
            v.bits_gu as i32,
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
            v.down_ptrs.ptr(),
            s.items.ptr(),
            s.nitems.ptr(),
            v.svh_d.ptr(),
            s.spair.ptr(),
            s.y_pairs.ptr(),
            d.inter as i32,
            d.hidden as i32,
            v.bits_d as i32,
            cb,
            sk_d as i32,
            wk_d as i32,
            s.cap as i32,
            ga,
            gb,
            gc,
            st.raw(),
        ))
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

    /// [`MoeExperts::softcap_args_ok`] for the band entries: any number of bands, but a whole bank (TP1: no ownership), fused gate/up.
    fn bands_args_ok(&self, x: &DevBuf, rows: usize, pick: &DevBuf, wts: &DevBuf, os: &OwnScratch, out: &DevBuf) -> bool {
        let d = self.dims;
        let p = rows * d.topk;
        rows > 0
            && rows <= os.max_rows
            && os.dims.experts == d.experts
            && os.dims.topk == d.topk
            && self.own.is_none()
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
        let plans = (self.plan_gu, self.plan_d);
        if !self.softcap_args_ok(x, rows, pick, wts, os, out) || rows > s.max_rows || !s.fits_plans(&d, plans) {
            return Err(INVALID);
        }
        let v = BandView::whole(self, self.own_table(os));
        decode_chain(&d, &v, x, rows, pick, wts, act, s, &os.pick_local, core::ptr::null_mut(), out, st)
    }

    /// The decode path over the layer's width bands (a mixed layer, or a uniform one: one band): the whole bank's bf16 result into `out` f32
    /// `[rows, hidden]`, as [`MoeExperts::run_softcap_partial`] for a one-band bank (the same seven launches; with `want_pairs` the down stage
    /// also writes each pick's y into `s.y_pairs`). With two or more bands each band runs the seven launches on its own tables (writing its
    /// picks' y into `s.y_pairs`) and one combine over all picks, in slot order, follows: the launches a layer takes are 7 per band + 1.
    /// `out` is used as the bands' throwaway output before the combine overwrites it. Clobbers `s` and `os.pick_local`.
    pub fn run_softcap_bands(
        &self,
        x: &DevBuf,
        rows: usize,
        pick: &DevBuf,
        wts: &DevBuf,
        act: SoftcapAct,
        want_pairs: bool,
        s: &mut MoeScratch,
        os: &mut OwnScratch,
        out: &mut DevBuf,
        st: &Stream,
    ) -> Result<(), CudaError> {
        let d = self.dims;
        if !self.bands_args_ok(x, rows, pick, wts, os, out)
            || rows > s.max_rows
            || s.y_pairs.bytes() < rows * d.topk * d.hidden * 4
            || self.bands.iter().any(|b| !s.fits_plans(&d, (b.plan_gu, b.plan_d)))
        {
            return Err(INVALID);
        }
        if let [b] = self.bands.as_slice() {
            let y = if want_pairs { s.y_pairs.ptr() } else { core::ptr::null_mut() };
            return decode_chain(&d, &BandView::of_band(b), x, rows, pick, wts, act, s, &os.pick_local, y, out, st);
        }
        for b in &self.bands {
            decode_chain(&d, &BandView::of_band(b), x, rows, pick, wts, act, s, &os.pick_local, s.y_pairs.ptr(), out, st)?;
        }
        unsafe {
            check(ffi::gb_moe_pf_combine_f32_bf16(
                s.y_pairs.ptr(),
                pick.ptr(),
                wts.ptr(),
                core::ptr::null(),
                out.ptr(),
                rows as i32,
                d.topk as i32,
                d.hidden as i32,
                d.experts as i32,
                st.raw(),
            ))
        }
    }

    /// Bands this layer's experts are split into (one when its widths are uniform).
    pub fn band_count(&self) -> usize {
        self.bands.len()
    }

    /// [`MoeExperts::run_softcap_bands`] with the bands' chains running side by side: band 0 on `st`, band `i` on lane `i - 1` (forked from
    /// `st` and joined back before the combine), each on its own scratch (`scratch[i]`, `own[i]`; `outs[i - 1]` is band `i`'s throwaway
    /// `out`), all writing the y of their picks into `scratch[0].y_pairs`. The chains read the same inputs and write disjoint pairs, and the
    /// one combine over all picks in slot order is the sequential path's own last step, so the bits are the sequential path's. A one-band
    /// layer runs as [`MoeExperts::run_softcap_bands`] does. `slow` is a test hook (a lane, cycles, drop the join). Works eagerly and under a stream capture (the forks and joins are captured).
    pub fn run_softcap_bands_par(
        &self,
        x: &DevBuf,
        rows: usize,
        pick: &DevBuf,
        wts: &DevBuf,
        act: SoftcapAct,
        scratch: &[MoeScratch],
        own: &[OwnScratch],
        outs: &mut [DevBuf],
        out: &mut DevBuf,
        lanes: &BandLanes,
        slow: Option<(usize, i64, bool)>,
        st: &Stream,
    ) -> Result<(), CudaError> {
        let d = self.dims;
        let nb = self.bands.len();
        if scratch.len() < nb
            || own.len() < nb
            || outs.len() + 1 < nb
            || lanes.streams.len() + 1 < nb
            || !self.bands_args_ok(x, rows, pick, wts, &own[0], out)
            || rows > scratch[0].max_rows
            || scratch[0].y_pairs.bytes() < rows * d.topk * d.hidden * 4
            || self.bands.iter().enumerate().any(|(i, b)| rows > scratch[i].max_rows || !scratch[i].fits_plans(&d, (b.plan_gu, b.plan_d)))
            || outs.iter().take(nb - 1).any(|o| o.bytes() < rows * d.hidden * 4)
        {
            return Err(INVALID);
        }
        let y = scratch[0].y_pairs.ptr();
        if nb == 1 {
            return decode_chain(&d, &BandView::of_band(&self.bands[0]), x, rows, pick, wts, act, &scratch[0], &own[0].pick_local, y, out, st);
        }
        for i in 1..nb {
            fork(st, &lanes.streams[i - 1], &lanes.fork[i - 1])?;
        }
        let mut first = Ok(());
        for i in 1..nb {
            let r = decode_chain(
                &d,
                &BandView::of_band(&self.bands[i]),
                x,
                rows,
                pick,
                wts,
                act,
                &scratch[i],
                &own[i].pick_local,
                y,
                &mut outs[i - 1],
                &lanes.streams[i - 1],
            );
            if first.is_ok() {
                first = r;
            }
        }
        let r0 = decode_chain(&d, &BandView::of_band(&self.bands[0]), x, rows, pick, wts, act, &scratch[0], &own[0].pick_local, y, out, st);
        // every lane is joined whatever happened: a captured stream left unjoined fails the capture, an eager one is left ordered
        for i in 1..nb {
            // `slow` (tests only): lane `.0` spins `.1` cycles before its join, and with `.2` is not joined at all
            if let Some((lane, cycles, drop_join)) = slow {
                if lane == i - 1 {
                    crate::graph::spin(&lanes.streams[i - 1], cycles)?;
                    if drop_join {
                        continue;
                    }
                }
            }
            join(st, &lanes.streams[i - 1], &lanes.join[i - 1])?;
        }
        first?;
        r0?;
        unsafe {
            check(ffi::gb_moe_pf_combine_f32_bf16(
                y,
                pick.ptr(),
                wts.ptr(),
                core::ptr::null(),
                out.ptr(),
                rows as i32,
                d.topk as i32,
                d.hidden as i32,
                d.experts as i32,
                st.raw(),
            ))
        }
    }

    /// The prefill path (1..=`s.max_rows` rows; mcg at any width, mul1 at 4 and 5 bits): [`MoeExperts::run_softcap_partial`]'s bits through
    /// the sorted-pair kernels. Clobbers `s` (its `y_pairs` holds each owned pair's `y`) and `os.pick_local`.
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
        if !self.softcap_args_ok(x, rows, pick, wts, os, out)
            || rows > s.max_rows
            || !s.fits(&d)
            || !softcap_prefill_has(self.codebook, self.bits_gu)
        {
            return Err(INVALID);
        }
        let v = BandView::whole(self, self.own_table(os));
        prefill_chain(&d, &v, x, rows, pick, act, s, &os.pick_local, st)?;
        unsafe {
            check(ffi::gb_moe_pf_combine_f32_bf16(
                s.y_pairs.ptr(),
                os.pick_local.ptr(),
                wts.ptr(),
                core::ptr::null(),
                out.ptr(),
                rows as i32,
                d.topk as i32,
                d.hidden as i32,
                v.members as i32,
                st.raw(),
            ))
        }
    }

    /// The prefill path over the layer's width bands (one band: a uniform layer): the whole bank's bf16 result into `out` f32 `[rows, hidden]`.
    /// Each band runs remap, plan, rotate, gate/up GEMM with the softcap epilogue and down GEMM on its own tables (writing its picks' y into
    /// `s.y_pairs`; the band's plan serves both GEMMs), and one combine over all picks, in slot order, follows. Every band's codebook and gate/up
    /// width must have a softcap instantiation (mcg at any width, mul1 at 4 and 5 bits). Clobbers `s` and `os.pick_local`.
    pub fn run_prefill_softcap_bands(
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
        if !self.bands_args_ok(x, rows, pick, wts, os, out)
            || rows > s.max_rows
            || !s.fits(&d)
            || self.bands.iter().any(|b| !softcap_prefill_has(b.codebook, b.bits_gu))
        {
            return Err(INVALID);
        }
        for b in &self.bands {
            prefill_chain(&d, &BandView::of_band(b), x, rows, pick, act, s, &os.pick_local, st)?;
        }
        unsafe {
            check(ffi::gb_moe_pf_combine_f32_bf16(
                s.y_pairs.ptr(),
                pick.ptr(),
                wts.ptr(),
                core::ptr::null(),
                out.ptr(),
                rows as i32,
                d.topk as i32,
                d.hidden as i32,
                d.experts as i32,
                st.raw(),
            ))
        }
    }
}

/// Side streams and their events for [`MoeExperts::run_softcap_bands_par`]: one lane per band past the first.
pub struct BandLanes {
    pub streams: Vec<Stream>,
    fork: Vec<Event>,
    join: Vec<Event>,
}

impl BandLanes {
    /// `n` lanes (non-blocking streams: a capture on the rank's stream must not drag the legacy default stream in).
    pub fn new(n: usize, high: bool) -> Result<Self, CudaError> {
        Ok(Self {
            streams: (0..n).map(|_| high.then(|| Stream::new_high_priority(true)).unwrap_or_else(Stream::new_nonblocking)).collect::<Result<_, _>>()?,
            fork: (0..n).map(|_| Event::new()).collect::<Result<_, _>>()?,
            join: (0..n).map(|_| Event::new()).collect::<Result<_, _>>()?,
        })
    }

    pub fn len(&self) -> usize {
        self.streams.len()
    }

    pub fn is_empty(&self) -> bool {
        self.streams.is_empty()
    }
}
