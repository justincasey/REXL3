//! `logit_softcap_vocab_tp` (the port spec §3.15, the numerics notes U6/U14): the unembed on a rank's vocabulary shard, fp32 logits
//! `30 * tanh(z / 30)` with the padding rows (`>= 200,058`) at `-inf` ([`unembed`], the bf16-input linear's `F32Softcap` epilogue), and
//! the TP top-k / argmax merge (`csrc/inkling2_vocab.cu`): the order is value descending, then the LOWER global index, NaN as -inf, so
//! greedy (`k = 1`) is the first-max argmax over the whole unpadded vocabulary on any shard split.
//!
//! The exchange buffer is f32 `[ranks, rows, k, 2]` (value, index as f32): each rank writes its block and `-0.0` in the others
//! ([`topk_local`] with `fill`), the family sums it over the ranks (`allreduce_sum_f32`, the disjoint-support gather: `x + -0.0 == x`),
//! and every rank merges it ([`topk_merge`]) into the same `[rows, k]` ids and values. With one rank no exchange is needed.
#![allow(clippy::too_many_arguments)]

use super::linear::{exl3_project, exl3_workspace_bytes, linear, Exl3Out, LinOut};
use super::{check, INVALID, LOGIT_CAP, VOCAB_VALID};
use crate::exl3_linear::Exl3Weights;
use crate::rt::{CudaError, DevBuf, Stream};

mod ffi {
    use core::ffi::c_void;
    crate::launchers! {
        pub fn gb_inkling2_vocab_topk_local(
            logits: *const c_void,
            ld: i32,
            n: i32,
            base: i32,
            valid: i32,
            k: i32,
            rank: i32,
            ranks: i32,
            rows: i32,
            fill: i32,
            exch: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_inkling2_vocab_topk_merge(
            exch: *const c_void,
            ranks: i32,
            rows: i32,
            k: i32,
            vals: *mut c_void,
            idx: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_inkling2_vocab_topk_split(
            logits: *const c_void,
            ld: i32,
            n: i32,
            valid: i32,
            k: i32,
            rows: i32,
            part: *mut c_void,
            vals: *mut c_void,
            idx: *mut c_void,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_inkling2_logit_epilogue(
            logits: *mut c_void,
            ld: i32,
            n: i32,
            rows: i32,
            cap: f32,
            col_base: i32,
            valid: i32,
            stream: *mut c_void,
        ) -> i32;
    }
}

/// Most candidates a row.
pub const MAX_K: usize = 64;

/// A rank's vocabulary shard: rows `base .. base + n` of the unembed (`model.llm.unembed.weight` bf16 `[201024, 4608]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shard {
    pub base: usize,
    pub n: usize,
}

impl Shard {
    /// Rank `rank` of `ranks` equal shards of the padded vocabulary (TP4: 50,256 rows each).
    pub fn of(rank: usize, ranks: usize) -> Self {
        let n = super::VOCAB_PADDED / ranks;
        Self { base: rank * n, n }
    }
}

/// Bytes of the exchange buffer.
pub fn exch_bytes(ranks: usize, rows: usize, k: usize) -> usize {
    ranks * rows * k * 8
}

/// `logits [rows, ld]` f32 = `30 * tanh(h @ U_shard^T / 30)`, `-inf` at global rows `>= 200,058`. `h` bf16 `[rows, hidden]`, `w` the
/// shard's bf16 rows `[shard.n, hidden]`.
pub fn unembed(
    h: &DevBuf,
    w: &DevBuf,
    logits: &mut DevBuf,
    ld: usize,
    rows: usize,
    hidden: usize,
    shard: Shard,
    st: &Stream,
) -> Result<(), CudaError> {
    linear(
        h,
        hidden,
        w,
        logits,
        ld,
        rows,
        hidden,
        shard.n,
        LinOut::F32Softcap { cap: LOGIT_CAP, col_base: shard.base, valid: VOCAB_VALID },
        st,
    )
}

/// Columns of the Mini's EXL3 unembed: the 201,024-token vocabulary padded to a multiple of 128 (the 64 columns past `vocab_size` are
/// padding the mask turns to `-inf`, like every column from [`VOCAB_VALID`]).
pub const EXL3_COLUMNS: usize = 201_088;

/// Finishes raw fp32 logits `[rows, ld]` in place: `cap * tanh(z / cap)` where the global column `col_base + c` is below `valid`, `-inf`
/// from there on. The expression of the bf16 linear's `F32Softcap` mode, so the same `z` gives the same bits (tested). `rows <= 65,535`.
pub fn logit_epilogue(
    logits: &mut DevBuf,
    ld: usize,
    n: usize,
    rows: usize,
    cap: f32,
    col_base: usize,
    valid: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    if rows == 0 {
        return Ok(());
    }
    if n == 0 || ld < n || rows > 65_535 || logits.bytes() < ((rows - 1) * ld + n) * 4 || ld > i32::MAX as usize / rows.max(1) {
        return Err(INVALID);
    }
    unsafe {
        check(ffi::gb_inkling2_logit_epilogue(
            logits.ptr(),
            ld as i32,
            n as i32,
            rows as i32,
            cap,
            col_base as i32,
            valid as i32,
            st.raw(),
        ))
    }
}

/// The Mini's unembed (the port spec 3.12, the numerics notes U6): `logits [rows, n] f32 = 30 * tanh(z / 30)`, `z = fp32(h . U^T)` from the EXL3 head
/// `w` (`n` = [`EXL3_COLUMNS`] for the pack's 6-bit head), `-inf` at columns `>= 200,058`. The raw logits are fp32 (not rounded to bf16
/// first: HF's bf16 round creates argmax ties, the numerics notes U6), then the cap and the mask are applied in place by [`logit_epilogue`].
/// `h` is bf16 `[rows, w.k]` (the final norm's output); `ws` serves `exl3_workspace_bytes(w, rows)`. One shard, so `logits` has `ld = w.n`.
pub fn unembed_exl3(
    w: &Exl3Weights,
    h: &DevBuf,
    logits: &mut DevBuf,
    rows: usize,
    ws: &mut DevBuf,
    st: &Stream,
) -> Result<(), CudaError> {
    if rows == 0 {
        return Ok(());
    }
    if ws.bytes() < exl3_workspace_bytes(w, rows) {
        return Err(INVALID);
    }
    exl3_project(w, h, logits, rows, Exl3Out::F32, ws, st)?;
    logit_epilogue(logits, w.n, w.n, rows, LOGIT_CAP, 0, VOCAB_VALID, st)
}

/// This rank's best `k` a row into its block of `exch` (and `-0.0` into the others when `fill`). `logits` `[rows, ld]` f32 over the
/// shard's `n` columns.
pub fn topk_local(
    logits: &DevBuf,
    ld: usize,
    shard: Shard,
    k: usize,
    rank: usize,
    ranks: usize,
    rows: usize,
    fill: bool,
    exch: &mut DevBuf,
    st: &Stream,
) -> Result<(), CudaError> {
    if rows == 0 {
        return Ok(());
    }
    if k == 0
        || k > MAX_K
        || ranks == 0
        || ranks > 16
        || rank >= ranks
        || ld < shard.n
        || logits.bytes() < ((rows - 1) * ld + shard.n) * 4
        || exch.bytes() < exch_bytes(ranks, rows, k)
    {
        return Err(INVALID);
    }
    unsafe {
        check(ffi::gb_inkling2_vocab_topk_local(
            logits.ptr(),
            ld as i32,
            shard.n as i32,
            shard.base as i32,
            VOCAB_VALID as i32,
            k as i32,
            rank as i32,
            ranks as i32,
            rows as i32,
            fill as i32,
            exch.ptr(),
            st.raw(),
        ))
    }
}

/// The global best `k` a row from the gathered `exch`: `vals` f32 `[rows, k]`, `ids` i32 `[rows, k]` (best first; `-1` / `-inf` past
/// the candidates).
pub fn topk_merge(
    exch: &DevBuf,
    ranks: usize,
    rows: usize,
    k: usize,
    vals: &mut DevBuf,
    ids: &mut DevBuf,
    st: &Stream,
) -> Result<(), CudaError> {
    if rows == 0 {
        return Ok(());
    }
    if k == 0
        || k > MAX_K
        || ranks == 0
        || ranks > 16
        || exch.bytes() < exch_bytes(ranks, rows, k)
        || vals.bytes() < rows * k * 4
        || ids.bytes() < rows * k * 4
    {
        return Err(INVALID);
    }
    unsafe {
        check(ffi::gb_inkling2_vocab_topk_merge(exch.ptr(), ranks as i32, rows as i32, k as i32, vals.ptr(), ids.ptr(), st.raw()))
    }
}

/// Columns of one block of the split top-k's first stage.
pub const SPLIT_COLUMNS: usize = 2048;

/// Candidates a row's second stage holds at most (blocks x `k`).
pub const SPLIT_MAX_CANDIDATES: usize = 8192;

/// Bytes of the `part` buffer [`topk_split`] needs for `rows` rows of `n` columns and the best `k`: `rows * blocks * k` (value, index) pairs
/// of f32, `blocks = ceil(min(n, VOCAB_VALID) / SPLIT_COLUMNS)`.
pub fn split_part_bytes(rows: usize, n: usize, k: usize) -> usize {
    rows * n.min(VOCAB_VALID).div_ceil(SPLIT_COLUMNS) * k * 8
}

/// The global best `k` a row of one shard (`logits` `[rows, ld]` f32, `n` columns from global column 0) in two stages over many blocks:
/// the bits of [`topk_local`] on one rank followed by [`topk_merge`] (the order is total, so the selection is unique), in tens of
/// microseconds instead of the single-block scan's milliseconds. `part` serves [`split_part_bytes`].
pub fn topk_split(
    logits: &DevBuf,
    ld: usize,
    n: usize,
    k: usize,
    rows: usize,
    part: &mut DevBuf,
    vals: &mut DevBuf,
    ids: &mut DevBuf,
    st: &Stream,
) -> Result<(), CudaError> {
    if rows == 0 {
        return Ok(());
    }
    if k == 0
        || k > MAX_K
        || rows > 65_535
        || ld < n
        || n.min(VOCAB_VALID).div_ceil(SPLIT_COLUMNS) * k > SPLIT_MAX_CANDIDATES
        || logits.bytes() < ((rows - 1) * ld + n) * 4
        || part.bytes() < split_part_bytes(rows, n, k)
        || vals.bytes() < rows * k * 4
        || ids.bytes() < rows * k * 4
    {
        return Err(INVALID);
    }
    unsafe {
        check(ffi::gb_inkling2_vocab_topk_split(
            logits.ptr(),
            ld as i32,
            n as i32,
            VOCAB_VALID as i32,
            k as i32,
            rows as i32,
            part.ptr(),
            vals.ptr(),
            ids.ptr(),
            st.raw(),
        ))
    }
}
