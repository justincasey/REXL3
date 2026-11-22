//! `logit_softcap_vocab_tp` (PORT-SPEC §3.15, NUMERICS U6/U14): the unembed on a rank's vocabulary shard, fp32 logits
//! `30 * tanh(z / 30)` with the padding rows (`>= 200,058`) at `-inf` ([`unembed`], the bf16-input linear's `F32Softcap` epilogue), and
//! the TP top-k / argmax merge (`csrc/inkling2_vocab.cu`): the order is value descending, then the LOWER global index, NaN as -inf, so
//! greedy (`k = 1`) is the first-max argmax over the whole unpadded vocabulary on any shard split.
//!
//! The exchange buffer is f32 `[ranks, rows, k, 2]` (value, index as f32): each rank writes its block and `-0.0` in the others
//! ([`topk_local`] with `fill`), the family sums it over the ranks (`allreduce_sum_f32`, the disjoint-support gather: `x + -0.0 == x`),
//! and every rank merges it ([`topk_merge`]) into the same `[rows, k]` ids and values. With one rank no exchange is needed.
#![allow(clippy::too_many_arguments)]

use super::linear::{LinOut, Weight};
use super::{check, INVALID, LOGIT_CAP, VOCAB_VALID};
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
/// shard's rows `[shard.n, hidden]`, bf16 or MXINT8 (the narrow int8 kernel at any row count: the shard's dequantized copy would not fit).
pub fn unembed(
    h: &DevBuf,
    w: &Weight,
    logits: &mut DevBuf,
    ld: usize,
    rows: usize,
    hidden: usize,
    shard: Shard,
    st: &Stream,
) -> Result<(), CudaError> {
    w.linear_narrow(
        h,
        hidden,
        logits,
        ld,
        rows,
        hidden,
        shard.n,
        LinOut::F32Softcap { cap: LOGIT_CAP, col_base: shard.base, valid: VOCAB_VALID },
        st,
    )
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
