//! `dspark_inkling2`: Inkling 2 Small's DSpark drafter on one tensor-parallel rank (the port spec §4 and §6,
//! the DSpark reference oracle; vLLM PR #67325 @1448919f `vllm/models/inkling2/nvidia/dspark.py`, `ops/dspark.py`,
//! `vllm/models/inkling2/speculator.py`). Kernels: `csrc/inkling2_dspark.cu` (its header fixes every sum's order), the bf16-input
//! linear ([`super::linear`]) and the vocabulary top-k exchange ([`super::vocab`]).
//!
//! # What it computes
//!
//! A committed token at position `t` brings its 8 target features `F[t]` (bf16 `[8][4608]`): the partial block P entering target
//! layers 5, 11, 17, 23, 29, 35, 41 and the final-norm output h (the numerics notes U13). [`Drafter::commit`] mixes them per draft layer
//! (`softmax(fuse_weight)`, `dflare_norm`), projects the context K/V (`k_proj_ctx` + `k_norm_ctx` + RoPE θ 1e6, `v_proj_ctx`) into
//! the layer's cache at `t`, and keeps the Markov head's `f_rnn` (row 5 of the mix) of the last committed row. [`Drafter::propose`]
//! runs the block `[anchor, mask x 7]` at `p .. p + 7` through the 5 layers (non-causal block attention over the context: local layers
//! 0, 1, 3, 4 see `[p - 1024, p)`, layer 2 all of `[0, p)`), then the Markov RNN head for 7 sequential greedy steps, and returns the 7
//! drafts. No confidence head exists for this checkpoint.
//!
//! # Tensor parallelism
//!
//! Rank `r` of `R` holds query heads `[48/R r, +48/R)`, KV heads `[8/R r, +8/R)`, MLP columns `[18432/R r, +18432/R)` (the bind's
//! cuts) and the vocabulary shard `[201024/R r, +201024/R)` of the target's unembed; norms, `fuse_weight`, `mask_embed` and the
//! Markov head are whole. Per proposal: 10 all-reduces of `[8 B][4608]` f32 (the `o_proj` and `down_proj` partials, each rounded to
//! bf16 first) and 7 of the `[R][B][1][2]` argmax exchange. Both go through [`DraftComm`], the family's rank-order fp32 sum (the
//! target's contract), so every rank computes the same bits and the same drafts. Commits need no communication.
//!
//! # State (per rank)
//!
//! * per slot: 4 rings (local layers) of [`RING_ROWS`] positions `x kv_row` bf16 (`kv_row` = K then V of the rank's KV heads,
//!   position `t` at row `t mod 1032`), and `f_rnn` bf16 `[4608]`: [`DraftKv::slot_bytes`];
//! * per page of the target's paged KV (256 tokens): layer 2's K/V, [`DraftKv::page_bytes`], at the page ids of the target's
//!   [`BlockTable`] (the drafter's plane rides on the target's page pool);
//! * the block's own K/V stay in scratch, never in the cache, so a proposal changes no state: rejecting drafts needs no undo.
//!
//! # Integration contract (the engine's spec loop)
//!
//! * Taps: the target forward writes each row's 8 features as bf16 `[8][4608]` at a fixed row stride (`tap_ld >= 8 * 4608`
//!   elements): P before layers 5, 11, …, 41 exactly as stored (bf16), and the final-norm output h (bf16, the unembed's input). Every
//!   rank has them (the hidden stream is replicated).
//! * Prefill chunk at `pos0` of `n` rows: [`Drafter::commit`] `{slot, pos0, rows: n}` with the chunk's taps.
//! * Decode step: [`Drafter::propose`] with `anchor` = the last token of the slot (the bonus / last sampled token, at position
//!   `p = committed length`), same call on every rank; the target then verifies `[anchor, d1..d7]` at `p..p+7` through `Backend::step`.
//!   After acceptance of `k` drafts, commit the `k + 1` rows `anchor, d1..dk` (positions `p .. p + k`) with their taps from the
//!   verify window; the bonus token becomes the next anchor. A plain decode step commits its single row the same way.
//! * Rollback: a commit at `pos0` below the committed length rewrites from `pos0`. The rings hold 8 positions of slack: a context
//!   stays draftable while no position more than 7 past its length has been written (so committing a whole verify window of 8 and
//!   then re-committing its last accepted row, which sets the length and `f_rnn`, is valid); past that, [`Drafter::refuse`] names
//!   the loss and [`Drafter::adopt_context`] restores the slot from the taps of at least its last 1,024 positions (also the
//!   prefix-restore path: layer 2's pages below the adopted start are the engine's restored pages).
//! * The global layer's pages must be in `table` for every position committed.
//! * Per slot the engine calls [`Drafter::reset_slot`] when a new sequence begins; a slot with nothing committed cannot draft
//!   (the first proposal needs the prompt's taps committed, `p >= 1`).

#![allow(clippy::too_many_arguments)]

use super::linear::{linear, LinOut};
use super::vocab::{self, Shard};
use super::{check, HIDDEN as H, VOCAB_PADDED, VOCAB_VALID};
use crate::attention::BlockTable;
use crate::rt::{Block, CudaError, DevBuf, HostStage, Stream};
use std::sync::Arc;

mod ffi {
    use core::ffi::c_void;
    crate::launchers! {
        pub fn gb_i2d_mix_norm(taps: *const c_void, ld_tap: i64, src_rows: *const c_void, rows: i32, alpha: *const c_void,
            norms: *const c_void, mix0: i32, nmix: i32, out: *mut c_void, ld_out: i64, mix_stride: i64, dst_rows: *const c_void,
            stream: *mut c_void) -> i32;
        pub fn gb_i2d_block_input(embed: *const c_void, embed_norm: *const c_void, mask: *const c_void, drafts: *const c_void,
            reqs: i32, w0: *const c_void, h: *mut c_void, x: *mut c_void, stream: *mut c_void) -> i32;
        pub fn gb_i2d_add_norm(h: *mut c_void, sum: *const c_void, w: *const c_void, x: *mut c_void, rows: i32,
            stream: *mut c_void) -> i32;
        pub fn gb_i2d_block_prep(qkv: *const c_void, ldq: i32, nq: i32, nkv: i32, req_p: *const c_void, reqs: i32,
            q_norm: *const c_void, k_norm: *const c_void, q_hat: *mut c_void, kv: *mut c_void, stream: *mut c_void) -> i32;
        pub fn gb_i2d_ctx_kv(kvr: *const c_void, nkv: i32, rows: i32, row_slot: *const c_void, row_pos: *const c_void,
            k_norm: *const c_void, local: i32, dst: *mut c_void, ring_rows: i32, table: *const c_void, max_blocks: i32,
            stream: *mut c_void) -> i32;
        pub fn gb_i2d_attn_parts(local: i32, p: i32) -> i32;
        pub fn gb_i2d_attention(q_hat: *const c_void, kv_blk: *const c_void, req_slot: *const c_void, req_p: *const c_void,
            reqs: i32, ring: *const c_void, ring_rows: i32, plane: *const c_void, table: *const c_void, max_blocks: i32,
            local: i32, nkv: i32, max_parts: i32, part_ml: *mut c_void, part_o: *mut c_void, out: *mut c_void,
            stream: *mut c_void) -> i32;
        pub fn gb_i2d_silu_mul(gu: *const c_void, rows: i32, n: i32, out: *mut c_void, stream: *mut c_void) -> i32;
        pub fn gb_i2d_markov_concat(hd: *const c_void, frnn: *const c_void, req_slot: *const c_void, reqs: i32,
            out: *mut c_void, stream: *mut c_void) -> i32;
        pub fn gb_i2d_markov_step(step: i32, drafts: *const c_void, reqs: i32, state: *mut c_void, w1: *const c_void,
            wlo: *const c_void, ctx_raw: *const c_void, brnn: *const c_void, latent: *mut c_void, stream: *mut c_void) -> i32;
        pub fn gb_i2d_markov_logits(step: i32, latent: *const c_void, reqs: i32, fold_w: *const c_void,
            fold_b: *const c_void, base: *const c_void, n: i32, col_base: i32, valid: i32, logits: *mut c_void,
            stream: *mut c_void) -> i32;
        pub fn gb_i2d_fold(unembed: *const c_void, n: i32, wout: *const c_void, bout: *const c_void, fold_w: *mut c_void,
            fold_b: *mut c_void, stream: *mut c_void) -> i32;
    }
}

/// Draft layers.
pub const LAYERS: usize = 5;
/// The global (full-context) draft layer; the others slide over [`WINDOW`] positions.
pub const GLOBAL_LAYER: usize = 2;
/// Rows of a draft block: the anchor and 7 masks.
pub const BLOCK: usize = 8;
/// Tokens a proposal drafts.
pub const DRAFTS: usize = BLOCK - 1;
/// Target features a committed row brings (target layers 5, 11, …, 41 and the final norm).
pub const TAPS: usize = 8;
/// Elements of one row of taps.
pub const TAP_ROW: usize = TAPS * H;
/// Feature mixes: one a draft layer, then the Markov head's.
pub const MIXES: usize = LAYERS + 1;
pub const HEADS: usize = 48;
pub const KV_HEADS: usize = 8;
pub const HEAD_DIM: usize = 128;
pub const INTER: usize = 18_432;
/// The Markov head's rank (state width).
pub const MARKOV_RANK: usize = 256;
/// Window of the local draft layers: the context positions before the block a block query sees.
pub const WINDOW: usize = 1024;
/// Positions a local layer's ring holds a slot: the window plus a block of slack (a rewrite up to 8 rows back keeps the window).
pub const RING_ROWS: usize = WINDOW + BLOCK;
/// Tokens of a page of the target's paged KV.
pub const PAGE_TOKENS: usize = 256;
/// Rows a commit processes a launch (its scratch).
pub const COMMIT_CHUNK: usize = 512;
const RNN_IN: usize = 2 * MARKOV_RANK + 2 * H;
const RNN_OUT: usize = 3 * MARKOV_RANK;
const RNN_LO: usize = 2 * MARKOV_RANK;
/// The local layers in ring order.
const LOCAL: [usize; 4] = [0, 1, 3, 4];

/// What a drafter call refuses or fails with.
#[derive(Debug, Clone, PartialEq)]
pub enum DraftError {
    Cuda(CudaError),
    /// A precondition of the call does not hold (nothing was launched for it).
    Refused(String),
}

impl From<CudaError> for DraftError {
    fn from(e: CudaError) -> Self {
        DraftError::Cuda(e)
    }
}

impl std::fmt::Display for DraftError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DraftError::Cuda(e) => write!(f, "inkling2 drafter: {e}"),
            DraftError::Refused(s) => write!(f, "inkling2 drafter: {s}"),
        }
    }
}

impl std::error::Error for DraftError {}

fn refused<T>(s: impl Into<String>) -> Result<T, DraftError> {
    Err(DraftError::Refused(s.into()))
}

/// The rank's slice of the drafter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub rank: usize,
    pub ranks: usize,
}

impl Geometry {
    /// Rank `rank` of `ranks` (1, 2, 4 or 8: the KV heads must divide).
    pub fn new(rank: usize, ranks: usize) -> Result<Self, DraftError> {
        if ![1, 2, 4, 8].contains(&ranks) || rank >= ranks {
            return refused(format!("rank {rank} of {ranks}: the drafter splits over 1, 2, 4 or 8 ranks"));
        }
        Ok(Self { rank, ranks })
    }
    /// Query heads of the rank.
    pub fn nq(&self) -> usize {
        HEADS / self.ranks
    }
    /// KV heads of the rank.
    pub fn nkv(&self) -> usize {
        KV_HEADS / self.ranks
    }
    /// MLP columns of the rank.
    pub fn inter(&self) -> usize {
        INTER / self.ranks
    }
    /// bf16 elements of one cached position of one layer: K of the rank's KV heads, then V.
    pub fn kv_row(&self) -> usize {
        2 * self.nkv() * HEAD_DIM
    }
    /// The rank's vocabulary shard (the target unembed's row slice).
    pub fn shard(&self) -> Shard {
        Shard::of(self.rank, self.ranks)
    }
}

/// Partials the attention of a request at block start `p` uses (context groups of 16 x 256 keys, plus the block): the host twin of the
/// kernel's split.
pub fn attn_parts(local: bool, p: usize) -> usize {
    let lo = if local { p.saturating_sub(WINDOW) } else { 0 };
    if p <= lo {
        return 1;
    }
    let tiles = (p - 1) / PAGE_TOKENS - lo / PAGE_TOKENS + 1;
    tiles.div_ceil(16) + 1
}

/// The kernel's own count (tests compare it with [`attn_parts`]).
pub fn attn_parts_device(local: bool, p: usize) -> usize {
    unsafe { ffi::gb_i2d_attn_parts(local as i32, p as i32).max(0) as usize }
}

// ---------------------------------------------------------------------------------------------------------------- host weights

/// One draft layer, bf16 bits, cut to the rank.
#[derive(Clone, Debug, Default)]
pub struct HostLayer {
    pub dflare_norm: Vec<u16>,
    pub input_norm: Vec<u16>,
    pub post_attention_norm: Vec<u16>,
    /// `[nq * 128][4608]`
    pub q_proj: Vec<u16>,
    /// `[nkv * 128][4608]`
    pub k_proj: Vec<u16>,
    pub v_proj: Vec<u16>,
    /// `[4608][nq * 128]` (the rank's column slice, contiguous)
    pub o_proj: Vec<u16>,
    pub q_norm: Vec<u16>,
    pub k_norm: Vec<u16>,
    pub k_proj_ctx: Vec<u16>,
    pub v_proj_ctx: Vec<u16>,
    pub k_norm_ctx: Vec<u16>,
    /// `[inter][4608]`
    pub gate_proj: Vec<u16>,
    pub up_proj: Vec<u16>,
    /// `[4608][inter]`
    pub down_proj: Vec<u16>,
}

/// The Markov head (whole on every rank).
#[derive(Clone, Debug, Default)]
pub struct HostMarkov {
    pub dflare_norm: Vec<u16>,
    /// `[768][9728]`: input columns `[state 256 | markov_w1(prev) 256 | hidden 4608 | f_rnn 4608]`, rows `[gate | cand | out]`
    pub rnn_proj: Vec<u16>,
    pub rnn_bias: Vec<u16>,
    /// `[201024][256]`
    pub markov_w1: Vec<u16>,
    /// `[4608][256]`
    pub hidden_out: Vec<u16>,
    pub hidden_out_bias: Vec<u16>,
}

/// One rank's drafter weights on the host (`mtp.safetensors`, bf16 bits), cut as `families/inkling2/bind.rs` cuts them.
#[derive(Clone, Debug)]
pub struct HostDrafter {
    pub geo: Geometry,
    /// `[6][8]`
    pub fuse_weight: Vec<u16>,
    pub mask_embed: Vec<u16>,
    pub norm: Vec<u16>,
    pub layers: Vec<HostLayer>,
    pub markov: HostMarkov,
}

fn row_slice(v: &[u16], cols: usize, r0: usize, r1: usize) -> Vec<u16> {
    v[r0 * cols..r1 * cols].to_vec()
}

fn col_slice(v: &[u16], cols: usize, c0: usize, c1: usize) -> Vec<u16> {
    v.chunks_exact(cols).flat_map(|r| r[c0..c1].iter().copied()).collect()
}

impl HostDrafter {
    /// From the whole checkpoint tensors (`get(name)`: the bf16 bits of an unprefixed `mtp.safetensors` tensor), cut to `geo`.
    pub fn from_whole(geo: Geometry, get: &mut dyn FnMut(&str) -> Vec<u16>) -> Self {
        let d = HEAD_DIM;
        let (q0, q1) = (geo.rank * geo.nq() * d, (geo.rank + 1) * geo.nq() * d);
        let (k0, k1) = (geo.rank * geo.nkv() * d, (geo.rank + 1) * geo.nkv() * d);
        let (m0, m1) = (geo.rank * geo.inter(), (geo.rank + 1) * geo.inter());
        let layers = (0..LAYERS)
            .map(|l| {
                let p = format!("layers.{l}.");
                let a = format!("{p}self_attn.");
                let mut g = |n: &str| get(n);
                HostLayer {
                    dflare_norm: g(&format!("{p}dflare_norm.weight")),
                    input_norm: g(&format!("{p}input_layernorm.weight")),
                    post_attention_norm: g(&format!("{p}post_attention_layernorm.weight")),
                    q_proj: row_slice(&g(&format!("{a}q_proj.weight")), H, q0, q1),
                    k_proj: row_slice(&g(&format!("{a}k_proj.weight")), H, k0, k1),
                    v_proj: row_slice(&g(&format!("{a}v_proj.weight")), H, k0, k1),
                    o_proj: col_slice(&g(&format!("{a}o_proj.weight")), HEADS * d, q0, q1),
                    q_norm: g(&format!("{a}q_norm.weight")),
                    k_norm: g(&format!("{a}k_norm.weight")),
                    k_proj_ctx: row_slice(&g(&format!("{a}k_proj_ctx.weight")), H, k0, k1),
                    v_proj_ctx: row_slice(&g(&format!("{a}v_proj_ctx.weight")), H, k0, k1),
                    k_norm_ctx: g(&format!("{a}k_norm_ctx.weight")),
                    gate_proj: row_slice(&g(&format!("{p}mlp.gate_proj.weight")), H, m0, m1),
                    up_proj: row_slice(&g(&format!("{p}mlp.up_proj.weight")), H, m0, m1),
                    down_proj: col_slice(&g(&format!("{p}mlp.down_proj.weight")), INTER, m0, m1),
                }
            })
            .collect();
        HostDrafter {
            geo,
            fuse_weight: get("fuse_weight"),
            mask_embed: get("mask_embed"),
            norm: get("norm.weight"),
            layers,
            markov: HostMarkov {
                dflare_norm: get("markov_head.dflare_norm.weight"),
                rnn_proj: get("markov_head.rnn_proj.weight"),
                rnn_bias: get("markov_head.rnn_proj.bias"),
                markov_w1: get("markov_head.markov_w1.weight"),
                hidden_out: get("markov_head.hidden_out.weight"),
                hidden_out_bias: get("markov_head.hidden_out.bias"),
            },
        }
    }

    /// Every tensor at the size the rank's cut implies, or the first one that is not.
    pub fn check(&self) -> Result<(), DraftError> {
        let g = &self.geo;
        let (qd, kd, i) = (g.nq() * HEAD_DIM, g.nkv() * HEAD_DIM, g.inter());
        let mut want: Vec<(String, usize, usize)> = vec![
            ("fuse_weight".into(), self.fuse_weight.len(), MIXES * TAPS),
            ("mask_embed".into(), self.mask_embed.len(), H),
            ("norm".into(), self.norm.len(), H),
            ("layers".into(), self.layers.len(), LAYERS),
        ];
        for (l, x) in self.layers.iter().enumerate() {
            for (n, v, w) in [
                ("dflare_norm", &x.dflare_norm, H),
                ("input_norm", &x.input_norm, H),
                ("post_attention_norm", &x.post_attention_norm, H),
                ("q_proj", &x.q_proj, qd * H),
                ("k_proj", &x.k_proj, kd * H),
                ("v_proj", &x.v_proj, kd * H),
                ("o_proj", &x.o_proj, H * qd),
                ("q_norm", &x.q_norm, HEAD_DIM),
                ("k_norm", &x.k_norm, HEAD_DIM),
                ("k_proj_ctx", &x.k_proj_ctx, kd * H),
                ("v_proj_ctx", &x.v_proj_ctx, kd * H),
                ("k_norm_ctx", &x.k_norm_ctx, HEAD_DIM),
                ("gate_proj", &x.gate_proj, i * H),
                ("up_proj", &x.up_proj, i * H),
                ("down_proj", &x.down_proj, H * i),
            ] {
                want.push((format!("layers.{l}.{n}"), v.len(), w));
            }
        }
        let m = &self.markov;
        for (n, v, w) in [
            ("dflare_norm", &m.dflare_norm, H),
            ("rnn_proj", &m.rnn_proj, RNN_OUT * RNN_IN),
            ("rnn_bias", &m.rnn_bias, RNN_OUT),
            ("markov_w1", &m.markov_w1, VOCAB_PADDED * MARKOV_RANK),
            ("hidden_out", &m.hidden_out, H * MARKOV_RANK),
            ("hidden_out_bias", &m.hidden_out_bias, H),
        ] {
            want.push((format!("markov_head.{n}"), v.len(), w));
        }
        match want.into_iter().find(|(_, got, w)| got != w) {
            Some((n, got, w)) => refused(format!("{n}: {got} elements, the rank's cut has {w}")),
            None => Ok(()),
        }
    }
}

/// `alpha = fp32(softmax(fuse_weight))` row-wise, the softmax in f64 (the mixing weights the kernels and the oracle use).
pub fn fuse_alpha(fuse_weight: &[u16]) -> [f32; MIXES * TAPS] {
    let mut a = [0f32; MIXES * TAPS];
    for (r, row) in fuse_weight.chunks_exact(TAPS).enumerate() {
        let x: Vec<f64> = row.iter().map(|&b| f32::from_bits((b as u32) << 16) as f64).collect();
        let m = x.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let s: f64 = x.iter().map(|v| (v - m).exp()).sum();
        for (t, v) in x.iter().enumerate() {
            a[r * TAPS + t] = ((v - m).exp() / s) as f32;
        }
    }
    a
}

// ---------------------------------------------------------------------------------------------------------------- device weights

struct DevLayer {
    input_norm: DevBuf,
    post_norm: DevBuf,
    q_norm: DevBuf,
    k_norm: DevBuf,
    k_norm_ctx: DevBuf,
    /// `[(nq + 2 nkv) * 128][4608]`: q rows, k rows, v rows
    w_qkv: DevBuf,
    /// `[2 nkv * 128][4608]`: k_ctx rows, v_ctx rows
    w_kvctx: DevBuf,
    /// `[4608][nq * 128]`
    w_o: DevBuf,
    /// `[2 inter][4608]`: gate rows, up rows
    w_gu: DevBuf,
    /// `[4608][inter]`
    w_d: DevBuf,
}

/// One rank's drafter on the device, with the Markov head's `hidden_out` folded into the rank's vocabulary shard of the unembed.
pub struct DraftWeights {
    pub geo: Geometry,
    layers: Vec<DevLayer>,
    mask_embed: DevBuf,
    norm: DevBuf,
    /// `[6][4608]`: the layers' `dflare_norm`, then the Markov head's
    mix_norms: DevBuf,
    /// f32 `[6][8]`
    alpha: DevBuf,
    /// `[768][512]`: `rnn_proj` columns of `[state | markov_w1(prev)]`
    w_rnn_lo: DevBuf,
    /// `[768][9216]`: `rnn_proj` columns of `[hidden | f_rnn]`
    w_rnn_hi: DevBuf,
    rnn_bias: DevBuf,
    markov_w1: DevBuf,
    /// `[shard][256]` and `[shard]`: `bf16(U . hidden_out)`, `bf16(U . hidden_out_bias)` over the shard's unembed rows
    fold_w: DevBuf,
    fold_b: DevBuf,
}

fn cat(parts: &[&[u16]]) -> Vec<u16> {
    parts.iter().flat_map(|p| p.iter().copied()).collect()
}

impl DraftWeights {
    /// Uploads `host` and folds the Markov head into `unembed` (the rank's shard of `model.llm.unembed.weight`, bf16
    /// `[shard.n][4608]`, the target's own buffer) in f64 on the device. Synchronises `st`.
    pub fn upload(host: &HostDrafter, unembed: &DevBuf, st: &Stream) -> Result<Self, DraftError> {
        host.check()?;
        let geo = host.geo;
        let shard = geo.shard();
        if unembed.bytes() < shard.n * H * 2 {
            return refused(format!(
                "unembed shard of {} bytes, the rank's {} rows need {}",
                unembed.bytes(),
                shard.n,
                shard.n * H * 2
            ));
        }
        let up = |v: &[u16]| DevBuf::from_slice(v);
        let mut layers = Vec::with_capacity(LAYERS);
        for l in &host.layers {
            layers.push(DevLayer {
                input_norm: up(&l.input_norm)?,
                post_norm: up(&l.post_attention_norm)?,
                q_norm: up(&l.q_norm)?,
                k_norm: up(&l.k_norm)?,
                k_norm_ctx: up(&l.k_norm_ctx)?,
                w_qkv: up(&cat(&[&l.q_proj, &l.k_proj, &l.v_proj]))?,
                w_kvctx: up(&cat(&[&l.k_proj_ctx, &l.v_proj_ctx]))?,
                w_o: up(&l.o_proj)?,
                w_gu: up(&cat(&[&l.gate_proj, &l.up_proj]))?,
                w_d: up(&l.down_proj)?,
            });
        }
        let mix: Vec<&[u16]> =
            host.layers.iter().map(|l| l.dflare_norm.as_slice()).chain([host.markov.dflare_norm.as_slice()]).collect();
        let m = &host.markov;
        let alpha = fuse_alpha(&host.fuse_weight);
        let w = DraftWeights {
            geo,
            layers,
            mask_embed: up(&host.mask_embed)?,
            norm: up(&host.norm)?,
            mix_norms: up(&cat(&mix))?,
            alpha: DevBuf::from_slice(&alpha)?,
            w_rnn_lo: up(&col_slice(&m.rnn_proj, RNN_IN, 0, RNN_LO))?,
            w_rnn_hi: up(&col_slice(&m.rnn_proj, RNN_IN, RNN_LO, RNN_IN))?,
            rnn_bias: up(&m.rnn_bias)?,
            markov_w1: up(&m.markov_w1)?,
            fold_w: DevBuf::alloc(shard.n * MARKOV_RANK * 2)?,
            fold_b: DevBuf::alloc(shard.n * 2)?,
        };
        let wout = up(&m.hidden_out)?;
        let bout = up(&m.hidden_out_bias)?;
        crate::rt::device_sync()?;
        unsafe {
            check(ffi::gb_i2d_fold(
                unembed.ptr(),
                shard.n as i32,
                wout.ptr(),
                bout.ptr(),
                w.fold_w.ptr(),
                w.fold_b.ptr(),
                st.raw(),
            ))?;
        }
        st.sync()?;
        Ok(w)
    }
}

// ---------------------------------------------------------------------------------------------------------------- state

/// A slot's bookkeeping (host): the committed length, the highest position the rings have been written at since the slot began,
/// and the position whose row `f_rnn` was mixed from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SlotBook {
    pub len: usize,
    pub high: Option<usize>,
    pub frnn_at: Option<usize>,
}

impl SlotBook {
    /// Whether every ring position a block at `p` reads is still in the rings: position `q` survives until a write at `q + 1032`.
    pub fn rings_hold(&self, p: usize) -> bool {
        match self.high {
            None => p == 0,
            Some(h) => p.saturating_sub(WINDOW) + RING_ROWS > h,
        }
    }

    /// Why a proposal at the committed length cannot run, if it cannot.
    pub fn refuse_propose(&self) -> Option<String> {
        let p = self.len;
        if p == 0 {
            return Some("no committed context".into());
        }
        if self.frnn_at != Some(p - 1) {
            return Some(format!("f_rnn is from row {:?}, not the last committed row {}", self.frnn_at, p - 1));
        }
        if !self.rings_hold(p) {
            return Some(format!("the rings lost the window before {p} (written up to {:?}): re-adopt the context", self.high));
        }
        None
    }

    /// After a commit of `rows` rows at `pos0`.
    pub fn committed(&mut self, pos0: usize, rows: usize) {
        let last = pos0 + rows - 1;
        self.len = pos0 + rows;
        self.high = Some(self.high.map_or(last, |h| h.max(last)));
        self.frnn_at = Some(last);
    }
}

/// One rank's drafter state: the local layers' rings and `f_rnn` per slot, layer 2's page plane.
pub struct DraftKv {
    /// `[slots][RING_ROWS][kv_row]` bf16 for draft layers 0, 1, 3, 4.
    rings: Vec<DevBuf>,
    /// `[pages][256][kv_row]` bf16: layer 2 at the target's page ids.
    plane: DevBuf,
    /// `[slots][4608]` bf16.
    frnn: DevBuf,
    slots: usize,
    pages: usize,
    kv_row: usize,
    book: Vec<SlotBook>,
}

impl DraftKv {
    pub fn new(geo: Geometry, slots: usize, pages: usize) -> Result<Self, DraftError> {
        if slots == 0 || pages == 0 {
            return refused("a drafter state of no slots or no pages");
        }
        let kv_row = geo.kv_row();
        let rings = (0..LOCAL.len()).map(|_| DevBuf::zeroed(slots * RING_ROWS * kv_row * 2)).collect::<Result<Vec<_>, _>>()?;
        Ok(DraftKv {
            rings,
            plane: DevBuf::zeroed(pages * PAGE_TOKENS * kv_row * 2)?,
            frnn: DevBuf::zeroed(slots * H * 2)?,
            slots,
            pages,
            kv_row,
            book: vec![SlotBook::default(); slots],
        })
    }

    /// Fixed bytes a slot holds (the rings and `f_rnn`).
    pub fn slot_bytes(geo: Geometry) -> u64 {
        (LOCAL.len() * RING_ROWS * geo.kv_row() * 2 + H * 2) as u64
    }

    /// Bytes a page of the target's pool adds (layer 2's 256 positions).
    pub fn page_bytes(geo: Geometry) -> u64 {
        (PAGE_TOKENS * geo.kv_row() * 2) as u64
    }

    pub fn slots(&self) -> usize {
        self.slots
    }

    pub fn pages(&self) -> usize {
        self.pages
    }

    pub fn book(&self, slot: usize) -> SlotBook {
        self.book[slot]
    }

    /// A new sequence in `slot` (no context).
    pub fn reset_slot(&mut self, slot: usize) {
        self.book[slot] = SlotBook::default();
    }

    /// The bf16 K/V cached for `slot` at `pos` on draft layer `layer` (`kv_row` elements: K heads then V heads; tests).
    pub fn read_position(
        &self,
        layer: usize,
        slot: usize,
        pos: usize,
        table: &[u32],
        st: &Stream,
    ) -> Result<Vec<u16>, DraftError> {
        st.sync()?;
        let row = self.kv_row * 2;
        let mut out = vec![0u16; self.kv_row];
        let off = if layer == GLOBAL_LAYER {
            (table[pos / PAGE_TOKENS] as usize * PAGE_TOKENS + pos % PAGE_TOKENS) * row
        } else {
            (slot * RING_ROWS + pos % RING_ROWS) * row
        };
        let buf = if layer == GLOBAL_LAYER { &self.plane } else { &self.rings[LOCAL.iter().position(|&l| l == layer).unwrap()] };
        buf.download_range(off, &mut out)?;
        Ok(out)
    }

    /// The slot's `f_rnn` (tests).
    pub fn read_frnn(&self, slot: usize, st: &Stream) -> Result<Vec<u16>, DraftError> {
        st.sync()?;
        let mut out = vec![0u16; H];
        self.frnn.download_range(slot * H * 2, &mut out)?;
        Ok(out)
    }
}

// ---------------------------------------------------------------------------------------------------------------- calls

/// The rank-order fp32 all-reduce of the family (the target's contract).
pub trait DraftComm {
    /// On every rank, in the same order with the same `n`: the first `n` f32 of `buf` become the sum of every rank's values, rank 0
    /// first, one IEEE fp32 add per rank, the same bits on every rank. Stream-ordered on `st` (it may synchronise).
    fn allreduce_sum_f32(&mut self, buf: &mut DevBuf, n: usize, st: &Stream) -> Result<(), CudaError>;
}

/// One rank: nothing to exchange.
pub struct Solo;

impl DraftComm for Solo {
    fn allreduce_sum_f32(&mut self, _buf: &mut DevBuf, _n: usize, _st: &Stream) -> Result<(), CudaError> {
        Ok(())
    }
}

/// The target's tables a proposal reads: the whole embedding and its norm (the anchor's normalised embedding), and the rank's
/// unembed shard (the base logits).
#[derive(Clone, Copy)]
pub struct TargetTables<'a> {
    /// `model.llm.embed.weight` bf16 `[201024][4608]`
    pub embed: &'a DevBuf,
    /// `model.llm.embed_norm.weight` bf16 `[4608]`
    pub embed_norm: &'a DevBuf,
    /// the rank's rows of `model.llm.unembed.weight`, bf16 `[shard.n][4608]` (the buffer the weights were folded with)
    pub unembed: &'a DevBuf,
}

/// Rows `pos0 .. pos0 + rows` of `slot` committed, their taps at rows `tap_row0 ..` of the taps buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CommitSeg {
    pub slot: usize,
    pub pos0: usize,
    pub rows: usize,
    pub tap_row0: usize,
}

/// A proposal for `slot` (block at the slot's committed length) from `anchor`, the token at that position.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProposeReq {
    pub slot: usize,
    pub anchor: u32,
}

/// Test hooks of [`Drafter::propose`].
#[derive(Clone, Copy, Debug, Default)]
pub struct ProposeOpts<'a> {
    /// Teacher forcing: step `i` reads `force[req][i - 1]` as the previous token instead of its own pick (the returned tokens are
    /// still each step's argmax).
    pub force: Option<&'a [[u32; DRAFTS]]>,
    /// Download the intermediates ([`Trace`]).
    pub trace: bool,
}

/// A proposal's intermediates (rank-local where noted).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Trace {
    /// bf16 `[8][4608]`: the final norm's output of the block's rows.
    pub hd: Vec<u16>,
    /// bf16 `[4608]`
    pub frnn: Vec<u16>,
    /// bf16 `[7][256]`: the recurrence state after each step.
    pub state: Vec<u16>,
    pub latent: Vec<u16>,
    /// f32 `[7][shard.n]`: each step's logits on the rank's shard (bf16 values; `-inf` past the valid vocabulary).
    pub logits: Vec<f32>,
}

/// What [`Drafter::propose`] returns.
#[derive(Clone, Debug, Default)]
pub struct ProposeOut {
    pub tokens: Vec<[u32; DRAFTS]>,
    pub trace: Option<Vec<Trace>>,
}

/// Sizes of a drafter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DrafterOptions {
    pub slots: usize,
    /// Pages of the target's pool (layer 2's plane).
    pub pages: usize,
    /// Proposals one call takes.
    pub max_reqs: usize,
    /// The largest committed length a proposal reads (sizes the attention partials).
    pub max_context: usize,
}

struct Scratch {
    max_reqs: usize,
    max_parts: usize,
    h: DevBuf,
    x: DevBuf,
    qkv: DevBuf,
    q_hat: DevBuf,
    kv_blk: DevBuf,
    attn: DevBuf,
    sum: DevBuf,
    gu: DevBuf,
    act: DevBuf,
    part_ml: DevBuf,
    part_o: DevBuf,
    base: DevBuf,
    logits: DevBuf,
    exch: DevBuf,
    vals: DevBuf,
    ids: DevBuf,
    concat: DevBuf,
    ctx_raw: DevBuf,
    state: DevBuf,
    latent: DevBuf,
    drafts: DevBuf,
    picked: DevBuf,
    req_slot: DevBuf,
    req_p: DevBuf,
    /// commit: the mixes, layer-major `[5][COMMIT_CHUNK][4608]` (views of one block)
    ctx: Vec<DevBuf>,
    kvr: DevBuf,
    row_src: DevBuf,
    row_slot: DevBuf,
    row_pos: DevBuf,
    seg_last: DevBuf,
    seg_slot: DevBuf,
}

impl Scratch {
    fn new(geo: Geometry, o: &DrafterOptions) -> Result<Self, CudaError> {
        let r = o.max_reqs;
        let rows = r * BLOCK;
        let (nq, kv_row, inter, n) = (geo.nq(), geo.kv_row(), geo.inter(), geo.shard().n);
        let max_parts = attn_parts(false, o.max_context).max(2);
        let ctx_block = Arc::new(Block::alloc(LAYERS * COMMIT_CHUNK * H * 2)?);
        let ctx = (0..LAYERS).map(|l| DevBuf::view(&ctx_block, l * COMMIT_CHUNK * H * 2, COMMIT_CHUNK * H * 2)).collect();
        Ok(Scratch {
            max_reqs: r,
            max_parts,
            h: DevBuf::alloc(rows * H * 2)?,
            x: DevBuf::alloc(rows * H * 2)?,
            qkv: DevBuf::alloc(rows * (nq + 2 * geo.nkv()) * HEAD_DIM * 2)?,
            q_hat: DevBuf::alloc(rows * nq * HEAD_DIM * 2)?,
            kv_blk: DevBuf::alloc(rows * kv_row * 2)?,
            attn: DevBuf::alloc(rows * nq * HEAD_DIM * 2)?,
            sum: DevBuf::alloc(rows * H * 4)?,
            gu: DevBuf::alloc(rows * 2 * inter * 2)?,
            act: DevBuf::alloc(rows * inter * 2)?,
            part_ml: DevBuf::alloc(r * max_parts * nq * BLOCK * 2 * 4)?,
            part_o: DevBuf::alloc(r * max_parts * nq * BLOCK * HEAD_DIM * 4)?,
            base: DevBuf::alloc(rows * n * 2)?,
            logits: DevBuf::alloc(r * n * 4)?,
            exch: DevBuf::alloc(vocab::exch_bytes(geo.ranks, r, 1))?,
            vals: DevBuf::alloc(r * 4)?,
            ids: DevBuf::alloc(r * 4)?,
            concat: DevBuf::alloc(r * DRAFTS * 2 * H * 2)?,
            ctx_raw: DevBuf::alloc(r * DRAFTS * RNN_OUT * 4)?,
            state: DevBuf::alloc(r * MARKOV_RANK * 2)?,
            latent: DevBuf::alloc(r * MARKOV_RANK * 2)?,
            drafts: DevBuf::alloc(r * BLOCK * 4)?,
            picked: DevBuf::alloc(r * BLOCK * 4)?,
            req_slot: DevBuf::alloc(r * 4)?,
            req_p: DevBuf::alloc(r * 4)?,
            ctx,
            kvr: DevBuf::alloc(COMMIT_CHUNK * kv_row * 2)?,
            row_src: DevBuf::alloc(COMMIT_CHUNK * 4)?,
            row_slot: DevBuf::alloc(COMMIT_CHUNK * 4)?,
            row_pos: DevBuf::alloc(COMMIT_CHUNK * 4)?,
            seg_last: DevBuf::alloc(o.slots * 4)?,
            seg_slot: DevBuf::alloc(o.slots * 4)?,
        })
    }
}

/// The drafter of one rank: weights, state, scratch.
pub struct Drafter {
    pub w: DraftWeights,
    pub kv: DraftKv,
    opts: DrafterOptions,
    s: Scratch,
    stage: HostStage,
}

impl Drafter {
    pub fn new(w: DraftWeights, opts: DrafterOptions) -> Result<Self, DraftError> {
        if opts.max_reqs == 0 || opts.max_reqs > opts.slots || opts.max_context == 0 {
            return refused(format!("drafter options {opts:?}"));
        }
        let geo = w.geo;
        Ok(Drafter {
            kv: DraftKv::new(geo, opts.slots, opts.pages)?,
            s: Scratch::new(geo, &opts)?,
            w,
            opts,
            stage: HostStage::new(),
        })
    }

    pub fn options(&self) -> DrafterOptions {
        self.opts
    }

    /// Waits for `st` and releases the staged host copies.
    pub fn sync(&mut self, st: &Stream) -> Result<(), CudaError> {
        self.stage.sync(st)
    }

    /// A new sequence in `slot`.
    pub fn reset_slot(&mut self, slot: usize) {
        self.kv.reset_slot(slot);
    }

    /// Commits rows: for each segment, the context K/V of every draft layer at `pos0 .. pos0 + rows` and the slot's `f_rnn` from
    /// its last row. `taps` holds bf16 rows of [`TAP_ROW`] elements `tap_ld` apart. A segment may start below the slot's committed
    /// length (a rewrite), never above it; one segment a slot a call. Asynchronous on `st`.
    pub fn commit(
        &mut self,
        segs: &[CommitSeg],
        taps: &DevBuf,
        tap_ld: usize,
        table: &BlockTable,
        st: &Stream,
    ) -> Result<(), DraftError> {
        if tap_ld < TAP_ROW {
            return refused(format!("tap stride {tap_ld} < {TAP_ROW}"));
        }
        for (i, g) in segs.iter().enumerate() {
            if g.slot >= self.kv.slots || g.rows == 0 {
                return refused(format!("commit {g:?}: slot of {} or no rows", self.kv.slots));
            }
            if segs[..i].iter().any(|o| o.slot == g.slot) {
                return refused(format!("commit: slot {} twice in one call", g.slot));
            }
            let len = self.kv.book[g.slot].len;
            if g.pos0 > len {
                return refused(format!("commit {g:?}: a hole after the committed length {len}"));
            }
            if g.slot >= table.slots.max(1) || (g.pos0 + g.rows).div_ceil(PAGE_TOKENS) > table.max_blocks {
                return refused(format!(
                    "commit {g:?}: past the block table ({} slots x {} blocks)",
                    table.slots, table.max_blocks
                ));
            }
            if ((g.tap_row0 + g.rows - 1) * tap_ld + TAP_ROW) * 2 > taps.bytes() {
                return refused(format!("commit {g:?}: taps past the buffer of {} bytes", taps.bytes()));
            }
        }
        if segs.is_empty() {
            return Ok(());
        }
        let geo = self.w.geo;
        let (nkv, kv_row) = (geo.nkv(), geo.kv_row());
        // every row of the call, in segment order, cut into chunks of COMMIT_CHUNK
        let rows: Vec<(i32, i32, i32)> = segs
            .iter()
            .flat_map(|g| (0..g.rows).map(move |r| ((g.tap_row0 + r) as i32, g.slot as i32, (g.pos0 + r) as i32)))
            .collect();
        for chunk in rows.chunks(COMMIT_CHUNK) {
            let n = chunk.len();
            let src: Vec<i32> = chunk.iter().map(|r| r.0).collect();
            let slot: Vec<i32> = chunk.iter().map(|r| r.1).collect();
            let pos: Vec<i32> = chunk.iter().map(|r| r.2).collect();
            self.stage.upload(&mut self.s.row_src, &src, st)?;
            self.stage.upload(&mut self.s.row_slot, &slot, st)?;
            self.stage.upload(&mut self.s.row_pos, &pos, st)?;
            unsafe {
                check(ffi::gb_i2d_mix_norm(
                    taps.ptr(),
                    tap_ld as i64,
                    self.s.row_src.ptr(),
                    n as i32,
                    self.w.alpha.ptr(),
                    self.w.mix_norms.ptr(),
                    0,
                    LAYERS as i32,
                    self.s.ctx[0].ptr(),
                    H as i64,
                    (COMMIT_CHUNK * H) as i64,
                    core::ptr::null(),
                    st.raw(),
                ))?;
            }
            for l in 0..LAYERS {
                let dl = &self.w.layers[l];
                linear(&self.s.ctx[l], H, &dl.w_kvctx, &mut self.s.kvr, kv_row, n, H, kv_row, LinOut::Bf16, st)?;
                let (local, dst, ring_rows) = match LOCAL.iter().position(|&x| x == l) {
                    Some(i) => (1, self.kv.rings[i].ptr(), RING_ROWS as i32),
                    None => (0, self.kv.plane.ptr(), 0),
                };
                unsafe {
                    check(ffi::gb_i2d_ctx_kv(
                        self.s.kvr.ptr(),
                        nkv as i32,
                        n as i32,
                        self.s.row_slot.ptr(),
                        self.s.row_pos.ptr(),
                        dl.k_norm_ctx.ptr(),
                        local,
                        dst,
                        ring_rows,
                        table.buf.ptr(),
                        table.max_blocks as i32,
                        st.raw(),
                    ))?;
                }
            }
        }
        let last: Vec<i32> = segs.iter().map(|g| (g.tap_row0 + g.rows - 1) as i32).collect();
        let slot: Vec<i32> = segs.iter().map(|g| g.slot as i32).collect();
        self.stage.upload(&mut self.s.seg_last, &last, st)?;
        self.stage.upload(&mut self.s.seg_slot, &slot, st)?;
        unsafe {
            check(ffi::gb_i2d_mix_norm(
                taps.ptr(),
                tap_ld as i64,
                self.s.seg_last.ptr(),
                segs.len() as i32,
                self.w.alpha.ptr(),
                self.w.mix_norms.ptr(),
                LAYERS as i32,
                1,
                self.kv.frnn.ptr(),
                H as i64,
                0,
                self.s.seg_slot.ptr(),
                st.raw(),
            ))?;
        }
        for g in segs {
            self.kv.book[g.slot].committed(g.pos0, g.rows);
        }
        Ok(())
    }

    /// Restores `slot` at a prefix: the context is `start + rows` long, layer 2's pages below `start` are the engine's (restored), and
    /// the segment's taps (positions `start ..`) cover at least the last 1,024 positions (or start at 0).
    pub fn adopt_context(
        &mut self,
        seg: CommitSeg,
        taps: &DevBuf,
        tap_ld: usize,
        table: &BlockTable,
        st: &Stream,
    ) -> Result<(), DraftError> {
        let end = seg.pos0 + seg.rows;
        if seg.slot >= self.kv.slots || seg.rows == 0 || seg.pos0 > end.saturating_sub(WINDOW) {
            return refused(format!("adopt {seg:?}: the taps must cover the last {WINDOW} positions"));
        }
        let saved = self.kv.book[seg.slot];
        self.kv.book[seg.slot] = SlotBook { len: seg.pos0, high: None, frnn_at: None };
        let r = self.commit(&[seg], taps, tap_ld, table, st);
        if r.is_err() {
            self.kv.book[seg.slot] = saved;
        }
        r
    }

    /// Why `slot` cannot draft now (None: it can).
    pub fn refuse(&self, slot: usize) -> Option<String> {
        if slot >= self.kv.slots {
            return Some(format!("slot {slot} of {}", self.kv.slots));
        }
        let b = self.kv.book[slot];
        if let Some(why) = b.refuse_propose() {
            return Some(why);
        }
        if attn_parts(false, b.len) > self.s.max_parts {
            return Some(format!("context {} past the drafter's {}", b.len, self.opts.max_context));
        }
        None
    }

    /// Seven greedy drafts a request (block at the slot's committed length `p`, anchor at `p`). Every rank makes the same call with
    /// the same requests; `comm` sums across them. Synchronises `st`.
    pub fn propose(
        &mut self,
        reqs: &[ProposeReq],
        t: &TargetTables<'_>,
        table: &BlockTable,
        comm: &mut dyn DraftComm,
        opts: &ProposeOpts<'_>,
        st: &Stream,
    ) -> Result<ProposeOut, DraftError> {
        let b = reqs.len();
        if b == 0 {
            return Ok(ProposeOut::default());
        }
        if b > self.s.max_reqs {
            return refused(format!("{b} proposals, the drafter takes {}", self.s.max_reqs));
        }
        if opts.force.is_some_and(|f| f.len() != b) {
            return refused("forced tokens for a different number of proposals");
        }
        let geo = self.w.geo;
        let shard = geo.shard();
        if t.unembed.bytes() < shard.n * H * 2 || t.embed.bytes() < VOCAB_PADDED * H * 2 || t.embed_norm.bytes() < H * 2 {
            return refused("target tables smaller than the embedding / the rank's unembed shard");
        }
        for (i, r) in reqs.iter().enumerate() {
            if let Some(why) = self.refuse(r.slot) {
                return refused(format!("slot {}: {why}", r.slot));
            }
            if reqs[..i].iter().any(|o| o.slot == r.slot) {
                return refused(format!("slot {} proposed twice in one call", r.slot));
            }
            if r.anchor as usize >= VOCAB_PADDED {
                return refused(format!("anchor {} past the vocabulary", r.anchor));
            }
        }
        let (nq, nkv, inter, n) = (geo.nq(), geo.nkv(), geo.inter(), shard.n);
        let rows = b * BLOCK;
        let slot: Vec<i32> = reqs.iter().map(|r| r.slot as i32).collect();
        let pos: Vec<i32> = reqs.iter().map(|r| self.kv.book[r.slot].len as i32).collect();
        let mut drafts = vec![0i32; b * BLOCK];
        for (i, r) in reqs.iter().enumerate() {
            drafts[i * BLOCK] = r.anchor as i32;
            if let Some(f) = opts.force {
                for (j, &tok) in f[i].iter().enumerate() {
                    drafts[i * BLOCK + 1 + j] = tok as i32;
                }
            }
        }
        let s = &mut self.s;
        self.stage.upload(&mut s.req_slot, &slot, st)?;
        self.stage.upload(&mut s.req_p, &pos, st)?;
        self.stage.upload(&mut s.drafts, &drafts, st)?;
        let w = &self.w;
        let kv = &self.kv;
        unsafe {
            check(ffi::gb_i2d_block_input(
                t.embed.ptr(),
                t.embed_norm.ptr(),
                w.mask_embed.ptr(),
                s.drafts.ptr(),
                b as i32,
                w.layers[0].input_norm.ptr(),
                s.h.ptr(),
                s.x.ptr(),
                st.raw(),
            ))?;
        }
        let qkv_n = (nq + 2 * nkv) * HEAD_DIM;
        for l in 0..LAYERS {
            let dl = &w.layers[l];
            if l > 0 {
                unsafe {
                    check(ffi::gb_i2d_add_norm(s.h.ptr(), s.sum.ptr(), dl.input_norm.ptr(), s.x.ptr(), rows as i32, st.raw()))?
                };
            }
            linear(&s.x, H, &dl.w_qkv, &mut s.qkv, qkv_n, rows, H, qkv_n, LinOut::Bf16, st)?;
            unsafe {
                check(ffi::gb_i2d_block_prep(
                    s.qkv.ptr(),
                    qkv_n as i32,
                    nq as i32,
                    nkv as i32,
                    s.req_p.ptr(),
                    b as i32,
                    dl.q_norm.ptr(),
                    dl.k_norm.ptr(),
                    s.q_hat.ptr(),
                    s.kv_blk.ptr(),
                    st.raw(),
                ))?;
                let ring = LOCAL.iter().position(|&x| x == l);
                check(ffi::gb_i2d_attention(
                    s.q_hat.ptr(),
                    s.kv_blk.ptr(),
                    s.req_slot.ptr(),
                    s.req_p.ptr(),
                    b as i32,
                    ring.map_or(core::ptr::null_mut(), |i| kv.rings[i].ptr()),
                    RING_ROWS as i32,
                    kv.plane.ptr(),
                    table.buf.ptr(),
                    table.max_blocks as i32,
                    ring.is_some() as i32,
                    nkv as i32,
                    s.max_parts as i32,
                    s.part_ml.ptr(),
                    s.part_o.ptr(),
                    s.attn.ptr(),
                    st.raw(),
                ))?;
            }
            linear(&s.attn, nq * HEAD_DIM, &dl.w_o, &mut s.sum, H, rows, nq * HEAD_DIM, H, LinOut::F32OfBf16, st)?;
            comm.allreduce_sum_f32(&mut s.sum, rows * H, st)?;
            unsafe { check(ffi::gb_i2d_add_norm(s.h.ptr(), s.sum.ptr(), dl.post_norm.ptr(), s.x.ptr(), rows as i32, st.raw()))? };
            linear(&s.x, H, &dl.w_gu, &mut s.gu, 2 * inter, rows, H, 2 * inter, LinOut::Bf16, st)?;
            unsafe { check(ffi::gb_i2d_silu_mul(s.gu.ptr(), rows as i32, inter as i32, s.act.ptr(), st.raw()))? };
            linear(&s.act, inter, &dl.w_d, &mut s.sum, H, rows, inter, H, LinOut::F32OfBf16, st)?;
            comm.allreduce_sum_f32(&mut s.sum, rows * H, st)?;
        }
        // hd = the final norm of the block's rows (in x)
        unsafe { check(ffi::gb_i2d_add_norm(s.h.ptr(), s.sum.ptr(), w.norm.ptr(), s.x.ptr(), rows as i32, st.raw()))? };
        linear(&s.x, H, t.unembed, &mut s.base, n, rows, H, n, LinOut::Bf16, st)?;
        unsafe {
            check(ffi::gb_i2d_markov_concat(s.x.ptr(), kv.frnn.ptr(), s.req_slot.ptr(), b as i32, s.concat.ptr(), st.raw()))?
        };
        linear(&s.concat, 2 * H, &w.w_rnn_hi, &mut s.ctx_raw, RNN_OUT, b * DRAFTS, 2 * H, RNN_OUT, LinOut::F32, st)?;
        s.state.memset_range_async(0, b * MARKOV_RANK * 2, 0, st)?;
        let mut trace: Option<Vec<Trace>> = if opts.trace {
            st.sync()?;
            let mut v = vec![Trace::default(); b];
            for (i, tr) in v.iter_mut().enumerate() {
                tr.hd = vec![0u16; BLOCK * H];
                s.x.download_range(i * BLOCK * H * 2, &mut tr.hd)?;
                tr.frnn = vec![0u16; H];
                kv.frnn.download_range(reqs[i].slot * H * 2, &mut tr.frnn)?;
            }
            Some(v)
        } else {
            None
        };
        for step in 1..BLOCK {
            unsafe {
                check(ffi::gb_i2d_markov_step(
                    step as i32,
                    s.drafts.ptr(),
                    b as i32,
                    s.state.ptr(),
                    w.markov_w1.ptr(),
                    w.w_rnn_lo.ptr(),
                    s.ctx_raw.ptr(),
                    w.rnn_bias.ptr(),
                    s.latent.ptr(),
                    st.raw(),
                ))?;
                check(ffi::gb_i2d_markov_logits(
                    step as i32,
                    s.latent.ptr(),
                    b as i32,
                    w.fold_w.ptr(),
                    w.fold_b.ptr(),
                    s.base.ptr(),
                    n as i32,
                    shard.base as i32,
                    VOCAB_VALID as i32,
                    s.logits.ptr(),
                    st.raw(),
                ))?;
            }
            vocab::topk_local(&s.logits, n, shard, 1, geo.rank, geo.ranks, b, true, &mut s.exch, st)?;
            comm.allreduce_sum_f32(&mut s.exch, geo.ranks * b * 2, st)?;
            vocab::topk_merge(&s.exch, geo.ranks, b, 1, &mut s.vals, &mut s.ids, st)?;
            let dst = if opts.force.is_some() { &mut s.picked } else { &mut s.drafts };
            dst.copy_2d_from(step * 4, BLOCK * 4, &s.ids, 0, 4, 4, b, st)?;
            if let Some(v) = trace.as_mut() {
                st.sync()?;
                for (i, tr) in v.iter_mut().enumerate() {
                    let mut st16 = vec![0u16; MARKOV_RANK];
                    s.state.download_range(i * MARKOV_RANK * 2, &mut st16)?;
                    tr.state.extend_from_slice(&st16);
                    s.latent.download_range(i * MARKOV_RANK * 2, &mut st16)?;
                    tr.latent.extend_from_slice(&st16);
                    let mut lg = vec![0f32; n];
                    s.logits.download_range(i * n * 4, &mut lg)?;
                    tr.logits.extend_from_slice(&lg);
                }
            }
        }
        self.stage.sync(st)?;
        let mut out = vec![0i32; b * BLOCK];
        let src = if opts.force.is_some() { &s.picked } else { &s.drafts };
        src.download_range(0, &mut out)?;
        let tokens = out
            .chunks_exact(BLOCK)
            .map(|r| {
                let mut a = [0u32; DRAFTS];
                for (j, x) in a.iter_mut().enumerate() {
                    *x = r[1 + j] as u32;
                }
                a
            })
            .collect();
        Ok(ProposeOut { tokens, trace })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_geometry_follows_the_bind() {
        let g = Geometry::new(3, 4).unwrap();
        assert_eq!((g.nq(), g.nkv(), g.inter(), g.kv_row()), (12, 2, 4608, 512));
        assert_eq!(g.shard(), Shard { base: 150_768, n: 50_256 });
        let g1 = Geometry::new(0, 1).unwrap();
        assert_eq!((g1.nq(), g1.nkv(), g1.inter(), g1.kv_row(), g1.shard().n), (48, 8, 18_432, 2048, VOCAB_PADDED));
        assert!(Geometry::new(4, 4).is_err() && Geometry::new(0, 3).is_err());
    }

    #[test]
    fn the_attention_split_counts_context_groups_and_the_block() {
        assert_eq!(attn_parts(true, 0), 1);
        assert_eq!(attn_parts(false, 0), 1);
        assert_eq!(attn_parts(true, 1), 2);
        // a local block at 1,300 reads [276, 1300): tiles 1..=5, one group
        assert_eq!(attn_parts(true, 1300), 2);
        // global: 4,096 keys = 16 tiles = one group; one more key opens a second
        assert_eq!(attn_parts(false, 4096), 2);
        assert_eq!(attn_parts(false, 4097), 3);
        assert_eq!(attn_parts(false, 1 << 20), 257);
    }

    #[test]
    fn the_rings_keep_the_window_until_a_write_nine_rows_ahead() {
        let mut b = SlotBook::default();
        assert!(b.refuse_propose().is_some(), "nothing committed");
        b.committed(0, 1100);
        assert_eq!(b.refuse_propose(), None);
        // verify rows 1100..=1107 committed, then a rewrite back to 1100 (7 rejected): the window [76, 1100) is still there
        b.committed(1100, 8);
        b.committed(1100, 1);
        assert_eq!((b.len, b.high, b.frnn_at), (1101, Some(1107), Some(1100)));
        assert_eq!(b.refuse_propose(), None);
        // a rewrite 9 rows back is refused: position 1100 - 1024 + ... was overwritten
        let mut c = SlotBook::default();
        c.committed(0, 1200);
        c.committed(1190, 1);
        assert!(c.refuse_propose().unwrap().contains("rings"));
        // short contexts never wrap
        let mut d = SlotBook::default();
        d.committed(0, 20);
        d.committed(5, 1);
        assert_eq!(d.refuse_propose(), None);
    }

    #[test]
    fn f_rnn_must_come_from_the_last_committed_row() {
        let mut b = SlotBook { len: 10, high: Some(9), frnn_at: Some(8) };
        assert!(b.refuse_propose().unwrap().contains("f_rnn"));
        b.committed(9, 1);
        assert_eq!(b.refuse_propose(), None);
    }

    #[test]
    fn alpha_is_the_row_softmax() {
        let mut fw = vec![0u16; MIXES * TAPS];
        fw[TAPS] = 0x3f80; // 1.0 in row 1
        let a = fuse_alpha(&fw);
        assert!((a[..TAPS].iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert_eq!(a[0], 0.125);
        let e = std::f64::consts::E;
        assert_eq!(a[TAPS], (e / (e + 7.0)) as f32);
    }

    #[test]
    fn the_state_matches_the_family_memory_model() {
        // families/inkling2/memory.rs: 4 rings of 1,032 positions x 1 KiB at TP4, and 1 KiB a token for layer 2
        let g = Geometry::new(0, 4).unwrap();
        assert_eq!(DraftKv::slot_bytes(g), 4 * 1032 * 1024 + 4608 * 2);
        assert_eq!(DraftKv::page_bytes(g), 256 * 1024);
    }

    #[test]
    fn slices_cut_rows_and_columns() {
        let v: Vec<u16> = (0..12).collect();
        assert_eq!(row_slice(&v, 4, 1, 2), vec![4, 5, 6, 7]);
        assert_eq!(col_slice(&v, 4, 1, 3), vec![1, 2, 5, 6, 9, 10]);
    }
}
