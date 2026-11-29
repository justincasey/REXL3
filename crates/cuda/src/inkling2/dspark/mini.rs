//! The Mini's block drafter on one GPU (the port spec §4, the DSpark reference oracle): the Small's drafter ([`super`]) at the Mini's
//! geometry, with the linears as dense EXL3 launches.
//!
//! | | Small ([`super`]) | Mini (here) |
//! |---|---|---|
//! | hidden / layers / global layer | 4,608 / 5 / 2 | 2,304 / 3 / 1 (locals 0 and 2) |
//! | query / KV heads, GQA | 48 / 8 (TP4: 12 / 2), 6 | 24 / 8, 3 |
//! | MLP width | 18,432 | 9,216 |
//! | taps, mixes | 8 (target layers 5, 11 .. 41, final norm), 6 | 4 (the input partial of visits 5, 23, 41 and the final-norm output), 4 |
//! | linears | bf16, TP4 cuts, fp32 partial all-reduces | EXL3 4-bit, TP1, one rounded bf16 output (`exl3_project`, a launch a tensor) |
//! | unembed | bf16 shard, folded with `hidden_out` at load | EXL3 6-bit (the target's own [`Exl3Weights`]), folded at load (below) |
//!
//! The kernels are the Small's (`csrc/inkling2_dspark.cu`, one set of template parameters a model); what differs is only which tensors feed
//! them: q, k, v, the context k and v, gate and up are separate EXL3 launches into separate buffers (the kernels take them by pointer), `o_proj`
//! and `down_proj` store bf16 and `add_norm` reads it.
//!
//! # The Markov head over EXL3 (UNKNOWN-17)
//!
//! `rnn_proj` is one EXL3 tensor over the whole 5,120-wide input `[state | markov_w1(prev) | hidden | f_rnn]`, so its two column halves are not
//! separate matrices. The kernel is linear in the input, so each half is the same tensor applied to an input whose other half is zero: the
//! context half `[0 | 0 | hidden | f_rnn]` once for the block (rows `b * 7`), the step half `[state | w1(prev) | 0 | 0]` every step. The gate
//! kernel adds them in the Small's order, `raw = fp32(y_step + fp32(y_ctx + bias))`; the bias is the group's bf16 bias, added in fp32 (not
//! through the EXL3 kernel's fp16 bias).
//!
//! The unembed fold is the oracle's variant (a), `fold_W = bf16(U . H_out)`, `fold_b = bf16(U . b_out)`, built once at load through the
//! unembed's own EXL3 launch, so nothing is dequantised and the target's unembed stays EXL3: `hidden_out` applied to the 256 unit vectors
//! gives `H_out^T` (f32 `[256][2304]`), the unembed applied to those 256 rows gives `fold_W^T` (f32 `[256][201,088]`), and to `b_out` gives `fold_b`;
//! `fold_pack` transposes and rounds. Each step then costs one `[201,088][256]` bf16 read ([`MiniDraftWeights::bytes`]), not an EXL3 unembed
//! launch. The two EXL3 launches round their rotated input to fp16 as every dense EXL3 launch does, so the engine's fold differs from the
//! oracle's float64 one by that rounding (`kernels-dense` measured 5.6e-4 to 9.2e-4 of a row's rms for a dense launch; the drafts it
//! gives are compared with the oracle's end to end in `tests/inkling2_dspark.rs`); variants (b) and (c) of the oracle (no bf16
//! store; no fold, `hidden_out` then the unembed every step: +7 EXL3 unembed launches a round) are not built.

#![allow(clippy::too_many_arguments)]

use super::{
    ffi, refused, CommitSeg, DraftError, DrafterOptions, PlaneFmt, ProposeOpts, ProposeOut, ProposeReq, SlotBook, Trace, BLOCK,
    COMMIT_CHUNK, DRAFTS, HEAD_DIM, MARKOV_RANK, PAGE_TOKENS, RING_ROWS, WINDOW,
};
use crate::attention::BlockTable;
use crate::exl3_linear::{Dtype, Exl3Weights};
use crate::inkling2::linear::{exl3_project, exl3_workspace_bytes, Exl3Out};
use crate::inkling2::vocab;
use crate::inkling2::{check, VOCAB_VALID};
use crate::rt::{Block, CudaError, DevBuf, HostStage, Stream};
use gb_exl3::checkpoint::LoadedGroup;
use gb_exl3::Codebook;
use std::sync::Arc;

/// Model width.
pub const H: usize = 2304;
/// Draft layers.
pub const LAYERS: usize = 3;
/// The global (full-context) draft layer; layers 0 and 2 slide over [`WINDOW`] positions.
pub const GLOBAL_LAYER: usize = 1;
/// The local layers in ring order.
const LOCAL: [usize; 2] = [0, 2];
/// Target features a committed row brings: the input partial of visits 5, 23, 41 and the final-norm output.
pub const TAPS: usize = 4;
/// Elements of one row of taps.
pub const TAP_ROW: usize = TAPS * H;
/// Feature mixes: one a draft layer, then the Markov head's.
pub const MIXES: usize = LAYERS + 1;
pub const HEADS: usize = 24;
pub const KV_HEADS: usize = 8;
/// Query heads a KV head.
pub const GQA: usize = HEADS / KV_HEADS;
pub const INTER: usize = 9_216;
/// bf16 elements of one cached position of one layer: K of the 8 KV heads, then V.
pub const KV_ROW: usize = 2 * KV_HEADS * HEAD_DIM;
/// Columns of the target's EXL3 unembed (the 201,024-token vocabulary padded to a multiple of 128) and the rows of the folded head.
pub const VOCAB_COLS: usize = crate::inkling2::mini::VOCAB_EXL3;
/// Rows of the target's embedding table (a drafter anchor id is below it).
pub const EMBED_ROWS: usize = crate::inkling2::VOCAB_PADDED;
/// `rnn_proj`'s input width `[state 256 | markov_w1(prev) 256 | hidden 2,304 | f_rnn 2,304]` and output `[gate | cand | out]`.
const RNN_IN: usize = 2 * MARKOV_RANK + 2 * H;
const RNN_OUT: usize = 3 * MARKOV_RANK;
/// Where `[hidden | f_rnn]` starts in `rnn_proj`'s input.
const RNN_HI: usize = 2 * MARKOV_RANK;
const QKV_Q: usize = HEADS * HEAD_DIM;
const KV_W: usize = KV_HEADS * HEAD_DIM;

// ---------------------------------------------------------------------------------------------------------------- host weights

/// One draft layer's host side: the BF16 vectors (bits) and the EXL3 groups, as `mtp.safetensors` holds them.
#[derive(Clone, Debug)]
pub struct MiniLayerHost {
    pub dflare_norm: Vec<u16>,
    pub input_norm: Vec<u16>,
    pub post_attention_norm: Vec<u16>,
    pub q_norm: Vec<u16>,
    pub k_norm: Vec<u16>,
    pub k_norm_ctx: Vec<u16>,
    pub q_proj: LoadedGroup,
    pub k_proj: LoadedGroup,
    pub v_proj: LoadedGroup,
    pub o_proj: LoadedGroup,
    pub k_proj_ctx: LoadedGroup,
    pub v_proj_ctx: LoadedGroup,
    pub gate_proj: LoadedGroup,
    pub up_proj: LoadedGroup,
    pub down_proj: LoadedGroup,
}

/// The Markov head's host side.
#[derive(Clone, Debug)]
pub struct MiniMarkovHost {
    pub dflare_norm: Vec<u16>,
    /// `[768 <- 5120]`, with its bf16 bias in the group.
    pub rnn_proj: LoadedGroup,
    /// bf16 `[201024][256]`
    pub markov_w1: Vec<u16>,
    /// `[2304 <- 256]`, with its bf16 bias in the group.
    pub hidden_out: LoadedGroup,
}

/// The drafter's host weights (`mtp.safetensors`).
#[derive(Clone, Debug)]
pub struct MiniHostDrafter {
    /// bf16 `[4][4]`: rows 0-2 the draft layers', row 3 the Markov head's.
    pub fuse_weight: Vec<u16>,
    pub mask_embed: Vec<u16>,
    pub norm: Vec<u16>,
    pub layers: Vec<MiniLayerHost>,
    pub markov: MiniMarkovHost,
}

fn group_shape(g: &LoadedGroup) -> (usize, usize, usize, Codebook, bool) {
    (g.group.k, g.group.n, g.group.bits.twice() as usize / 2, g.group.codebook, g.bias.is_some())
}

impl MiniHostDrafter {
    /// Every tensor at the size the Mini's geometry implies, or the first one that is not: BF16 vectors by length, EXL3 groups by `(in, out)`,
    /// a whole number of bits, the `mul1` codebook, and the bias where the head has one.
    pub fn check(&self) -> Result<(), DraftError> {
        let mut bad: Option<String> = None;
        let mut note = |n: String, ok: bool| {
            if !ok && bad.is_none() {
                bad = Some(n);
            }
        };
        note("fuse_weight".into(), self.fuse_weight.len() == MIXES * TAPS);
        note("mask_embed".into(), self.mask_embed.len() == H);
        note("norm".into(), self.norm.len() == H);
        note("layers".into(), self.layers.len() == LAYERS);
        let mut lin = |name: String, g: &LoadedGroup, k: usize, n: usize, bias: bool| {
            let (gk, gn, bits, cb, hb) = group_shape(g);
            note(
                format!("{name}: EXL3 {gk} -> {gn}, {bits}-bit {cb:?}, bias {hb}; the geometry has {k} -> {n}, a mul1 group, bias {bias}"),
                (gk, gn, cb, hb) == (k, n, Codebook::Mul1, bias) && g.group.bits.twice() % 2 == 0 && bits >= 1,
            );
        };
        for (l, x) in self.layers.iter().enumerate() {
            for (n, g, k, o) in [
                ("q_proj", &x.q_proj, H, QKV_Q),
                ("k_proj", &x.k_proj, H, KV_W),
                ("v_proj", &x.v_proj, H, KV_W),
                ("o_proj", &x.o_proj, QKV_Q, H),
                ("k_proj_ctx", &x.k_proj_ctx, H, KV_W),
                ("v_proj_ctx", &x.v_proj_ctx, H, KV_W),
                ("gate_proj", &x.gate_proj, H, INTER),
                ("up_proj", &x.up_proj, H, INTER),
                ("down_proj", &x.down_proj, INTER, H),
            ] {
                lin(format!("layers.{l}.{n}"), g, k, o, false);
            }
        }
        lin("markov_head.rnn_proj".into(), &self.markov.rnn_proj, RNN_IN, RNN_OUT, true);
        lin("markov_head.hidden_out".into(), &self.markov.hidden_out, MARKOV_RANK, H, true);
        for (l, x) in self.layers.iter().enumerate() {
            for (n, v, w) in [
                ("dflare_norm", &x.dflare_norm, H),
                ("input_norm", &x.input_norm, H),
                ("post_attention_norm", &x.post_attention_norm, H),
                ("q_norm", &x.q_norm, HEAD_DIM),
                ("k_norm", &x.k_norm, HEAD_DIM),
                ("k_norm_ctx", &x.k_norm_ctx, HEAD_DIM),
            ] {
                note(format!("layers.{l}.{n}: {} elements, the geometry has {w}", v.len()), v.len() == w);
            }
        }
        note("markov_head.dflare_norm".into(), self.markov.dflare_norm.len() == H);
        note("markov_head.markov_w1".into(), self.markov.markov_w1.len() == EMBED_ROWS * MARKOV_RANK);
        match bad {
            Some(n) => refused(format!("{n}: not the Mini's geometry")),
            None => Ok(()),
        }
    }
}

/// `alpha = fp32(softmax(fuse_weight))` row-wise over [`TAPS`] taps, the softmax in f64 (the oracle's and the kernels' mixing weights).
pub fn fuse_alpha(fuse_weight: &[u16]) -> Vec<f32> {
    let mut a = vec![0f32; fuse_weight.len()];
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

/// The bf16 bits of a group's bias (values that were bf16 in the checkpoint: the conversion is exact).
fn bias_bits(g: &LoadedGroup) -> Vec<u16> {
    g.bias.as_ref().map_or_else(Vec::new, |b| b.iter().map(|&v| ((v as f32).to_bits() >> 16) as u16).collect())
}

/// The group's EXL3 tensor without its bias (the heads' bf16 biases are added in fp32 by the kernels, not as the kernel's fp16 bias).
fn exl3_no_bias(g: &LoadedGroup) -> Result<Exl3Weights, CudaError> {
    if g.bias.is_none() {
        return Exl3Weights::from_loaded(g);
    }
    let mut c = g.clone();
    c.bias = None;
    Exl3Weights::from_loaded(&c)
}

// ---------------------------------------------------------------------------------------------------------------- device weights

struct DevLayer {
    input_norm: DevBuf,
    post_norm: DevBuf,
    q_norm: DevBuf,
    k_norm: DevBuf,
    k_norm_ctx: DevBuf,
    q: Exl3Weights,
    k: Exl3Weights,
    v: Exl3Weights,
    o: Exl3Weights,
    k_ctx: Exl3Weights,
    v_ctx: Exl3Weights,
    gate: Exl3Weights,
    up: Exl3Weights,
    down: Exl3Weights,
}

/// The drafter's weights on the device, with the Markov head folded into the unembed's columns.
pub struct MiniDraftWeights {
    layers: Vec<DevLayer>,
    mask_embed: DevBuf,
    norm: DevBuf,
    /// `[4][2304]`: the layers' `dflare_norm`, then the Markov head's
    mix_norms: DevBuf,
    /// f32 `[4][4]`
    alpha: DevBuf,
    rnn: Exl3Weights,
    /// bf16 `[768]`
    rnn_bias: DevBuf,
    markov_w1: DevBuf,
    /// `[201088][256]` and `[201088]`: `bf16(U . hidden_out)`, `bf16(U . hidden_out_bias)` over the unembed's columns
    fold_w: DevBuf,
    fold_b: DevBuf,
    /// `hidden_out` `[256 -> 2304]` and its bf16 bias `[2304]`, kept for variant (c) (no fold; [`MarkovVariant::Unfolded`])
    hidden_out: Exl3Weights,
    hidden_out_bias: DevBuf,
    /// DraftSlim's proxy of `fold_w` (None when `REXL3_INKLING2_LOOP_DRAFT_SLIM=0`)
    slim: Option<SlimProxy>,
}

fn cat(parts: &[&[u16]]) -> Vec<u16> {
    parts.iter().flat_map(|p| p.iter().copied()).collect()
}

fn bf16_bits_of(x: f32) -> u16 {
    (x.to_bits() >> 16) as u16
}

impl MiniDraftWeights {
    /// Uploads `host` and folds the Markov head into `unembed` (the target's EXL3 unembed, `[2304 -> 201,088]`; see the module doc).
    /// Synchronises `st`; the fold's temporaries (about 0.4 GB) are freed before it returns.
    pub fn upload(host: &MiniHostDrafter, unembed: &Exl3Weights, st: &Stream) -> Result<Self, DraftError> {
        host.check()?;
        if (unembed.k, unembed.n) != (H, VOCAB_COLS) {
            return refused(format!("the unembed is {} -> {}, the drafter folds into {H} -> {VOCAB_COLS}", unembed.k, unembed.n));
        }
        let up = |v: &[u16]| DevBuf::from_slice(v);
        let ex = |g: &LoadedGroup| Exl3Weights::from_loaded(g);
        let mut layers = Vec::with_capacity(LAYERS);
        for l in &host.layers {
            layers.push(DevLayer {
                input_norm: up(&l.input_norm)?,
                post_norm: up(&l.post_attention_norm)?,
                q_norm: up(&l.q_norm)?,
                k_norm: up(&l.k_norm)?,
                k_norm_ctx: up(&l.k_norm_ctx)?,
                q: ex(&l.q_proj)?,
                k: ex(&l.k_proj)?,
                v: ex(&l.v_proj)?,
                o: ex(&l.o_proj)?,
                k_ctx: ex(&l.k_proj_ctx)?,
                v_ctx: ex(&l.v_proj_ctx)?,
                gate: ex(&l.gate_proj)?,
                up: ex(&l.up_proj)?,
                down: ex(&l.down_proj)?,
            });
        }
        let mix: Vec<&[u16]> =
            host.layers.iter().map(|l| l.dflare_norm.as_slice()).chain([host.markov.dflare_norm.as_slice()]).collect();
        let m = &host.markov;
        let mut w = MiniDraftWeights {
            layers,
            mask_embed: up(&host.mask_embed)?,
            norm: up(&host.norm)?,
            mix_norms: up(&cat(&mix))?,
            alpha: DevBuf::from_slice(&fuse_alpha(&host.fuse_weight))?,
            rnn: exl3_no_bias(&m.rnn_proj)?,
            rnn_bias: up(&bias_bits(&m.rnn_proj))?,
            markov_w1: up(&m.markov_w1)?,
            fold_w: DevBuf::alloc(VOCAB_COLS * MARKOV_RANK * 2)?,
            fold_b: DevBuf::alloc(VOCAB_COLS * 2)?,
            hidden_out: exl3_no_bias(&m.hidden_out)?,
            hidden_out_bias: up(&bias_bits(&m.hidden_out))?,
            slim: None,
        };
        w.fold(&m.hidden_out, unembed, st)?;
        if slim_from_env()? {
            w.slim = Some(SlimProxy::build(&w.fold_w, st)?);
        }
        Ok(w)
    }

    /// `fold_w`, `fold_b` from `hidden_out` and the EXL3 unembed (module doc).
    fn fold(&self, hidden_out: &LoadedGroup, unembed: &Exl3Weights, st: &Stream) -> Result<(), DraftError> {
        let ho = &self.hidden_out;
        let r = MARKOV_RANK;
        // the identity (bf16, exact) through hidden_out: row j is H_out's column j, f32 [256][2304]
        let mut eye = vec![0u16; r * r];
        for j in 0..r {
            eye[j * r + j] = bf16_bits_of(1.0);
        }
        let eye = DevBuf::from_slice(&eye)?;
        let mut hout_t = DevBuf::alloc(r * H * 4)?;
        let mut ws = DevBuf::alloc(ho.big_workspace_bytes(r).max(unembed.big_workspace_bytes(r)).max(unembed.workspace_bytes(1)))?;
        ho.forward_big(&eye, &mut hout_t, r, Dtype::BF16, Dtype::F32, &mut ws, st)?;
        // the unembed through those rows (f32 in, f32 out): f32 [256][201088] = fold_W^T
        let mut ft = DevBuf::alloc(r * VOCAB_COLS * 4)?;
        unembed.forward_big(&hout_t, &mut ft, r, Dtype::F32, Dtype::F32, &mut ws, st)?;
        // and through the bias (one row, the bf16 values as f32)
        let b: Vec<f32> = bias_bits(hidden_out).iter().map(|&x| f32::from_bits((x as u32) << 16)).collect();
        let b = DevBuf::from_slice(&b)?;
        let mut fb = DevBuf::alloc(VOCAB_COLS * 4)?;
        unembed.forward(&b, &mut fb, 1, Dtype::F32, Dtype::F32, &mut ws, st)?;
        unsafe {
            check(ffi::gb_i2d_fold_pack(
                ft.ptr(),
                VOCAB_COLS as i64,
                fb.ptr(),
                VOCAB_COLS as i32,
                self.fold_w.ptr(),
                self.fold_b.ptr(),
                st.raw(),
            ))?;
        }
        st.sync()?;
        Ok(())
    }

    fn exl3s(&self) -> impl Iterator<Item = &Exl3Weights> {
        self.layers
            .iter()
            .flat_map(|l| [&l.q, &l.k, &l.v, &l.o, &l.k_ctx, &l.v_ctx, &l.gate, &l.up, &l.down])
            .chain(std::iter::once(&self.rnn))
    }

    /// Device bytes the uploaded weights hold (the fold's `fold_w` / `fold_b` and `alpha` included; the temporaries are freed).
    pub fn bytes(&self) -> u64 {
        let ex = |w: &Exl3Weights| w.buffers().iter().map(|(_, b)| b.bytes()).sum::<usize>();
        let layers: usize = self
            .layers
            .iter()
            .map(|l| {
                [&l.input_norm, &l.post_norm, &l.q_norm, &l.k_norm, &l.k_norm_ctx].iter().map(|b| b.bytes()).sum::<usize>()
                    + [&l.q, &l.k, &l.v, &l.o, &l.k_ctx, &l.v_ctx, &l.gate, &l.up, &l.down].iter().map(|w| ex(w)).sum::<usize>()
            })
            .sum();
        let rest: usize = [
            &self.mask_embed,
            &self.norm,
            &self.mix_norms,
            &self.alpha,
            &self.rnn_bias,
            &self.markov_w1,
            &self.fold_w,
            &self.fold_b,
            &self.hidden_out_bias,
        ]
        .iter()
        .map(|b| b.bytes())
        .sum::<usize>()
            + ex(&self.rnn)
            + ex(&self.hidden_out)
            + self.slim.as_ref().map_or(0, |s| s.vr.bytes() + s.proxy.bytes());
        (layers + rest) as u64
    }

    /// Bytes of EXL3 workspace every launch of the drafter fits in, for `max_reqs` requests (the commit's 512-row chunks, the block's 8
    /// rows a request, the Markov head's 7).
    fn workspace_bytes(&self, max_reqs: usize, variant: MarkovVariant) -> usize {
        let need = |w: &Exl3Weights, rows: usize| exl3_workspace_bytes(w, rows.min(128)).max(exl3_workspace_bytes(w, rows));
        let block = max_reqs * BLOCK;
        let mut ws = 0usize;
        for l in &self.layers {
            for w in [&l.q, &l.k, &l.v, &l.o, &l.gate, &l.up, &l.down] {
                ws = ws.max(need(w, block));
            }
            for w in [&l.k_ctx, &l.v_ctx] {
                ws = ws.max(need(w, COMMIT_CHUNK));
            }
        }
        ws = ws.max(need(&self.rnn, block));
        if variant == MarkovVariant::Unfolded {
            ws = ws.max(need(&self.hidden_out, max_reqs));
        }
        ws
    }
}

// ---------------------------------------------------------------------------------------------------------------- state

/// One slot's drafter state: the two local layers' rings and `f_rnn` per slot, the global layer's page plane.
pub struct MiniKv {
    /// `[slots][RING_ROWS][KV_ROW]` bf16 for draft layers 0 and 2.
    rings: Vec<DevBuf>,
    /// `pages` pages of [`MiniKv::page_bytes`]: layer 1 at the target's page ids.
    plane: DevBuf,
    /// `[slots][2304]` bf16.
    frnn: DevBuf,
    fmt: PlaneFmt,
    slots: usize,
    pages: usize,
    book: Vec<SlotBook>,
}

impl MiniKv {
    pub fn new(slots: usize, pages: usize, plane: PlaneFmt) -> Result<Self, DraftError> {
        if slots == 0 || pages == 0 {
            return refused("a drafter state of no slots or no pages");
        }
        let rings = (0..LOCAL.len()).map(|_| DevBuf::zeroed(Self::ring_bytes() * slots)).collect::<Result<Vec<_>, _>>()?;
        Ok(MiniKv {
            rings,
            plane: DevBuf::zeroed(pages * Self::page_bytes(plane) as usize)?,
            frnn: DevBuf::zeroed(slots * H * 2)?,
            fmt: plane,
            slots,
            pages,
            book: vec![SlotBook::default(); slots],
        })
    }

    fn ring_bytes() -> usize {
        RING_ROWS * KV_ROW * 2
    }

    /// Fixed bytes a slot holds (the two rings and `f_rnn`).
    pub fn slot_bytes() -> u64 {
        (LOCAL.len() * Self::ring_bytes() + H * 2) as u64
    }

    /// Bytes a page of the target's pool adds (layer 1's 256 positions): bf16 `256 x 2,048 x 2`, or int8 values plus one exponent byte a (position, K|V head).
    pub fn page_bytes(plane: PlaneFmt) -> u64 {
        (match plane {
            PlaneFmt::Bf16 => PAGE_TOKENS * KV_ROW * 2,
            PlaneFmt::Int8 => PAGE_TOKENS * (KV_ROW + 2 * KV_HEADS),
        }) as u64
    }

    pub fn bytes(&self) -> u64 {
        (self.rings.iter().map(|r| r.bytes()).sum::<usize>() + self.plane.bytes() + self.frnn.bytes()) as u64
    }

    pub fn plane_fmt(&self) -> PlaneFmt {
        self.fmt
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

    pub fn reset_slot(&mut self, slot: usize) {
        self.book[slot] = SlotBook::default();
    }

    /// The K/V cached for `slot` at `pos` on draft layer `layer` as bf16 ([`KV_ROW`] elements: K heads then V heads; an int8 plane dequantised, which bf16 holds exactly; tests).
    pub fn read_position(&self, layer: usize, slot: usize, pos: usize, table: &[u32], st: &Stream) -> Result<Vec<u16>, DraftError> {
        st.sync()?;
        let mut out = vec![0u16; KV_ROW];
        if layer == GLOBAL_LAYER {
            let page = table[pos / PAGE_TOKENS] as usize;
            let t = pos % PAGE_TOKENS;
            match self.fmt {
                PlaneFmt::Bf16 => self.plane.download_range((page * PAGE_TOKENS + t) * KV_ROW * 2, &mut out)?,
                PlaneFmt::Int8 => {
                    let pb = PAGE_TOKENS * (KV_ROW + 2 * KV_HEADS);
                    let mut q = vec![0i8; KV_ROW];
                    self.plane.download_range(page * pb + t * KV_ROW, &mut q)?;
                    let mut e = vec![0i8; 2 * KV_HEADS];
                    self.plane.download_range(page * pb + PAGE_TOKENS * KV_ROW + t * 2 * KV_HEADS, &mut e)?;
                    for (c, o) in out.iter_mut().enumerate() {
                        let v = q[c] as f32 * 2f32.powi(e[c / HEAD_DIM] as i32);
                        *o = bf16_bits_of(v); // exact: 7 significant bits
                    }
                }
            }
        } else {
            let ring = &self.rings[LOCAL.iter().position(|&l| l == layer).expect("a local draft layer")];
            ring.download_range((slot * RING_ROWS + pos % RING_ROWS) * KV_ROW * 2, &mut out)?;
        }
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

/// The target's tables a proposal reads: the whole embedding and its norm (the anchor's normalised embedding) and the EXL3 unembed (the base logits).
#[derive(Clone, Copy)]
pub struct MiniTargetTables<'a> {
    /// `model.llm.embed.weight` bf16 `[201024][2304]`
    pub embed: &'a DevBuf,
    /// `model.llm.embed_norm.weight` bf16 `[2304]`
    pub embed_norm: &'a DevBuf,
    /// `model.llm.unembed` EXL3 `[2304 -> 201088]` (the tensor the weights were folded with)
    pub unembed: &'a Exl3Weights,
}

/// Scratch bytes independent of `max_reqs`: the commit's mixes, its K and V rows and row lists.
pub fn scratch_fixed_bytes() -> u64 {
    (LAYERS * COMMIT_CHUNK * H * 2 + 2 * COMMIT_CHUNK * KV_W * 2 + 3 * COMMIT_CHUNK * 4) as u64
}

/// Partials the attention of a request at block start `p` uses in draft layer `local` (the Mini's partition: the local layers' context groups of
/// a tile a partial, the global layer's of `max(2, ceil(tiles / 32))` tiles, plus the block): the host twin of the kernel's split
/// ([`mini_attn_parts_device`]).
pub fn mini_attn_parts(local: bool, p: usize) -> usize {
    let lo = if local { p.saturating_sub(WINDOW) } else { 0 };
    if p <= lo {
        return 1;
    }
    let tiles = (p - 1) / PAGE_TOKENS - lo / PAGE_TOKENS + 1;
    let group = if local { 1 } else { (((p - 1) / PAGE_TOKENS + 1).div_ceil(32)).max(2) };
    tiles.div_ceil(group) + 1
}

/// The kernel's own count (tests compare it with [`mini_attn_parts`]).
pub fn mini_attn_parts_device(local: bool, p: usize) -> usize {
    unsafe { ffi::gb_i2d_attn_parts_mini(local as i32, p as i32).max(0) as usize }
}

/// The most partials any request of a context up to `max_context` positions has in any layer (the global layer's count is not monotone in `p`:
/// the group grows with the context), at least 2: the partial buffers' size.
pub fn mini_max_parts(max_context: usize) -> usize {
    (1..=max_context.max(1)).step_by(PAGE_TOKENS).map(|p| mini_attn_parts(false, p).max(mini_attn_parts(true, p))).max().unwrap_or(1).max(2)
}

/// Scratch bytes a proposal slot of `max_reqs` adds (partials sized for `max_context`); the EXL3 workspace is counted separately
/// ([`MiniDrafter::workspace_bytes`]).
pub fn scratch_bytes_per_req(max_context: usize) -> u64 {
    let mp = mini_max_parts(max_context);
    let rows = BLOCK;
    let b = rows * H * 2 * 2 // h, x
        + rows * (QKV_Q + 2 * KV_W) * 2 // q, k, v
        + 2 * rows * QKV_Q * 2 // q_hat, attn
        + rows * KV_ROW * 2 // kv_blk
        + rows * H * 2 // br
        + 3 * rows * INTER * 2 // g, u, act
        + mp * HEADS * BLOCK * (2 + HEAD_DIM) * 4 // part_ml, part_o
        + rows * VOCAB_COLS * 2 // base
        + VOCAB_COLS * 4 // logits
        + vocab::split_part_bytes(1, VOCAB_COLS, 1) // part (the split top-1's candidates)
        + 2 * 4 // vals, ids
        + DRAFTS * RNN_IN * 2 // rctx
        + RNN_IN * 2 // rin
        + DRAFTS * RNN_OUT * 4 // ctx_raw
        + RNN_OUT * 4 // y_step
        + 2 * MARKOV_RANK * 2 // state, latent
        + 2 * BLOCK * 4 // drafts, picked
        + VOCAB_COLS * 4 + SLIM_BLOCKS * 8 + 8 + 4 // slim: scores, pmax (two a block), key, done
        + 4 * 4; // req_slot, req_p, seg_last, seg_slot
    b as u64
}

/// Device bytes [`MiniDrafter::new`] allocates for `o` over weights `w` (the state, the scratch and the EXL3 workspace; not the weights):
/// `slots * slot_bytes + pages * page_bytes + scratch_fixed_bytes + max_reqs * scratch_bytes_per_req + workspace`; the folded Markov head
/// ([`MarkovVariant::Folded`]).
pub fn planned_bytes(w: &MiniDraftWeights, o: &DrafterOptions) -> u64 {
    planned_bytes_for(w, o, MarkovVariant::Folded)
}

/// [`planned_bytes`] for a Markov head variant: variant (c) adds [`markov_c_bytes`] and `hidden_out`'s workspace.
pub fn planned_bytes_for(w: &MiniDraftWeights, o: &DrafterOptions, variant: MarkovVariant) -> u64 {
    o.slots as u64 * MiniKv::slot_bytes()
        + o.pages as u64 * MiniKv::page_bytes(o.plane)
        + scratch_fixed_bytes()
        + o.max_reqs as u64 * scratch_bytes_per_req(o.max_context)
        + w.workspace_bytes(o.max_reqs, variant) as u64
        + if variant == MarkovVariant::Unfolded { markov_c_bytes(o.max_reqs) } else { 0 }
}

/// How the Markov head's logits come from the target's unembed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum MarkovVariant {
    /// Variant (a): `hidden_out` folded into the unembed at load (`fold_w`, `fold_b`); one bf16 `[201,088][256]` read a step.
    #[default]
    Folded,
    /// Variant (c): no fold; every step `hid = bf16(hidden_out(latent) + bias)` then `delta = bf16(unembed(hid))` through the target's EXL3
    /// unembed (7 extra EXL3 unembed launches a round).
    Unfolded,
}

/// Device bytes of variant (c)'s scratch: `hid` bf16 `[max_reqs][2304]`, `delta` bf16 `[max_reqs][VOCAB_COLS]`, `y` f32 `[max_reqs][2304]`.
pub fn markov_c_bytes(max_reqs: usize) -> u64 {
    (max_reqs * (H * 2 + VOCAB_COLS * 2 + H * 4)) as u64
}

/// The variant `REXL3_INKLING2_LOOP_MARKOV` names: `a` or empty (or unset) folded, `c` unfolded, anything else refused.
fn markov_variant_from_env() -> Result<MarkovVariant, DraftError> {
    match std::env::var("REXL3_INKLING2_LOOP_MARKOV").as_deref() {
        Err(_) | Ok("") | Ok("a") => Ok(MarkovVariant::Folded),
        Ok("c") => Ok(MarkovVariant::Unfolded),
        Ok(other) => refused(format!("REXL3_INKLING2_LOOP_MARKOV={other:?}: expected a or c")),
    }
}

/// Variant (c)'s scratch.
struct MarkovC {
    hid: DevBuf,
    delta: DevBuf,
    y: DevBuf,
}

impl MarkovC {
    fn new(max_reqs: usize) -> Result<Self, CudaError> {
        Ok(MarkovC {
            hid: DevBuf::alloc(max_reqs * H * 2)?,
            delta: DevBuf::alloc(max_reqs * VOCAB_COLS * 2)?,
            y: DevBuf::alloc(max_reqs * H * 4)?,
        })
    }
}

// ---------------------------------------------------------------------------------------------------------------- DraftSlim
//
// The Markov head's winner of a step is the argmax over 200,058 rows of `bf16(30 tanh(bf16(base + bf16(latent . fold_w[v] + fold_b[v])) / 30))`: a
// read of the whole 103 MB folded table every step, seven times a proposal. The slim path scores every row with a rank-16 PCA proxy of `fold_w`
// (6.4 MB, read from the L2 after the first step), takes the rows near the top, and evaluates only those exactly (the full kernel's arithmetic, so a
// candidate's logit is the same bits). The lab tests `slim_picks_the_full_heads_winner` and `slim_proposal_timing` measure what is exact and what it saves.

/// Columns of the proxy table (`SL_RANK` in `inkling2_dspark.cu`).
pub const SLIM_RANK: usize = 16;
/// Vocabulary rows one scan block covers (`SL_ROWS`) and the blocks a request's scan has.
pub const SLIM_ROWS: usize = 1024;
pub const SLIM_BLOCKS: usize = VOCAB_COLS.div_ceil(SLIM_ROWS);

/// `REXL3_INKLING2_LOOP_DRAFT_SLIM`: unset, empty or `1` on, `0` off, anything else refused.
fn slim_from_env() -> Result<bool, DraftError> {
    match std::env::var("REXL3_INKLING2_LOOP_DRAFT_SLIM").as_deref() {
        Err(_) | Ok("") | Ok("1") => Ok(true),
        Ok("0") => Ok(false),
        Ok(other) => refused(format!("REXL3_INKLING2_LOOP_DRAFT_SLIM={other:?}: expected 0 or 1")),
    }
}

/// The proxy of the folded table: `vr` f32 `[16][256]` (the top principal axes of `fold_w`'s rows) and `proxy` bf16 `[VOCAB_COLS][16]`
/// (`proxy[v][j] = fold_w[v] . vr[j]`; zero past the valid vocabulary, which never competes). Host side, a function of `fold_w` alone: the
/// Gram matrix of the valid rows in 16 fixed row chunks (so the bits do not depend on the machine's core count), a cyclic Jacobi
/// eigendecomposition, the eigenvectors of the 16 largest eigenvalues with the sign that makes their largest component positive.
pub fn slim_proxy(fold_w: &[u16]) -> (Vec<f32>, Vec<u16>) {
    const CHUNKS: usize = 16;
    let r = MARKOV_RANK;
    let rows = VOCAB_VALID;
    let f = |x: u16| f32::from_bits((x as u32) << 16);
    let per = rows.div_ceil(CHUNKS);
    let parts: Vec<Vec<f64>> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..CHUNKS)
            .map(|c| {
                sc.spawn(move || {
                    let mut g = vec![0f64; r * r];
                    let mut x = vec![0f64; r];
                    for v in (c * per)..((c + 1) * per).min(rows) {
                        for k in 0..r {
                            x[k] = f(fold_w[v * r + k]) as f64;
                        }
                        for i in 0..r {
                            let xi = x[i];
                            let gi = &mut g[i * r..(i + 1) * r];
                            for j in i..r {
                                gi[j] += xi * x[j];
                            }
                        }
                    }
                    g
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut a = vec![0f64; r * r];
    for p in &parts {
        for i in 0..r {
            for j in i..r {
                a[i * r + j] += p[i * r + j];
            }
        }
    }
    for i in 0..r {
        for j in 0..i {
            a[i * r + j] = a[j * r + i];
        }
    }
    let (vals, vecs) = jacobi_eigen(a, r);
    let mut order: Vec<usize> = (0..r).collect();
    order.sort_by(|&x, &y| vals[y].partial_cmp(&vals[x]).unwrap().then(x.cmp(&y)));
    let mut vr = vec![0f32; SLIM_RANK * r];
    for (j, &c) in order.iter().take(SLIM_RANK).enumerate() {
        let big = (0..r).max_by(|&x, &y| vecs[x * r + c].abs().partial_cmp(&vecs[y * r + c].abs()).unwrap().then(y.cmp(&x))).unwrap();
        let sign = if vecs[big * r + c] < 0.0 { -1.0 } else { 1.0 };
        for k in 0..r {
            vr[j * r + k] = (sign * vecs[k * r + c]) as f32;
        }
    }
    let mut proxy = vec![0u16; VOCAB_COLS * SLIM_RANK];
    std::thread::scope(|sc| {
        for (c, out) in proxy.chunks_mut(per * SLIM_RANK).enumerate() {
            let vr = &vr;
            sc.spawn(move || {
                for (i, o) in out.chunks_mut(SLIM_RANK).enumerate() {
                    let v = c * per + i;
                    if v >= rows {
                        break;
                    }
                    for j in 0..SLIM_RANK {
                        let mut s = 0f32;
                        for k in 0..r {
                            s += f(fold_w[v * r + k]) * vr[j * r + k];
                        }
                        o[j] = crate::num::f32_to_bf16(s);
                    }
                }
            });
        }
    });
    (vr, proxy)
}

/// Cyclic Jacobi eigendecomposition of the symmetric `n x n` matrix `a` (row-major): the eigenvalues and the eigenvectors as columns of a row-major
/// `n x n` matrix.
fn jacobi_eigen(mut a: Vec<f64>, n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut v = vec![0f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    for _ in 0..60 {
        let off: f64 = (0..n).flat_map(|i| (i + 1..n).map(move |j| (i, j))).map(|(i, j)| a[i * n + j] * a[i * n + j]).sum();
        let diag: f64 = (0..n).map(|i| a[i * n + i] * a[i * n + i]).sum();
        if off <= 1e-26 * diag {
            break;
        }
        for p in 0..n - 1 {
            for q in p + 1..n {
                let apq = a[p * n + q];
                if apq == 0.0 {
                    continue;
                }
                let theta = (a[q * n + q] - a[p * n + p]) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let (akp, akq) = (a[k * n + p], a[k * n + q]);
                    a[k * n + p] = c * akp - s * akq;
                    a[k * n + q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let (apk, aqk) = (a[p * n + k], a[q * n + k]);
                    a[p * n + k] = c * apk - s * aqk;
                    a[q * n + k] = s * apk + c * aqk;
                }
                for k in 0..n {
                    let (vkp, vkq) = (v[k * n + p], v[k * n + q]);
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    ((0..n).map(|i| a[i * n + i]).collect(), v)
}

/// DraftSlim's weights: see [`slim_proxy`].
struct SlimProxy {
    /// f32 `[16][256]`
    vr: DevBuf,
    /// bf16 `[VOCAB_COLS][16]`
    proxy: DevBuf,
}

impl SlimProxy {
    /// Builds the proxy of the device's `fold_w` (bf16 `[VOCAB_COLS][256]`). Synchronises `st`.
    fn build(fold_w: &DevBuf, st: &Stream) -> Result<Self, DraftError> {
        st.sync()?;
        let mut fw = vec![0u16; VOCAB_COLS * MARKOV_RANK];
        fold_w.download_range(0, &mut fw)?;
        let (vr, proxy) = slim_proxy(&fw);
        Ok(SlimProxy { vr: DevBuf::from_slice(&vr)?, proxy: DevBuf::from_slice(&proxy)? })
    }
}

struct Scratch {
    max_reqs: usize,
    max_parts: usize,
    /// device bytes allocated, counted at allocation
    bytes: u64,
    h: DevBuf,
    x: DevBuf,
    q: DevBuf,
    k: DevBuf,
    v: DevBuf,
    q_hat: DevBuf,
    kv_blk: DevBuf,
    attn: DevBuf,
    /// bf16 branch output (`o_proj`, `down_proj`) `[rows][2304]`
    br: DevBuf,
    g: DevBuf,
    u: DevBuf,
    act: DevBuf,
    part_ml: DevBuf,
    part_o: DevBuf,
    base: DevBuf,
    logits: DevBuf,
    part: DevBuf,
    vals: DevBuf,
    ids: DevBuf,
    /// `[max_reqs * 7][5120]`, zero outside the columns `[hidden | f_rnn]` hold
    rctx: DevBuf,
    /// `[max_reqs][5120]`, zero outside `[state | markov_w1(prev)]`
    rin: DevBuf,
    ctx_raw: DevBuf,
    y_step: DevBuf,
    state: DevBuf,
    latent: DevBuf,
    drafts: DevBuf,
    picked: DevBuf,
    req_slot: DevBuf,
    req_p: DevBuf,
    ws: DevBuf,
    /// commit: the mixes, layer-major `[3][COMMIT_CHUNK][2304]` (views of one block)
    ctx: Vec<DevBuf>,
    kk: DevBuf,
    vv: DevBuf,
    row_src: DevBuf,
    row_slot: DevBuf,
    row_pos: DevBuf,
    seg_last: DevBuf,
    seg_slot: DevBuf,
    /// DraftSlim's scan scores f32 `[max_reqs][VOCAB_COLS]` and block maxima f32 `[max_reqs][SLIM_BLOCKS]`, and the pick's cross-block key
    /// (u64) and arrival counter (u32) a request, zero between steps
    slim_scores: DevBuf,
    slim_pmax: DevBuf,
    slim_key: DevBuf,
    slim_done: DevBuf,
    /// variant (c)'s scratch (allocated only when the variant is [`MarkovVariant::Unfolded`])
    mc: Option<MarkovC>,
}

impl Scratch {
    fn new(w: &MiniDraftWeights, o: &DrafterOptions, variant: MarkovVariant) -> Result<Self, CudaError> {
        let r = o.max_reqs;
        let rows = r * BLOCK;
        let max_parts = mini_max_parts(o.max_context);
        let total = std::cell::Cell::new(0u64);
        let al = |bytes: usize| {
            total.set(total.get() + bytes as u64);
            DevBuf::alloc(bytes)
        };
        let zeroed = |bytes: usize| {
            total.set(total.get() + bytes as u64);
            DevBuf::zeroed(bytes)
        };
        let ctx_bytes = LAYERS * COMMIT_CHUNK * H * 2;
        let ctx_block = Arc::new(Block::alloc(ctx_bytes)?);
        let ctx = (0..LAYERS).map(|l| DevBuf::view(&ctx_block, l * COMMIT_CHUNK * H * 2, COMMIT_CHUNK * H * 2)).collect();
        let mut s = Scratch {
            max_reqs: r,
            max_parts,
            bytes: 0,
            h: al(rows * H * 2)?,
            x: al(rows * H * 2)?,
            q: al(rows * QKV_Q * 2)?,
            k: al(rows * KV_W * 2)?,
            v: al(rows * KV_W * 2)?,
            q_hat: al(rows * QKV_Q * 2)?,
            kv_blk: al(rows * KV_ROW * 2)?,
            attn: al(rows * QKV_Q * 2)?,
            br: al(rows * H * 2)?,
            g: al(rows * INTER * 2)?,
            u: al(rows * INTER * 2)?,
            act: al(rows * INTER * 2)?,
            part_ml: al(r * max_parts * HEADS * BLOCK * 2 * 4)?,
            part_o: al(r * max_parts * HEADS * BLOCK * HEAD_DIM * 4)?,
            base: al(rows * VOCAB_COLS * 2)?,
            logits: al(r * VOCAB_COLS * 4)?,
            part: al(vocab::split_part_bytes(r, VOCAB_COLS, 1))?,
            vals: al(r * 4)?,
            ids: al(r * 4)?,
            rctx: zeroed(r * DRAFTS * RNN_IN * 2)?,
            rin: zeroed(r * RNN_IN * 2)?,
            ctx_raw: al(r * DRAFTS * RNN_OUT * 4)?,
            y_step: al(r * RNN_OUT * 4)?,
            state: al(r * MARKOV_RANK * 2)?,
            latent: al(r * MARKOV_RANK * 2)?,
            drafts: al(r * BLOCK * 4)?,
            picked: al(r * BLOCK * 4)?,
            req_slot: al(r * 4)?,
            req_p: al(r * 4)?,
            ws: al(w.workspace_bytes(r, variant))?,
            ctx,
            kk: al(COMMIT_CHUNK * KV_W * 2)?,
            vv: al(COMMIT_CHUNK * KV_W * 2)?,
            row_src: al(COMMIT_CHUNK * 4)?,
            row_slot: al(COMMIT_CHUNK * 4)?,
            row_pos: al(COMMIT_CHUNK * 4)?,
            seg_last: al(r * 4)?,
            seg_slot: al(r * 4)?,
            slim_scores: al(r * VOCAB_COLS * 4)?,
            slim_pmax: al(r * SLIM_BLOCKS * 2 * 4)?,
            slim_key: zeroed(r * 8)?,
            slim_done: zeroed(r * 4)?,
            mc: if variant == MarkovVariant::Unfolded { Some(MarkovC::new(r)?) } else { None },
        };
        s.bytes = total.get() + ctx_block.bytes() as u64 + if s.mc.is_some() { markov_c_bytes(r) } else { 0 };
        Ok(s)
    }
}

/// The Mini's drafter: weights, state, scratch.
pub struct MiniDrafter {
    pub w: MiniDraftWeights,
    pub kv: MiniKv,
    opts: DrafterOptions,
    s: Scratch,
    stage: HostStage,
    variant: MarkovVariant,
    /// whether the proposal picks the Markov steps' winners through DraftSlim's proxy (needs the weights' proxy)
    slim: bool,
}

impl MiniDrafter {
    pub fn new(w: MiniDraftWeights, opts: DrafterOptions) -> Result<Self, DraftError> {
        if opts.max_reqs == 0 || opts.max_reqs > opts.slots || opts.max_context == 0 {
            return refused(format!("drafter options {opts:?}"));
        }
        let variant = markov_variant_from_env()?;
        let slim = w.slim.is_some();
        Ok(MiniDrafter {
            kv: MiniKv::new(opts.slots, opts.pages, opts.plane)?,
            s: Scratch::new(&w, &opts, variant)?,
            w,
            opts,
            stage: HostStage::new(),
            variant,
            slim,
        })
    }

    pub fn options(&self) -> DrafterOptions {
        self.opts
    }

    /// Waits for `st` and releases the staged host copies.
    pub fn sync(&mut self, st: &Stream) -> Result<(), CudaError> {
        self.stage.sync(st)
    }

    /// Host buffers the staging holds for copies that may still be queued (none right after [`MiniDrafter::sync`]).
    pub fn staged(&self) -> usize {
        self.stage.queued()
    }

    /// The device buffer a proposal's drafted tokens land in (`[request][8]` i32: the anchor, then the seven drafts): a launch that
    /// consumes drafts on the device (a verify window's token ids) reads them here, in stream order after the proposal.
    pub fn drafts_buf(&self) -> &DevBuf {
        &self.s.drafts
    }

    pub fn reset_slot(&mut self, slot: usize) {
        self.kv.reset_slot(slot);
    }

    /// Device bytes this drafter allocated (state, scratch and workspace, counted at allocation; not the weights): [`planned_bytes_for`]
    /// of its [`MarkovVariant`] ([`planned_bytes`] for the default).
    pub fn bytes(&self) -> u64 {
        self.kv.bytes() + self.s.bytes
    }

    pub fn markov_variant(&self) -> MarkovVariant {
        self.variant
    }

    /// Whether the Markov steps' winners come through DraftSlim's proxy (default: yes unless `REXL3_INKLING2_LOOP_DRAFT_SLIM=0`; the folded variant only).
    pub fn slim(&self) -> bool {
        self.slim && self.variant == MarkovVariant::Folded
    }

    /// Switches DraftSlim (lab and tests): off picks every step's winner over the full folded table. Not while a launch is in flight or
    /// captured. Refused when the weights hold no proxy.
    pub fn set_slim(&mut self, on: bool) -> Result<(), DraftError> {
        if on && self.w.slim.is_none() {
            return refused("DraftSlim needs the proxy table (REXL3_INKLING2_LOOP_DRAFT_SLIM=0 at upload built none)");
        }
        self.slim = on;
        Ok(())
    }

    /// Switches the Markov head variant (lab and tests): allocates variant (c)'s scratch and regrows the EXL3 workspace, or frees them and
    /// restores the folded size. Not while a launch is in flight or captured.
    pub fn set_markov_variant(&mut self, v: MarkovVariant, st: &Stream) -> Result<(), DraftError> {
        if v == self.variant {
            return Ok(());
        }
        st.sync()?;
        let r = self.opts.max_reqs;
        let ws = DevBuf::alloc(self.w.workspace_bytes(r, v))?;
        let mc = if v == MarkovVariant::Unfolded { Some(MarkovC::new(r)?) } else { None };
        let s = &mut self.s;
        s.bytes = s.bytes - s.ws.bytes() as u64 + ws.bytes() as u64;
        s.bytes = if mc.is_some() { s.bytes + markov_c_bytes(r) } else { s.bytes - markov_c_bytes(r) };
        s.ws = ws;
        s.mc = mc;
        self.variant = v;
        Ok(())
    }

    /// Bytes of one slot's snapshot: the two local rings `[RING_ROWS][KV_ROW]` bf16 in ring order, then `f_rnn` `[2304]` bf16.
    pub fn slot_snapshot_bytes() -> usize {
        MiniKv::slot_bytes() as usize
    }

    /// Copies `slot`'s rings and `f_rnn` into `dst` at `dst_off` (stream-ordered on `st`, device to device) and returns its book. The global layer's
    /// plane is not copied: it lives in the target's pages.
    pub fn save_slot(&self, slot: usize, dst: &mut DevBuf, dst_off: usize, st: &Stream) -> Result<SlotBook, DraftError> {
        self.check_snapshot(slot, dst.bytes(), dst_off)?;
        let rb = MiniKv::ring_bytes();
        for (i, ring) in self.kv.rings.iter().enumerate() {
            dst.copy_range_from(dst_off + i * rb, ring, slot * rb, rb, st)?;
        }
        dst.copy_range_from(dst_off + LOCAL.len() * rb, &self.kv.frnn, slot * H * 2, H * 2, st)?;
        Ok(self.kv.book[slot])
    }

    /// The inverse of [`MiniDrafter::save_slot`].
    pub fn load_slot(&mut self, slot: usize, src: &DevBuf, src_off: usize, book: SlotBook, st: &Stream) -> Result<(), DraftError> {
        self.check_snapshot(slot, src.bytes(), src_off)?;
        let rb = MiniKv::ring_bytes();
        for (i, ring) in self.kv.rings.iter_mut().enumerate() {
            ring.copy_range_from(slot * rb, src, src_off + i * rb, rb, st)?;
        }
        self.kv.frnn.copy_range_from(slot * H * 2, src, src_off + LOCAL.len() * rb, H * 2, st)?;
        self.kv.book[slot] = book;
        Ok(())
    }

    fn check_snapshot(&self, slot: usize, buf: usize, off: usize) -> Result<(), DraftError> {
        if slot >= self.kv.slots {
            return refused(format!("snapshot of slot {slot} of {}", self.kv.slots));
        }
        let need = Self::slot_snapshot_bytes();
        if off + need > buf {
            return refused(format!("snapshot of {need} bytes at {off} past a buffer of {buf}"));
        }
        Ok(())
    }

    /// Copies page `src_page` of the global layer's plane to `dst_page` (the engine's copy-on-write of a prefix's partial last page).
    pub fn copy_plane_page(&mut self, src_page: u32, dst_page: u32, st: &Stream) -> Result<(), DraftError> {
        let (s, d) = (src_page as usize, dst_page as usize);
        if s >= self.kv.pages || d >= self.kv.pages {
            return refused(format!("plane page copy {s} -> {d} of {} pages", self.kv.pages));
        }
        if s == d {
            return Ok(());
        }
        let pb = MiniKv::page_bytes(self.kv.fmt) as usize;
        self.kv.plane.copy_within(d * pb, s * pb, pb, st)?;
        Ok(())
    }

    /// Commits rows: for each segment, the context K/V of every draft layer at `pos0 .. pos0 + rows` and the slot's `f_rnn` from its last row. `taps` holds
    /// bf16 rows of [`TAP_ROW`] elements `tap_ld` apart. A segment may start below the slot's committed length (a rewrite), never above it; one segment
    /// a slot a call. Asynchronous on `st`.
    pub fn commit(&mut self, segs: &[CommitSeg], taps: &DevBuf, tap_ld: usize, table: &BlockTable, st: &Stream) -> Result<(), DraftError> {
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
                return refused(format!("commit {g:?}: past the block table ({} slots x {} blocks)", table.slots, table.max_blocks));
            }
            if ((g.tap_row0 + g.rows - 1) * tap_ld + TAP_ROW) * 2 > taps.bytes() {
                return refused(format!("commit {g:?}: taps past the buffer of {} bytes", taps.bytes()));
            }
        }
        if segs.is_empty() {
            return Ok(());
        }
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
                    H as i32,
                    TAPS as i32,
                    MIXES as i32,
                    self.s.ctx[0].ptr(),
                    H as i64,
                    (COMMIT_CHUNK * H) as i64,
                    core::ptr::null(),
                    st.raw(),
                ))?;
            }
            for l in 0..LAYERS {
                let dl = &self.w.layers[l];
                exl3_project(&dl.k_ctx, &self.s.ctx[l], &mut self.s.kk, n, Exl3Out::Bf16, &mut self.s.ws, st)?;
                exl3_project(&dl.v_ctx, &self.s.ctx[l], &mut self.s.vv, n, Exl3Out::Bf16, &mut self.s.ws, st)?;
                let (local, dst, ring_rows) = match LOCAL.iter().position(|&x| x == l) {
                    Some(i) => (1, self.kv.rings[i].ptr(), RING_ROWS as i32),
                    None => (0, self.kv.plane.ptr(), 0),
                };
                unsafe {
                    check(ffi::gb_i2d_ctx_kv(
                        self.s.kk.ptr(),
                        self.s.vv.ptr(),
                        KV_HEADS as i32,
                        n as i32,
                        self.s.row_slot.ptr(),
                        self.s.row_pos.ptr(),
                        dl.k_norm_ctx.ptr(),
                        local,
                        dst,
                        ring_rows,
                        table.buf.ptr(),
                        table.max_blocks as i32,
                        (self.kv.fmt == PlaneFmt::Int8) as i32,
                        st.raw(),
                    ))?;
                }
            }
        }
        // f_rnn of each segment's last row, max_reqs segments a launch
        for part in segs.chunks(self.s.max_reqs) {
            let last: Vec<i32> = part.iter().map(|g| (g.tap_row0 + g.rows - 1) as i32).collect();
            let slot: Vec<i32> = part.iter().map(|g| g.slot as i32).collect();
            self.stage.upload(&mut self.s.seg_last, &last, st)?;
            self.stage.upload(&mut self.s.seg_slot, &slot, st)?;
            unsafe {
                check(ffi::gb_i2d_mix_norm(
                    taps.ptr(),
                    tap_ld as i64,
                    self.s.seg_last.ptr(),
                    part.len() as i32,
                    self.w.alpha.ptr(),
                    self.w.mix_norms.ptr(),
                    LAYERS as i32,
                    1,
                    H as i32,
                    TAPS as i32,
                    MIXES as i32,
                    self.kv.frnn.ptr(),
                    H as i64,
                    0,
                    self.s.seg_slot.ptr(),
                    st.raw(),
                ))?;
            }
        }
        for g in segs {
            self.kv.book[g.slot].committed(g.pos0, g.rows);
        }
        Ok(())
    }

    /// Restores `slot` at a prefix: the context is `start + rows` long, the global layer's pages below `start` are the engine's (restored), and the
    /// segment's taps (positions `start ..`) cover at least the last 1,024 positions (or start at 0).
    pub fn adopt_context(&mut self, seg: CommitSeg, taps: &DevBuf, tap_ld: usize, table: &BlockTable, st: &Stream) -> Result<(), DraftError> {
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
        if b.len.div_ceil(PAGE_TOKENS * 16) > self.opts.max_context.div_ceil(PAGE_TOKENS * 16).max(1) {
            return Some(format!("context {} past the drafter's {}", b.len, self.opts.max_context));
        }
        None
    }

    /// Checks `reqs` and stages what the proposal's launches read: each request's slot and block start, and the block's token column (the anchor,
    /// and `forced`'s tokens when given). Returns the number of requests. Asynchronous on `st`.
    pub fn stage_proposal(
        &mut self,
        reqs: &[ProposeReq],
        forced: Option<&[[u32; DRAFTS]]>,
        t: &MiniTargetTables<'_>,
        st: &Stream,
    ) -> Result<usize, DraftError> {
        let b = reqs.len();
        if b == 0 || b > self.s.max_reqs {
            return refused(format!("{b} proposals, the drafter takes 1 to {}", self.s.max_reqs));
        }
        if forced.is_some_and(|f| f.len() != b) {
            return refused("forced tokens for a different number of proposals");
        }
        if (t.unembed.k, t.unembed.n) != (H, VOCAB_COLS) || t.embed.bytes() < EMBED_ROWS * H * 2 || t.embed_norm.bytes() < H * 2 {
            return refused("target tables smaller than the embedding / not the EXL3 unembed the weights were folded with");
        }
        for (i, r) in reqs.iter().enumerate() {
            if let Some(why) = self.refuse(r.slot) {
                return refused(format!("slot {}: {why}", r.slot));
            }
            if reqs[..i].iter().any(|o| o.slot == r.slot) {
                return refused(format!("slot {} proposed twice in one call", r.slot));
            }
            if r.anchor as usize >= EMBED_ROWS {
                return refused(format!("anchor {} past the vocabulary", r.anchor));
            }
        }
        let slot: Vec<i32> = reqs.iter().map(|r| r.slot as i32).collect();
        let pos: Vec<i32> = reqs.iter().map(|r| self.kv.book[r.slot].len as i32).collect();
        let mut drafts = vec![0i32; b * BLOCK];
        for (i, r) in reqs.iter().enumerate() {
            drafts[i * BLOCK] = r.anchor as i32;
            if let Some(f) = forced {
                for (j, &tok) in f[i].iter().enumerate() {
                    drafts[i * BLOCK + 1 + j] = tok as i32;
                }
            }
        }
        let s = &mut self.s;
        self.stage.upload(&mut s.req_slot, &slot, st)?;
        self.stage.upload(&mut s.req_p, &pos, st)?;
        self.stage.upload(&mut s.drafts, &drafts, st)?;
        Ok(b)
    }

    /// The launches of a proposal for the `b` staged requests ([`MiniDrafter::stage_proposal`]), and nothing else: no upload, no host
    /// synchronisation, no allocation, so a CUDA graph can capture them and replay them against a re-staged proposal of the same `b` and
    /// `forced` (the page table's pages and the slots' positions are read at replay). Asynchronous on `st`.
    pub fn enqueue_proposal(
        &mut self,
        b: usize,
        t: &MiniTargetTables<'_>,
        table: &BlockTable,
        forced: bool,
        st: &Stream,
    ) -> Result<(), DraftError> {
        if b == 0 || b > self.s.max_reqs {
            return Err(DraftError::Refused(format!("a proposal of {b} requests on a drafter built for 1 to {}", self.s.max_reqs)));
        }
        self.enqueue(b, &[], t, table, forced, None, st)
    }

    /// The drafted tokens of the `b` staged requests once their launches have run. Synchronises `st`.
    pub fn finish_proposal(&mut self, b: usize, forced: bool, st: &Stream) -> Result<Vec<[u32; DRAFTS]>, DraftError> {
        self.stage.sync(st)?;
        let s = &self.s;
        let mut out = vec![0i32; b * BLOCK];
        let src = if forced { &s.picked } else { &s.drafts };
        src.download_range(0, &mut out)?;
        Ok(out
            .chunks_exact(BLOCK)
            .map(|r| {
                let mut a = [0u32; DRAFTS];
                for (j, x) in a.iter_mut().enumerate() {
                    *x = r[1 + j] as u32;
                }
                a
            })
            .collect())
    }

    /// The last proposal's block rows `hd` (bf16 `[8][2304]`), and the Markov state and latent after its last step (bf16 `[256]` each) of
    /// request `req` (tests: what a graph replay must reproduce). Synchronises `st`.
    pub fn last_block(&self, req: usize, st: &Stream) -> Result<(Vec<u16>, Vec<u16>, Vec<u16>), DraftError> {
        st.sync()?;
        let s = &self.s;
        let mut hd = vec![0u16; BLOCK * H];
        s.x.download_range(req * BLOCK * H * 2, &mut hd)?;
        let (mut state, mut latent) = (vec![0u16; MARKOV_RANK], vec![0u16; MARKOV_RANK]);
        s.state.download_range(req * MARKOV_RANK * 2, &mut state)?;
        s.latent.download_range(req * MARKOV_RANK * 2, &mut latent)?;
        Ok((hd, state, latent))
    }

    /// Seven greedy drafts a request (block at the slot's committed length `p`, anchor at `p`). Synchronises `st`.
    pub fn propose(
        &mut self,
        reqs: &[ProposeReq],
        t: &MiniTargetTables<'_>,
        table: &BlockTable,
        opts: &ProposeOpts<'_>,
        st: &Stream,
    ) -> Result<ProposeOut, DraftError> {
        if reqs.is_empty() {
            return Ok(ProposeOut::default());
        }
        let b = self.stage_proposal(reqs, opts.force, t, st)?;
        let forced = opts.force.is_some();
        let mut trace = opts.trace.then(|| vec![Trace::default(); b]);
        let slots: Vec<usize> = reqs.iter().map(|r| r.slot).collect();
        self.enqueue(b, &slots, t, table, forced, trace.as_mut(), st)?;
        let tokens = self.finish_proposal(b, forced, st)?;
        Ok(ProposeOut { tokens, trace })
    }

    fn enqueue(
        &mut self,
        b: usize,
        slots: &[usize],
        t: &MiniTargetTables<'_>,
        table: &BlockTable,
        forced: bool,
        mut trace: Option<&mut Vec<Trace>>,
        st: &Stream,
    ) -> Result<(), DraftError> {
        let rows = b * BLOCK;
        let s = &mut self.s;
        if s.mc.is_some() && s.ws.bytes() < exl3_workspace_bytes(t.unembed, b) {
            return refused(format!("the EXL3 workspace of {} bytes does not fit the unembed at {b} rows", s.ws.bytes()));
        }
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
                H as i32,
                s.h.ptr(),
                s.x.ptr(),
                st.raw(),
            ))?;
        }
        let add_norm = |h: &DevBuf, br: &DevBuf, nw: &DevBuf, x: &DevBuf| -> Result<(), DraftError> {
            unsafe { check(ffi::gb_i2d_add_norm(h.ptr(), br.ptr(), nw.ptr(), x.ptr(), rows as i32, H as i32, 1, st.raw()))? };
            Ok(())
        };
        for l in 0..LAYERS {
            let dl = &w.layers[l];
            if l > 0 {
                add_norm(&s.h, &s.br, &dl.input_norm, &s.x)?;
            }
            exl3_project(&dl.q, &s.x, &mut s.q, rows, Exl3Out::Bf16, &mut s.ws, st)?;
            exl3_project(&dl.k, &s.x, &mut s.k, rows, Exl3Out::Bf16, &mut s.ws, st)?;
            exl3_project(&dl.v, &s.x, &mut s.v, rows, Exl3Out::Bf16, &mut s.ws, st)?;
            unsafe {
                check(ffi::gb_i2d_block_prep(
                    s.q.ptr(),
                    QKV_Q as i32,
                    s.k.ptr(),
                    KV_W as i32,
                    s.v.ptr(),
                    KV_W as i32,
                    HEADS as i32,
                    KV_HEADS as i32,
                    GQA as i32,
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
                    (kv.fmt == PlaneFmt::Int8) as i32,
                    table.buf.ptr(),
                    table.max_blocks as i32,
                    ring.is_some() as i32,
                    KV_HEADS as i32,
                    GQA as i32,
                    s.max_parts as i32,
                    s.part_ml.ptr(),
                    s.part_o.ptr(),
                    s.attn.ptr(),
                    st.raw(),
                ))?;
            }
            exl3_project(&dl.o, &s.attn, &mut s.br, rows, Exl3Out::Bf16, &mut s.ws, st)?;
            add_norm(&s.h, &s.br, &dl.post_norm, &s.x)?;
            exl3_project(&dl.gate, &s.x, &mut s.g, rows, Exl3Out::Bf16, &mut s.ws, st)?;
            exl3_project(&dl.up, &s.x, &mut s.u, rows, Exl3Out::Bf16, &mut s.ws, st)?;
            unsafe {
                check(ffi::gb_i2d_silu_mul(
                    s.g.ptr(),
                    INTER as i32,
                    s.u.ptr(),
                    INTER as i32,
                    rows as i32,
                    INTER as i32,
                    s.act.ptr(),
                    st.raw(),
                ))?;
            }
            exl3_project(&dl.down, &s.act, &mut s.br, rows, Exl3Out::Bf16, &mut s.ws, st)?;
        }
        // hd = the final norm of the block's rows (in x)
        add_norm(&s.h, &s.br, &w.norm, &s.x)?;
        // base logits bf16 `[rows][201088]`, the context half of rnn_proj over [hd | f_rnn] of rows 1..7
        exl3_project(t.unembed, &s.x, &mut s.base, rows, Exl3Out::Bf16, &mut s.ws, st)?;
        unsafe {
            check(ffi::gb_i2d_markov_concat(
                s.x.ptr(),
                kv.frnn.ptr(),
                s.req_slot.ptr(),
                b as i32,
                H as i32,
                s.rctx.ptr(),
                RNN_IN as i32,
                RNN_HI as i32,
                st.raw(),
            ))?;
        }
        exl3_project(&w.rnn, &s.rctx, &mut s.ctx_raw, b * DRAFTS, Exl3Out::F32, &mut s.ws, st)?;
        s.state.memset_range_async(0, b * MARKOV_RANK * 2, 0, st)?;
        if let Some(v) = trace.as_deref_mut() {
            st.sync()?;
            for (i, tr) in v.iter_mut().enumerate() {
                tr.hd = vec![0u16; BLOCK * H];
                s.x.download_range(i * BLOCK * H * 2, &mut tr.hd)?;
                tr.frnn = vec![0u16; H];
                kv.frnn.download_range(slots[i] * H * 2, &mut tr.frnn)?;
            }
        }
        let slim = if self.slim && s.mc.is_none() { w.slim.as_ref() } else { None };
        for step in 1..BLOCK {
            unsafe {
                check(ffi::gb_i2d_markov_in(
                    step as i32,
                    s.drafts.ptr(),
                    b as i32,
                    s.state.ptr(),
                    w.markov_w1.ptr(),
                    s.rin.ptr(),
                    RNN_IN as i32,
                    st.raw(),
                ))?;
            }
            exl3_project(&w.rnn, &s.rin, &mut s.y_step, b, Exl3Out::F32, &mut s.ws, st)?;
            unsafe {
                check(ffi::gb_i2d_markov_gate(
                    step as i32,
                    b as i32,
                    s.state.ptr(),
                    s.y_step.ptr(),
                    s.ctx_raw.ptr(),
                    w.rnn_bias.ptr(),
                    s.latent.ptr(),
                    st.raw(),
                ))?;
                if let Some(sl) = slim {
                    let dst = if forced { &s.picked } else { &s.drafts };
                    check(ffi::gb_i2d_markov_slim(
                        step as i32,
                        s.latent.ptr(),
                        b as i32,
                        sl.vr.ptr(),
                        sl.proxy.ptr(),
                        w.fold_b.ptr(),
                        w.fold_w.ptr(),
                        s.base.ptr(),
                        VOCAB_COLS as i64,
                        VOCAB_COLS as i32,
                        VOCAB_VALID as i32,
                        s.slim_scores.ptr(),
                        s.slim_pmax.ptr(),
                        s.slim_key.ptr(),
                        s.slim_done.ptr(),
                        dst.ptr(),
                        BLOCK as i32,
                        st.raw(),
                    ))?;
                }
                // the full logits: the winner's source without DraftSlim, the trace's record with it
                if s.mc.is_none() && (slim.is_none() || trace.is_some()) {
                    check(ffi::gb_i2d_markov_logits_ld(
                        step as i32,
                        s.latent.ptr(),
                        b as i32,
                        w.fold_w.ptr(),
                        w.fold_b.ptr(),
                        s.base.ptr(),
                        VOCAB_COLS as i64,
                        VOCAB_COLS as i32,
                        0,
                        VOCAB_VALID as i32,
                        s.logits.ptr(),
                        st.raw(),
                    ))?;
                }
            }
            if let Some(mc) = s.mc.as_mut() {
                // variant (c): hid = bf16(hidden_out(latent) + bias), delta = bf16(unembed(hid)), then the epilogue of the folded kernel
                exl3_project(&w.hidden_out, &s.latent, &mut mc.y, b, Exl3Out::F32, &mut s.ws, st)?;
                unsafe {
                    check(ffi::gb_i2d_bias_bf16(mc.y.ptr(), w.hidden_out_bias.ptr(), b as i32, H as i32, mc.hid.ptr(), st.raw()))?;
                }
                exl3_project(t.unembed, &mc.hid, &mut mc.delta, b, Exl3Out::Bf16, &mut s.ws, st)?;
                unsafe {
                    check(ffi::gb_i2d_markov_logits_delta(
                        step as i32,
                        mc.delta.ptr(),
                        b as i32,
                        s.base.ptr(),
                        VOCAB_COLS as i64,
                        VOCAB_COLS as i32,
                        0,
                        VOCAB_VALID as i32,
                        s.logits.ptr(),
                        st.raw(),
                    ))?;
                }
            }
            if slim.is_none() {
                vocab::topk_split(&s.logits, VOCAB_COLS, VOCAB_COLS, 1, b, &mut s.part, &mut s.vals, &mut s.ids, st)?;
                let dst = if forced { &mut s.picked } else { &mut s.drafts };
                dst.copy_2d_from(step * 4, BLOCK * 4, &s.ids, 0, 4, 4, b, st)?;
            }
            if let Some(v) = trace.as_deref_mut() {
                st.sync()?;
                for (i, tr) in v.iter_mut().enumerate() {
                    let mut st16 = vec![0u16; MARKOV_RANK];
                    s.state.download_range(i * MARKOV_RANK * 2, &mut st16)?;
                    tr.state.extend_from_slice(&st16);
                    s.latent.download_range(i * MARKOV_RANK * 2, &mut st16)?;
                    tr.latent.extend_from_slice(&st16);
                    let mut lg = vec![0f32; VOCAB_COLS];
                    s.logits.download_range(i * VOCAB_COLS * 4, &mut lg)?;
                    tr.logits.extend_from_slice(&lg);
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_geometry_is_the_minis() {
        assert_eq!((H, LAYERS, GLOBAL_LAYER, TAPS, MIXES, HEADS, KV_HEADS, GQA, INTER), (2304, 3, 1, 4, 4, 24, 8, 3, 9216));
        assert_eq!((KV_ROW, QKV_Q, KV_W, RNN_IN, RNN_OUT, VOCAB_COLS), (2048, 3072, 1024, 5120, 768, 201_088));
        // a norm row is 9 columns a thread: 256 threads at 2,304 (512 at the Small's 4,608)
        assert_eq!(H / 9, 256);
        assert_eq!(super::super::H / 9, 512);
        assert_eq!(LOCAL, [0, 2]);
        assert!(!LOCAL.contains(&GLOBAL_LAYER));
    }

    #[test]
    fn the_state_is_two_rings_and_the_target_page_format() {
        // 2 rings of 1,032 positions x 4 KiB, and f_rnn
        assert_eq!(MiniKv::slot_bytes(), 2 * 1032 * 4096 + 2304 * 2);
        // the global layer's plane: 4 KiB a token in bf16; the target's int8 page (a position's 2,048 values and 16 exponent bytes) at 8 KV heads
        assert_eq!(MiniKv::page_bytes(PlaneFmt::Bf16), 256 * 4096);
        assert_eq!(MiniKv::page_bytes(PlaneFmt::Int8), 256 * (2048 + 16));
    }

    #[test]
    fn alpha_is_the_row_softmax_over_four_taps() {
        let mut fw = vec![0u16; MIXES * TAPS];
        fw[TAPS] = 0x3f80; // 1.0 in row 1
        let a = fuse_alpha(&fw);
        assert_eq!(a.len(), MIXES * TAPS);
        assert_eq!(a[0], 0.25);
        let e = std::f64::consts::E;
        assert_eq!(a[TAPS], (e / (e + 3.0)) as f32);
        assert!((a[TAPS..2 * TAPS].iter().sum::<f32>() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn a_bias_is_its_bf16_bits() {
        let mut g = gb_exl3::checkpoint::LoadedGroup {
            group: gb_exl3::checkpoint::Group {
                prefix: "x".into(),
                bits: gb_exl3::Bits::from_twice(8).unwrap(),
                codebook: Codebook::Mul1,
                k: 128,
                n: 128,
                in_scales: "suh",
                out_scales: "svh",
                bias: true,
                files: vec![],
                bytes: 0,
            },
            trellis: vec![],
            kt: 0,
            nt: 0,
            suh: vec![],
            svh: vec![],
            bias: Some(vec![1.0, -2.5, 0.0]),
        };
        assert_eq!(bias_bits(&g), vec![0x3f80, 0xc020, 0]);
        g.bias = None;
        assert!(bias_bits(&g).is_empty());
    }
}
