//! Inkling 2's DSpark drafter (`gb_cuda::inkling2::dspark`) on the real drafter weights (`mtp.safetensors` of `REXL3_INKLING2_DIR`,
//! the pack or a rank's share; the target's embed / unembed from the same folder), TP4 emulated on one GPU: four rank threads, each
//! with its cut of the weights and its vocabulary shard, summing their partials through an in-process rank-order fp32 all-reduce.
//!
//! - against the recipe's float64 reference (`oracle/dspark_ref.py`, fixtures of `oracle/gen_dspark_fixtures.py` in
//!   `REXL3_INKLING2_DSPARK_ORACLE`): context K/V, f_rnn, the block's final hidden rows, teacher-forced step logits (tolerance) and the
//!   greedy drafts (agreement; a teacher-forced pick may differ only where the reference's own logits are within the tolerance), at
//!   TP4 (emulated) and on one rank;
//! - every rank computes the same bits (drafts, hidden rows, Markov state) and the same drafts;
//! - row invariance: a request's drafts and logits do not depend on the other requests of the call or their order;
//! - commit / rollback == replay, and a restored context (`adopt_context`) == the original;
//! - golden hashes (`testdata/gpu/golden_inkling2_dspark.txt`; `REXL3_GOLDEN_OUT=FILE` writes them instead).
//!
//! No CUDA graph is used by the drafter. Run one test at a time (each emulates four ranks):
//!
//! ```text
//! REXL3_INKLING2_DIR=... REXL3_INKLING2_DSPARK_ORACLE=... cargo test --release -p gb-cuda --test inkling2_dspark -- --test-threads=1 --nocapture
//! ```
#![cfg(not(gb_no_cuda))]
#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]
mod common;
mod inkling2_support;

use common::{read_npy, Rng};
use gb_cuda::attention::BlockTable;
use gb_cuda::inkling2::dspark::*;
use gb_cuda::inkling2::linear::Weight;
use gb_cuda::inkling2::mxint8;
use gb_cuda::inkling2::{HIDDEN as H, VOCAB_PADDED, VOCAB_VALID};
use gb_cuda::nccl::{sum_slots_f32, SumOperand};
use gb_cuda::{device_available, CudaError, DevBuf, Stream};
use std::cell::UnsafeCell;
use std::collections::HashMap;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Barrier, LazyLock, Mutex};

static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

fn to_bf(x: f32) -> u16 {
    gb_cuda::num::f32_to_bf16(x)
}

fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x100000001b3))
}

fn bytes<T: Copy>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

// ---------------------------------------------------------------------------------------------------- the pack

struct Pack {
    mtp: HashMap<String, Vec<u16>>,
    embed: Vec<u16>,
    embed_norm: Vec<u16>,
    unembed: Vec<u16>,
}

fn read_bf16(path: &Path, start: u64, elems: usize) -> Vec<u16> {
    let mut b = vec![0u8; elems * 2];
    std::fs::File::open(path).unwrap().read_exact_at(&mut b, start).unwrap();
    b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
}

static PACK: LazyLock<Option<Pack>> = LazyLock::new(|| {
    let ck = inkling2_support::pack()?;
    let dir = PathBuf::from(std::env::var_os("REXL3_INKLING2_DIR")?);
    let path = dir.join("mtp.safetensors");
    let (hs, hdr) = gb_exl3::checkpoint::read_header(&path).expect("mtp.safetensors header");
    let mut mtp = HashMap::new();
    for (name, v) in &hdr {
        assert_eq!(v["dtype"].as_str(), Some("BF16"), "{name}");
        let a = v["data_offsets"][0].as_u64().unwrap();
        let e = v["data_offsets"][1].as_u64().unwrap();
        mtp.insert(name.clone(), read_bf16(&path, 8 + hs + a, ((e - a) / 2) as usize));
    }
    let whole = |name: &str| {
        let e = ck.plain.get(name).unwrap_or_else(|| panic!("{name}"));
        let (p, start) = ck.tensor_location(e).unwrap();
        read_bf16(&p, start, e.shape.iter().product())
    };
    Some(Pack {
        mtp,
        embed: whole("model.llm.embed.weight"),
        embed_norm: whole("model.llm.embed_norm.weight"),
        unembed: whole("model.llm.unembed.weight"),
    })
});

fn pack() -> Option<&'static Pack> {
    if !device_available() {
        eprintln!("no CUDA device: not run");
        return None;
    }
    let p = PACK.as_ref();
    if p.is_none() {
        eprintln!("REXL3_INKLING2_DIR unset: not run");
    }
    p
}

/// A device buffer several rank threads read.
struct Shared(DevBuf);
unsafe impl Sync for Shared {}

static EMBED: LazyLock<Option<(Shared, Shared)>> = LazyLock::new(|| {
    let p = PACK.as_ref()?;
    Some((Shared(DevBuf::from_slice(&p.embed).unwrap()), Shared(DevBuf::from_slice(&p.embed_norm).unwrap())))
});

// ---------------------------------------------------------------------------------------------------- emulated TP

struct EmuShared {
    ranks: usize,
    stage: Vec<UnsafeCell<DevBuf>>,
    barrier: Barrier,
}
unsafe impl Sync for EmuShared {}
unsafe impl Send for EmuShared {}

/// The rank-order fp32 all-reduce of `ranks` threads on one device: each rank copies its partial into its own staging buffer, then
/// every rank sums the staging buffers in rank order (`sum_slots_f32`, the one-shot collective's local half).
struct EmuComm {
    rank: usize,
    sh: Arc<EmuShared>,
}

impl DraftComm for EmuComm {
    fn allreduce_sum_f32(&mut self, buf: &mut DevBuf, n: usize, st: &Stream) -> Result<(), CudaError> {
        // SAFETY: rank r writes only stage[r], and only between the barriers that order it against the other ranks' reads
        let mine = unsafe { &mut *self.sh.stage[self.rank].get() };
        mine.copy_range_from(0, buf, 0, n * 4, st)?;
        st.sync()?;
        self.sh.barrier.wait();
        let ops: Vec<SumOperand<'_>> = self.sh.stage.iter().map(|s| SumOperand::Buf(unsafe { &*s.get() }, 0)).collect();
        sum_slots_f32(buf, 0, &ops, n, st)?;
        st.sync()?;
        self.sh.barrier.wait();
        Ok(())
    }
}

/// One rank of a run.
struct Rank {
    d: Drafter,
    comm: Box<dyn DraftComm>,
    st: Stream,
    table: BlockTable,
    tables: Vec<Vec<u32>>,
    unembed: Weight,
    taps: DevBuf,
}

impl Rank {
    fn propose(&mut self, reqs: &[ProposeReq], opts: &ProposeOpts<'_>) -> Result<ProposeOut, DraftError> {
        let (e, n) = EMBED.as_ref().map(|(e, n)| (&e.0, &n.0)).unwrap();
        let t = TargetTables { embed: e, embed_norm: n, unembed: &self.unembed };
        self.d.propose(reqs, &t, &self.table, self.comm.as_mut(), opts, &self.st)
    }

    fn commit(&mut self, segs: &[CommitSeg]) -> Result<(), DraftError> {
        self.d.commit(segs, &self.taps, TAP_ROW, &self.table, &self.st)?;
        Ok(self.st.sync()?)
    }

    fn adopt(&mut self, seg: CommitSeg) -> Result<(), DraftError> {
        self.d.adopt_context(seg, &self.taps, TAP_ROW, &self.table, &self.st)?;
        Ok(self.st.sync()?)
    }
}

/// Runs `body` on `ranks` rank threads (TP emulation; one rank: `Solo`). `tables[s]` = slot s's pages; `taps` = the host feature
/// rows every rank uploads.
fn tp<R: Send>(
    ranks: usize,
    tables: &[Vec<u32>],
    max_reqs: usize,
    max_context: usize,
    taps: &[u16],
    body: impl Fn(&mut Rank) -> R + Sync,
) -> Vec<R> {
    tp_with(PlaneFmt::Bf16, ranks, tables, max_reqs, max_context, taps, body)
}

/// [`tp`] with layer 2's plane in `plane`.
fn tp_with<R: Send>(
    plane: PlaneFmt,
    ranks: usize,
    tables: &[Vec<u32>],
    max_reqs: usize,
    max_context: usize,
    taps: &[u16],
    body: impl Fn(&mut Rank) -> R + Sync,
) -> Vec<R> {
    let p = pack().unwrap();
    let _ = EMBED.as_ref().unwrap();
    let pages = tables.iter().flatten().max().map_or(1, |&m| m as usize + 1);
    let max_blocks = tables.iter().map(|t| t.len()).max().unwrap_or(1);
    let sh = Arc::new(EmuShared {
        ranks,
        stage: (0..ranks).map(|_| UnsafeCell::new(DevBuf::alloc(max_reqs * BLOCK * H * 4).unwrap())).collect(),
        barrier: Barrier::new(ranks),
    });
    assert_eq!(sh.ranks, ranks);
    std::thread::scope(|sc| {
        let hs: Vec<_> = (0..ranks)
            .map(|rank| {
                let sh = sh.clone();
                let body = &body;
                sc.spawn(move || {
                    let geo = Geometry::new(rank, ranks).unwrap();
                    let st = Stream::new_nonblocking().unwrap();
                    let host = HostDrafter::from_whole(geo, &mut |n| p.mtp.get(n).unwrap_or_else(|| panic!("{n}")).clone());
                    let shard = geo.shard();
                    let unembed = DevBuf::from_slice(&p.unembed[shard.base * H..(shard.base + shard.n) * H]).unwrap();
                    let mode = *WMODE.lock().unwrap();
                    let host = match mode {
                        Wmode::Rounded => {
                            let mut h = host;
                            for l in &mut h.layers {
                                let o_k = l.o_proj.len() / H;
                                let d_k = l.down_proj.len() / H;
                                for (v, k) in [
                                    (&mut l.q_proj, H),
                                    (&mut l.k_proj, H),
                                    (&mut l.v_proj, H),
                                    (&mut l.o_proj, o_k),
                                    (&mut l.gate_proj, H),
                                    (&mut l.up_proj, H),
                                    (&mut l.down_proj, d_k),
                                ] {
                                    *v = rounded(v, k);
                                }
                            }
                            h
                        }
                        _ => host,
                    };
                    let int8 = DraftInt8 { attn: mode == Wmode::Int8, mlp: mode == Wmode::Int8 };
                    let w = DraftWeights::upload(&host, &unembed, int8, &st).unwrap();
                    if mode != Wmode::Int8 {
                        assert_eq!(w.bytes(), weight_bytes(&host), "rank {rank}: the weights' device bytes");
                    }
                    drop(host);
                    let opts = DrafterOptions { slots: tables.len(), pages, max_reqs, max_context, plane };
                    let d = Drafter::new(w, opts).unwrap();
                    assert_eq!(d.bytes(), planned_bytes(geo, &opts), "rank {rank}: allocated != planned for {opts:?}");
                    let table = BlockTable::from_host(tables, max_blocks).unwrap();
                    let taps = DevBuf::from_slice(taps).unwrap();
                    gb_cuda::rt::device_sync().unwrap();
                    let comm: Box<dyn DraftComm> = if ranks == 1 { Box::new(Solo) } else { Box::new(EmuComm { rank, sh }) };
                    let mut r = Rank { d, comm, st, table, tables: tables.to_vec(), unembed: Weight::Bf16(unembed), taps };
                    body(&mut r)
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    })
}

/// The device bytes `DraftWeights::upload` keeps of `host`: every tensor but `fuse_weight` (folded into alpha, f32 `[6][8]`) and the
/// Markov head's `hidden_out` / bias (folded into the shard: `fold_w` `[n][256]`, `fold_b` `[n]`).
fn weight_bytes(host: &HostDrafter) -> u64 {
    let l: usize = host
        .layers
        .iter()
        .map(|l| {
            [
                &l.dflare_norm,
                &l.input_norm,
                &l.post_attention_norm,
                &l.q_proj,
                &l.k_proj,
                &l.v_proj,
                &l.o_proj,
                &l.q_norm,
                &l.k_norm,
                &l.k_proj_ctx,
                &l.v_proj_ctx,
                &l.k_norm_ctx,
                &l.gate_proj,
                &l.up_proj,
                &l.down_proj,
            ]
            .iter()
            .map(|v| v.len())
            .sum::<usize>()
        })
        .sum();
    let m = &host.markov;
    let rest =
        host.mask_embed.len() + host.norm.len() + m.dflare_norm.len() + m.rnn_proj.len() + m.rnn_bias.len() + m.markov_w1.len();
    let n = host.geo.shard().n;
    ((l + rest) * 2 + MIXES * TAPS * 4 + n * MARKOV_RANK * 2 + n * 2) as u64
}

/// `slots` slots of `pages` pages each, page ids interleaved across the slots (the indirection is exercised).
fn interleaved(slots: usize, pages: usize) -> Vec<Vec<u32>> {
    (0..slots).map(|s| (0..pages).map(|i| ((pages - 1 - i) * slots + s) as u32).collect()).collect()
}

/// Seeded synthetic features `[n][8][4608]` (bf16 bits), tap t of scale 0.5 .. 6.
fn synth_taps(n: usize, seed: u64) -> Vec<u16> {
    let scale = [0.5f32, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 1.0];
    let mut g = Rng(seed);
    let mut v = Vec::with_capacity(n * TAP_ROW);
    for _ in 0..n {
        for s in scale {
            for _ in 0..H {
                v.push(to_bf(g.uniform(-1.7, 1.7) * s));
            }
        }
    }
    v
}

fn synth_tokens(n: usize, seed: u64) -> Vec<u32> {
    let mut g = Rng(seed);
    (0..n).map(|_| (g.next_u64() % VOCAB_VALID as u64) as u32).collect()
}

// ---------------------------------------------------------------------------------------------------- the oracle

fn oracle_dir() -> Option<PathBuf> {
    let d = PathBuf::from(std::env::var_os("REXL3_INKLING2_DSPARK_ORACLE")?);
    d.exists().then_some(d)
}

struct Case {
    feats: Vec<u16>,
    tokens: Vec<i64>,
    anchors: Vec<usize>,
    drafts: Vec<[u32; DRAFTS]>,
    hd: Vec<u16>,
    frnn: Vec<u16>,
    state: Vec<u16>,
    latent: Vec<u16>,
    logits: Vec<f32>,
    ctxkv: Vec<u16>,
    n: usize,
}

fn u16s(d: &Path, name: &str) -> Vec<u16> {
    let a = read_npy(&d.join(name));
    assert_eq!(a.dtype, "<u2", "{name}");
    a.data.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
}

fn load_case(d: &Path, c: &str) -> Case {
    let anchors: Vec<usize> = read_npy(&d.join(format!("{c}_anchors.npy"))).to_i64().iter().map(|&x| x as usize).collect();
    let drafts = read_npy(&d.join(format!("{c}_drafts.npy")))
        .to_i64()
        .chunks_exact(DRAFTS)
        .map(|r| {
            let mut a = [0u32; DRAFTS];
            for (x, &y) in a.iter_mut().zip(r) {
                *x = y as u32;
            }
            a
        })
        .collect();
    let feats = u16s(d, &format!("{c}_feats.npy"));
    let n = feats.len() / TAP_ROW;
    Case {
        tokens: read_npy(&d.join(format!("{c}_tokens.npy"))).to_i64(),
        anchors,
        drafts,
        hd: u16s(d, &format!("{c}_hd.npy")),
        frnn: u16s(d, &format!("{c}_frnn.npy")),
        state: u16s(d, &format!("{c}_state.npy")),
        latent: u16s(d, &format!("{c}_latent.npy")),
        logits: read_npy(&d.join(format!("{c}_logits.npy"))).to_f32(),
        ctxkv: u16s(d, &format!("{c}_ctxkv.npy")),
        feats,
        n,
    }
}

/// What a rank brings back from an oracle run.
struct RankRun {
    tokens: Vec<[u32; DRAFTS]>,
    free: Vec<Trace>,
    forced_tokens: Vec<[u32; DRAFTS]>,
    forced: Vec<Trace>,
    /// `[layer][position][kv_row]`
    kv: Vec<Vec<Vec<u16>>>,
}

fn run_case(c: &Case, ranks: usize) -> Vec<RankRun> {
    let max_ctx = c.n + BLOCK;
    let pages = max_ctx.div_ceil(PAGE_TOKENS);
    let tables = interleaved(1, pages);
    tp(ranks, &tables, 1, max_ctx, &c.feats, |r| {
        let mut done = 0;
        let mut out = RankRun { tokens: vec![], free: vec![], forced_tokens: vec![], forced: vec![], kv: vec![] };
        for (i, &p) in c.anchors.iter().enumerate() {
            if p > done {
                r.commit(&[CommitSeg { slot: 0, pos0: done, rows: p - done, tap_row0: done }]).unwrap();
                done = p;
            }
            let req = [ProposeReq { slot: 0, anchor: c.tokens[p] as u32 }];
            let free = r.propose(&req, &ProposeOpts { force: None, trace: true }).unwrap();
            out.tokens.push(free.tokens[0]);
            out.free.push(free.trace.unwrap().remove(0));
            let force = [c.drafts[i]];
            let forced = r.propose(&req, &ProposeOpts { force: Some(&force), trace: true }).unwrap();
            out.forced_tokens.push(forced.tokens[0]);
            out.forced.push(forced.trace.unwrap().remove(0));
        }
        // the context K/V of every position the last anchor's window can read
        let last = *c.anchors.last().unwrap();
        out.kv = (0..LAYERS)
            .map(|l| {
                let lo = if l == GLOBAL_LAYER { 0 } else { last.saturating_sub(WINDOW) };
                (0..last)
                    .map(|q| if q < lo { vec![] } else { r.d.kv.read_position(l, 0, q, &r.tables[0], &r.st).unwrap() })
                    .collect()
            })
            .collect();
        out
    })
}

/// The error of bf16 values against the reference: the largest element error in bf16 steps of `max(|want|, group RMS)` (a 1-step
/// rounding flip counts at most 2; the group is what is passed to `add`, a head or a hidden row), how many elements differ at all, and
/// the relative L2 error `|got - want| / |want|` over everything added.
#[derive(Default, Debug, Clone, Copy)]
struct Err {
    max: f64,
    diff: usize,
    n: usize,
    d2: f64,
    w2: f64,
}

impl Err {
    fn add(&mut self, got: &[u16], want: &[u16]) {
        assert_eq!(got.len(), want.len());
        let rms = (want.iter().map(|&w| (bf16(w) as f64).powi(2)).sum::<f64>() / want.len() as f64).sqrt().max(1e-30);
        for (&g, &w) in got.iter().zip(want) {
            let (g, wv) = (bf16(g) as f64, bf16(w) as f64);
            let d = (g - wv).abs();
            self.max = self.max.max(d / (wv.abs().max(rms) / 256.0));
            self.diff += (d != 0.0) as usize;
            self.n += 1;
            self.d2 += d * d;
            self.w2 += wv * wv;
        }
    }

    fn rel_l2(&self) -> f64 {
        (self.d2 / self.w2.max(1e-300)).sqrt()
    }
}

impl std::fmt::Display for Err {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "max {:.2} steps, {} of {} differ, rel L2 {:.2e}", self.max, self.diff, self.n, self.rel_l2())
    }
}

fn bf16(x: u16) -> f32 {
    f32::from_bits((x as u32) << 16)
}

/// Tolerances of the GPU drafter against the float64 reference. Measured (GB10, the four oracle cases): context K/V and f_rnn within
/// rounding flips (max 3.3 steps, rel L2 <= 6.8e-5; f_rnn bit-equal); the block's final rows hd rel L2 6.9e-3 (real features) and
/// 1.8e-2 (synthetic, 1,100 positions); the Markov state rel L2 <= 1.4e-2; logits max |d| <= 0.5625. The reference's own TP4-vs-one-rank
/// rounding moves hd by rel L2 7.3e-3, the state by 5.7e-3 and the logits by 0.5: the GPU is as far from the reference as the
/// reference's rounding placement is from itself. The bounds leave about 1.5-2x margin.
const TOL_KV_STEPS: f64 = 6.0;
const TOL_KV_L2: f64 = 2e-4;
const TOL_HD_L2: f64 = 3e-2;
const TOL_MARKOV_L2: f64 = 3e-2;
const TOL_LOGIT: f32 = 1.0;

fn check_case(name: &str, c: &Case, runs: &[RankRun]) {
    let ranks = runs.len();
    let nkv = Geometry::new(0, ranks).unwrap().nkv();
    let p_count = c.anchors.len();
    // every rank computes the same drafts and the same replicated bits
    for r in &runs[1..] {
        assert_eq!(r.tokens, runs[0].tokens, "{name}: a rank drafted other tokens");
        assert_eq!(r.forced_tokens, runs[0].forced_tokens, "{name}: a rank picked other tokens");
        for (a, b) in r.free.iter().chain(&r.forced).zip(runs[0].free.iter().chain(&runs[0].forced)) {
            assert!(a.hd == b.hd && a.frnn == b.frnn && a.state == b.state && a.latent == b.latent, "{name}: ranks differ");
        }
    }
    // context K/V of the rank's heads vs the reference [5][N][2][8][128], per head
    let mut kv = Err::default();
    for (rank, run) in runs.iter().enumerate() {
        for (l, rows) in run.kv.iter().enumerate() {
            for (q, row) in rows.iter().enumerate() {
                if row.is_empty() {
                    continue;
                }
                for kvi in 0..2 {
                    for j in 0..nkv {
                        let at = (((l * c.n + q) * 2 + kvi) * 8 + rank * nkv + j) * HEAD_DIM;
                        let got = &row[(kvi * nkv + j) * HEAD_DIM..(kvi * nkv + j + 1) * HEAD_DIM];
                        kv.add(got, &c.ctxkv[at..at + HEAD_DIM]);
                    }
                }
            }
        }
    }
    let r0 = &runs[0];
    let (mut hd, mut frnn, mut markov) = (Err::default(), Err::default(), Err::default());
    let (mut lg_max, mut lg_sum, mut lg_n) = (0f32, 0f64, 0usize);
    let (mut agree, mut forced_agree, mut flips) = (0usize, 0usize, 0usize);
    let mut first_div = vec![];
    for i in 0..p_count {
        let fr = &r0.free[i];
        for r in 0..BLOCK {
            hd.add(&fr.hd[r * H..(r + 1) * H], &c.hd[(i * BLOCK + r) * H..(i * BLOCK + r + 1) * H]);
        }
        frnn.add(&fr.frnn, &c.frnn[i * H..(i + 1) * H]);
        first_div.push((0..DRAFTS).find(|&s| r0.tokens[i][s] != c.drafts[i][s]).unwrap_or(DRAFTS));
        agree += (0..DRAFTS).filter(|&s| r0.tokens[i][s] == c.drafts[i][s]).count();
        // teacher-forced: the recurrence per step, logits over the whole vocabulary (the ranks' shards side by side)
        let fo = &r0.forced[i];
        for s in 0..DRAFTS {
            let at = (i * DRAFTS + s) * MARKOV_RANK;
            markov.add(&fo.state[s * MARKOV_RANK..(s + 1) * MARKOV_RANK], &c.state[at..at + MARKOV_RANK]);
            markov.add(&fo.latent[s * MARKOV_RANK..(s + 1) * MARKOV_RANK], &c.latent[at..at + MARKOV_RANK]);
            let want = &c.logits[(i * DRAFTS + s) * VOCAB_VALID..(i * DRAFTS + s + 1) * VOCAB_VALID];
            for (rank, run) in runs.iter().enumerate() {
                let sh = Geometry::new(rank, ranks).unwrap().shard();
                let got = &run.forced[i].logits[s * sh.n..(s + 1) * sh.n];
                for (k, &g) in got.iter().enumerate() {
                    let v = sh.base + k;
                    if v < VOCAB_VALID {
                        let d = (g - want[v]).abs();
                        lg_max = lg_max.max(d);
                        lg_sum += d as f64;
                        lg_n += 1;
                    } else {
                        assert_eq!(g, f32::NEG_INFINITY, "{name}: padding column {v} not -inf");
                    }
                }
            }
            let pick = r0.forced_tokens[i][s] as usize;
            let refpick = c.drafts[i][s] as usize;
            if pick == refpick {
                forced_agree += 1;
            } else {
                // a different pick must be a near-tie in the reference's own logits
                let gap = want[refpick] - want[pick];
                assert!(
                    gap <= TOL_LOGIT,
                    "{name} anchor {} step {}: picked {pick}, reference {refpick}, reference gap {gap}",
                    c.anchors[i],
                    s + 1
                );
                flips += 1;
            }
        }
    }
    let tot = p_count * DRAFTS;
    let acc_ref: Vec<usize> = (0..p_count)
        .map(|i| {
            let p = c.anchors[i];
            let truth = &c.tokens[(p + 1).min(c.tokens.len())..(p + 1 + DRAFTS).min(c.tokens.len())];
            truth.iter().zip(&c.drafts[i]).take_while(|(a, b)| **a as u32 == **b).count()
        })
        .collect();
    eprintln!(
        "{name} ({ranks} rank(s), anchors {:?}):\n  ctx K/V {kv}\n  f_rnn {frnn}\n  hd {hd}\n  Markov state+latent {markov}\n  logits max |d| \
         {lg_max} mean {:.2e}\n  drafts {agree}/{tot} equal (first divergence per anchor {first_div:?}); teacher-forced picks \
         {forced_agree}/{tot} equal ({flips} near-tie flips)\n  reference drafts the target accepted (greedy prefix) {acc_ref:?}",
        c.anchors,
        lg_sum / lg_n.max(1) as f64,
    );
    assert!(kv.max <= TOL_KV_STEPS && kv.rel_l2() <= TOL_KV_L2, "{name}: ctx K/V {kv}");
    assert!(frnn.max <= TOL_KV_STEPS && frnn.rel_l2() <= TOL_KV_L2, "{name}: f_rnn {frnn}");
    assert!(hd.rel_l2() <= TOL_HD_L2, "{name}: hd {hd}");
    assert!(markov.rel_l2() <= TOL_MARKOV_L2, "{name}: Markov state {markov}");
    assert!(lg_max <= TOL_LOGIT, "{name}: logits {lg_max}");
}

#[test]
fn matches_the_oracle_at_tp4() {
    let _g = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let (Some(_), Some(dir)) = (pack(), oracle_dir()) else {
        eprintln!("REXL3_INKLING2_DIR / REXL3_INKLING2_DSPARK_ORACLE unset: not run");
        return;
    };
    for name in ["real_raw-counting_tp4", "real_chat-sky-effort0.9_tp4", "long_tp4"] {
        let c = load_case(&dir, name);
        let runs = run_case(&c, 4);
        check_case(name, &c, &runs);
    }
}

#[test]
fn matches_the_oracle_on_one_rank() {
    let _g = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let (Some(_), Some(dir)) = (pack(), oracle_dir()) else {
        eprintln!("REXL3_INKLING2_DIR / REXL3_INKLING2_DSPARK_ORACLE unset: not run");
        return;
    };
    let name = "real_raw-counting_tp1";
    let c = load_case(&dir, name);
    // the yardstick: how far the reference's own TP4 rounding (bf16 rank partials) moves it from its one-rank rounding
    let c4 = load_case(&dir, "real_raw-counting_tp4");
    let (mut hd, mut markov, mut lg) = (Err::default(), Err::default(), 0f32);
    hd.add(&c.hd, &c4.hd);
    markov.add(&c.state, &c4.state);
    markov.add(&c.latent, &c4.latent);
    for (a, b) in c.logits.iter().zip(&c4.logits) {
        lg = lg.max((a - b).abs());
    }
    eprintln!("reference tp1 vs tp4 (rounding noise): hd {hd}; Markov {markov}; logits max |d| {lg}");
    let runs = run_case(&c, 1);
    check_case(name, &c, &runs);
}

// ---------------------------------------------------------------------------------------------------- invariance and state

const SYN: usize = 1300;

/// Drafts and the full trace of each request, per rank.
type Got = Vec<(Vec<[u32; DRAFTS]>, Vec<Trace>)>;

fn same(name: &str, a: &(Vec<[u32; DRAFTS]>, Vec<Trace>), b: &(Vec<[u32; DRAFTS]>, Vec<Trace>)) {
    assert_eq!(a.0, b.0, "{name}: drafts differ");
    for (x, y) in a.1.iter().zip(&b.1) {
        assert!(x == y, "{name}: traces differ");
    }
}

#[test]
fn rows_are_invariant_and_ranks_agree() {
    rows_invariant(PlaneFmt::Bf16);
}

#[test]
fn rows_are_invariant_and_ranks_agree_int8() {
    rows_invariant(PlaneFmt::Int8);
}

fn rows_invariant(plane: PlaneFmt) {
    let _g = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    if pack().is_none() {
        return;
    }
    let taps = synth_taps(SYN, 7);
    let toks = synth_tokens(SYN + 1, 8);
    let lens = [5usize, 700, 1100, 1300];
    let tables = interleaved(lens.len(), (SYN + BLOCK).div_ceil(PAGE_TOKENS));
    let got: Vec<(Got, Got, Got)> = tp_with(plane, 4, &tables, lens.len(), SYN + BLOCK, &taps, |r| {
        let segs: Vec<CommitSeg> =
            lens.iter().enumerate().map(|(s, &n)| CommitSeg { slot: s, pos0: 0, rows: n, tap_row0: 0 }).collect();
        r.commit(&segs).unwrap();
        let reqs: Vec<ProposeReq> = lens.iter().enumerate().map(|(s, &n)| ProposeReq { slot: s, anchor: toks[n] }).collect();
        let opts = ProposeOpts { force: None, trace: true };
        let one = |r: &mut Rank, q: &[ProposeReq]| {
            let o = r.propose(q, &opts).unwrap();
            (o.tokens, o.trace.unwrap())
        };
        let all = one(r, &reqs);
        let alone: Vec<_> = reqs.iter().map(|q| one(r, std::slice::from_ref(q))).collect();
        let rev: Vec<ProposeReq> = reqs.iter().rev().copied().collect();
        let rev = one(r, &rev);
        // twice in a row: deterministic
        let again = one(r, &reqs);
        same("repeat", &all, &again);
        (vec![all], alone, vec![rev])
    });
    for (rank, (all, alone, rev)) in got.iter().enumerate() {
        let all = &all[0];
        for (i, a) in alone.iter().enumerate() {
            same(&format!("rank {rank} request {i} alone"), &(vec![all.0[i]], vec![all.1[i].clone()]), a);
            let j = lens.len() - 1 - i;
            same(
                &format!("rank {rank} request {i} reversed"),
                &(vec![all.0[i]], vec![all.1[i].clone()]),
                &(vec![rev[0].0[j]], vec![rev[0].1[j].clone()]),
            );
        }
        if rank > 0 {
            let r0 = &got[0].0[0];
            assert_eq!(all.0, r0.0, "rank {rank}: other drafts");
            for (x, y) in all.1.iter().zip(&r0.1) {
                assert!(
                    x.hd == y.hd && x.state == y.state && x.latent == y.latent && x.frnn == y.frnn,
                    "rank {rank}: other bits"
                );
            }
        }
    }
    eprintln!("{plane:?}: drafts of lengths {lens:?}: {:?}", got[0].0[0].0);
}

/// The weights the drafter's block projections are uploaded as: bf16; rounded through MXINT8 on the host and uploaded as bf16; MXINT8 on the device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Wmode {
    Bf16,
    Rounded,
    Int8,
}

static WMODE: Mutex<Wmode> = Mutex::new(Wmode::Bf16);

/// `v` (`[len / k][k]` bf16 bits) through MXINT8 and back.
fn rounded(v: &[u16], k: usize) -> Vec<u16> {
    mxint8::dequantize(&mxint8::quantize(v, v.len() / k, k))
}

/// The drafts and traces of four requests at four lengths with the block projections in `mode`, per rank.
fn drafts_with(mode: Wmode) -> Vec<(Vec<[u32; DRAFTS]>, Vec<Trace>)> {
    *WMODE.lock().unwrap() = mode;
    let taps = synth_taps(SYN, 7);
    let toks = synth_tokens(SYN + 1, 8);
    let lens = [5usize, 700, 1100, 1300];
    let tables = interleaved(lens.len(), (SYN + BLOCK).div_ceil(PAGE_TOKENS));
    let got = tp(4, &tables, lens.len(), SYN + BLOCK, &taps, |r| {
        let segs: Vec<CommitSeg> =
            lens.iter().enumerate().map(|(s, &n)| CommitSeg { slot: s, pos0: 0, rows: n, tap_row0: 0 }).collect();
        r.commit(&segs).unwrap();
        let reqs: Vec<ProposeReq> = lens.iter().enumerate().map(|(s, &n)| ProposeReq { slot: s, anchor: toks[n] }).collect();
        let o = r.propose(&reqs, &ProposeOpts { force: None, trace: true }).unwrap();
        (o.tokens, o.trace.unwrap())
    });
    *WMODE.lock().unwrap() = Wmode::Bf16;
    got
}

/// The drafter with MXINT8 block projections is the bf16 drafter on the dequantized weights, bit for bit (drafts and every traced intermediate, on every
/// rank), and rounding the weights does change the drafter (so the equality is not vacuous).
#[test]
fn the_mxint8_drafter_is_the_bf16_drafter_on_the_dequantized_weights() {
    let _g = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    if pack().is_none() {
        return;
    }
    let (plain, round, int8) = (drafts_with(Wmode::Bf16), drafts_with(Wmode::Rounded), drafts_with(Wmode::Int8));
    for rank in 0..4 {
        same(&format!("rank {rank}: MXINT8 == rounded bf16"), &round[rank], &int8[rank]);
    }
    assert!(plain[0].1.iter().zip(&round[0].1).any(|(a, b)| a.hd != b.hd), "rounding the weights moved no bit of the drafter");
}

#[test]
fn rollback_and_restore_equal_replay() {
    rollback_restore(PlaneFmt::Bf16);
}

#[test]
fn rollback_and_restore_equal_replay_int8() {
    rollback_restore(PlaneFmt::Int8);
}

fn rollback_restore(plane: PlaneFmt) {
    let _g = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    if pack().is_none() {
        return;
    }
    // rows 0..1200 are the sequence; rows 1200.. are other features (rejected drafts' rows)
    let mut taps = synth_taps(1200, 11);
    taps.extend(synth_taps(16, 12));
    let toks = synth_tokens(1300, 13);
    let pages = 1216usize.div_ceil(PAGE_TOKENS);
    let mut tables = interleaved(2, pages);
    // slot 2 shares slot 1's pages (a prefix restore installs the snapshot's pages)
    tables.push(tables[1].clone());
    let p = 1103;
    let got = tp_with(plane, 4, &tables, 1, 1216, &taps, |r| {
        let opts = ProposeOpts { force: None, trace: true };
        let req = |s| [ProposeReq { slot: s, anchor: toks[p] }];
        // slot 0: 1100 rows, a verify window of 8 rows of other features committed at 1100, then rewritten with 3 true rows
        r.commit(&[CommitSeg { slot: 0, pos0: 0, rows: 1100, tap_row0: 0 }]).unwrap();
        r.commit(&[CommitSeg { slot: 0, pos0: 1100, rows: 8, tap_row0: 1200 }]).unwrap();
        r.commit(&[CommitSeg { slot: 0, pos0: 1100, rows: 3, tap_row0: 1100 }]).unwrap();
        let a = r.propose(&req(0), &opts).unwrap();
        // slot 1: the same 1103 rows in two chunks
        r.commit(&[CommitSeg { slot: 1, pos0: 0, rows: 300, tap_row0: 0 }]).unwrap();
        r.commit(&[CommitSeg { slot: 1, pos0: 300, rows: 803, tap_row0: 300 }]).unwrap();
        let b = r.propose(&req(1), &opts).unwrap();
        // slot 2: restored at 1103 from slot 1's pages and the taps of the last 1,024 positions
        assert!(
            r.adopt(CommitSeg { slot: 2, pos0: p - WINDOW + 1, rows: WINDOW - 1, tap_row0: p - WINDOW + 1 }).is_err(),
            "adopt of 1023 rows"
        );
        r.adopt(CommitSeg { slot: 2, pos0: p - WINDOW, rows: WINDOW, tap_row0: p - WINDOW }).unwrap();
        let c = r.propose(&req(2), &opts).unwrap();
        // 10 rows written at 1103..=1112, then 1103 alone rewritten: the next window starts at 80, whose ring row position 1112
        // (= 80 + 1032) overwrote: refused, never wrong
        r.commit(&[CommitSeg { slot: 0, pos0: p, rows: 10, tap_row0: 1200 }]).unwrap();
        r.commit(&[CommitSeg { slot: 0, pos0: p, rows: 1, tap_row0: p }]).unwrap();
        let lost = r.propose(&[ProposeReq { slot: 0, anchor: toks[p + 1] }], &opts);
        assert!(matches!(&lost, Err(DraftError::Refused(s)) if s.contains("rings")), "{lost:?}");
        [a, b, c].map(|o| (o.tokens, o.trace.unwrap()))
    });
    for (rank, [a, b, c]) in got.iter().enumerate() {
        same(&format!("rank {rank}: rollback vs replay"), a, b);
        same(&format!("rank {rank}: restore vs replay"), c, b);
    }
    eprintln!("{plane:?}: drafts at {p}: {:?}", got[0][0].0[0]);
}

/// The int8 plane against the bf16 plane on the same features: the free drafts mostly agree, and teacher-forced on the bf16 run's
/// drafts the block's final rows and the step logits stay within the bounds below (measured numbers are printed).
#[test]
fn int8_plane_tracks_the_bf16_plane() {
    let _g = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    if pack().is_none() {
        return;
    }
    let taps = synth_taps(SYN, 51);
    let toks = synth_tokens(SYN + 1, 52);
    let lens = [5usize, 300, 700, 1100, 1300];
    let tables = interleaved(lens.len(), (SYN + BLOCK).div_ceil(PAGE_TOKENS));
    let run = |plane: PlaneFmt, force: Option<&[[u32; DRAFTS]]>| {
        tp_with(plane, 4, &tables, lens.len(), SYN + BLOCK, &taps, |r| {
            let segs: Vec<CommitSeg> =
                lens.iter().enumerate().map(|(s, &n)| CommitSeg { slot: s, pos0: 0, rows: n, tap_row0: 0 }).collect();
            r.commit(&segs).unwrap();
            let reqs: Vec<ProposeReq> = lens.iter().enumerate().map(|(s, &n)| ProposeReq { slot: s, anchor: toks[n] }).collect();
            let free = r.propose(&reqs, &ProposeOpts { force: None, trace: false }).unwrap().tokens;
            let forced = force.map(|f| r.propose(&reqs, &ProposeOpts { force: Some(f), trace: true }).unwrap().trace.unwrap());
            let kv: Vec<Vec<u16>> = lens
                .iter()
                .enumerate()
                .filter(|(_, &n)| n > 1)
                .map(|(s, &n)| r.d.kv.read_position(GLOBAL_LAYER, s, n - 2, &r.tables[s], &r.st).unwrap())
                .collect();
            (free, forced, kv)
        })
        .swap_remove(0)
    };
    let (bf_drafts, _, bf_kv) = run(PlaneFmt::Bf16, None);
    let (bf_free, bf_tr, _) = run(PlaneFmt::Bf16, Some(bf_drafts.as_slice()));
    assert_eq!(bf_free, bf_drafts);
    let (i8_drafts, i8_tr, i8_kv) = run(PlaneFmt::Int8, Some(bf_drafts.as_slice()));
    let (bf_tr, i8_tr) = (bf_tr.unwrap(), i8_tr.unwrap());
    let agree = bf_drafts.iter().flatten().zip(i8_drafts.iter().flatten()).filter(|(a, b)| a == b).count();
    let total = lens.len() * DRAFTS;
    let rel = |a: &[u16], b: &[u16]| {
        let (mut d, mut w) = (0f64, 0f64);
        for (&x, &y) in a.iter().zip(b) {
            let (x, y) = (bf16(x) as f64, bf16(y) as f64);
            d += (x - y) * (x - y);
            w += x * x;
        }
        (d / w).sqrt()
    };
    let kv_l2 = bf_kv.iter().zip(&i8_kv).map(|(a, b)| rel(a, b)).fold(0f64, f64::max);
    let hd_l2 = bf_tr.iter().zip(&i8_tr).map(|(a, b)| rel(&a.hd, &b.hd)).fold(0f64, f64::max);
    let mut lg = 0f32;
    let mut picks = 0usize;
    for (a, b) in bf_tr.iter().zip(&i8_tr) {
        for (x, y) in a.logits.iter().zip(&b.logits) {
            if x.is_finite() {
                lg = lg.max((x - y).abs());
            }
        }
        picks += a
            .logits
            .chunks(a.logits.len() / DRAFTS)
            .zip(b.logits.chunks(b.logits.len() / DRAFTS))
            .filter(|(x, y)| x == y)
            .count();
    }
    eprintln!(
        "int8 vs bf16 plane, lengths {lens:?}: free drafts agree {agree}/{total}; layer-2 K/V rel L2 max {kv_l2:.3e}; forced hd rel L2 max \
         {hd_l2:.3e}; forced step logits max |d| {lg}; bit-equal forced step logit rows {picks}/{total}"
    );
    assert!(kv_l2 < INT8_KV_L2, "layer-2 K/V rel L2 {kv_l2}");
    assert!(hd_l2 < INT8_HD_L2, "hd rel L2 {hd_l2}");
    assert!(lg < INT8_LOGIT, "logits max |d| {lg}");
    assert!(agree * 4 >= total * 3, "free drafts agree {agree}/{total}");
}

/// Bounds of the int8 plane against the bf16 plane (int8_plane_tracks_the_bf16_plane). Measured (GB10, TP4 emulated, synthetic
/// features, lengths 5 .. 1,300): free drafts 35/35 equal; layer-2 K/V rel L2 1.18e-2 (7-bit values at a per-head power-of-two
/// scale); teacher-forced hd rel L2 2.05e-2; step logits max |d| 0.5 (one bf16 step at the softcap's scale). About 1.5-2x margin.
const INT8_KV_L2: f64 = 2e-2;
const INT8_HD_L2: f64 = 3e-2;
const INT8_LOGIT: f32 = 1.0;

/// The prefix-cache snapshot: a slot saved, the slot overwritten by another context, the snapshot loaded (with its layer-2 pages
/// copied by `copy_plane_page`) proposes the same bits as the original.
#[test]
fn slot_snapshot_restores_the_bits() {
    let _g = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    if pack().is_none() {
        return;
    }
    // rows 0..1100 context A, rows 1100..1800 context B
    let mut taps = synth_taps(1100, 61);
    taps.extend(synth_taps(700, 62));
    let toks = synth_tokens(1101, 63);
    let pages = 1108usize.div_ceil(PAGE_TOKENS);
    // slot 1's pages are the copies of slot 0's
    let tables = interleaved(2, pages);
    for plane in [PlaneFmt::Bf16, PlaneFmt::Int8] {
        let got = tp_with(plane, 1, &tables, 1, 1108, &taps, |r| {
            let opts = ProposeOpts { force: None, trace: true };
            let geo = Geometry::new(0, 1).unwrap();
            r.commit(&[CommitSeg { slot: 0, pos0: 0, rows: 1100, tap_row0: 0 }]).unwrap();
            let a = r.propose(&[ProposeReq { slot: 0, anchor: toks[1100] }], &opts).unwrap();
            let mut snap = DevBuf::alloc(16 + Drafter::slot_snapshot_bytes(geo)).unwrap();
            let book = r.d.save_slot(0, &mut snap, 16, &r.st).unwrap();
            assert_eq!(book.len, 1100);
            for (s, d) in r.tables[0].clone().into_iter().zip(r.tables[1].clone()) {
                r.d.copy_plane_page(s, d, &r.st).unwrap();
            }
            r.st.sync().unwrap();
            for pos in [0, 255, 256, 700, 1099] {
                let (x, y) = (
                    r.d.kv.read_position(GLOBAL_LAYER, 0, pos, &r.tables[0], &r.st),
                    r.d.kv.read_position(GLOBAL_LAYER, 1, pos, &r.tables[1], &r.st),
                );
                assert_eq!(x.unwrap(), y.unwrap(), "{plane:?}: the copied page at {pos}");
            }
            // slot 0 overwritten by B (its rings, f_rnn and pages)
            r.d.reset_slot(0);
            r.commit(&[CommitSeg { slot: 0, pos0: 0, rows: 700, tap_row0: 1100 }]).unwrap();
            let b = r.propose(&[ProposeReq { slot: 0, anchor: toks[700] }], &opts).unwrap();
            // A back into slot 1 (whose pages hold A's copies), then into slot 0 after copying the pages back
            r.d.load_slot(1, &snap, 16, book, &r.st).unwrap();
            let c = r.propose(&[ProposeReq { slot: 1, anchor: toks[1100] }], &opts).unwrap();
            for (s, d) in r.tables[1].clone().into_iter().zip(r.tables[0].clone()) {
                r.d.copy_plane_page(s, d, &r.st).unwrap();
            }
            r.d.load_slot(0, &snap, 16, book, &r.st).unwrap();
            let d = r.propose(&[ProposeReq { slot: 0, anchor: toks[1100] }], &opts).unwrap();
            assert!(
                r.d.load_slot(2, &snap, 16, book, &r.st).is_err() && r.d.copy_plane_page(0, pages as u32 * 2, &r.st).is_err()
            );
            [a, b, c, d].map(|o| (o.tokens, o.trace.unwrap()))
        });
        let [a, b, c, d] = &got[0];
        assert_ne!(a.1[0].hd, b.1[0].hd, "{plane:?}: B is another context");
        same(&format!("{plane:?}: loaded into another slot"), c, a);
        same(&format!("{plane:?}: loaded back into its slot"), d, a);
    }
}

#[test]
fn the_split_counts_agree() {
    if !device_available() {
        return;
    }
    for p in (0..9000).step_by(37).chain([255, 256, 257, 1023, 1024, 1025, 4096, 4097, 1 << 20]) {
        for local in [true, false] {
            assert_eq!(attn_parts_device(local, p), attn_parts(local, p), "local {local} p {p}");
        }
    }
}

#[test]
fn refuses_what_it_cannot_draft() {
    let _g = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    if pack().is_none() {
        return;
    }
    let taps = synth_taps(40, 21);
    let tables = interleaved(2, 1);
    let res = tp(1, &tables, 2, 200, &taps, |r| {
        let opts = ProposeOpts::default();
        let mut errs = vec![];
        errs.push(r.propose(&[ProposeReq { slot: 0, anchor: 5 }], &opts).err());
        errs.push(r.commit(&[CommitSeg { slot: 0, pos0: 3, rows: 2, tap_row0: 0 }]).err());
        r.commit(&[CommitSeg { slot: 0, pos0: 0, rows: 30, tap_row0: 0 }]).unwrap();
        errs.push(r.propose(&[ProposeReq { slot: 0, anchor: VOCAB_PADDED as u32 }], &opts).err());
        errs.push(r.propose(&[ProposeReq { slot: 0, anchor: 5 }, ProposeReq { slot: 0, anchor: 5 }], &opts).err());
        errs.push(r.commit(&[CommitSeg { slot: 1, pos0: 0, rows: 300, tap_row0: 0 }]).err());
        errs.push(r.propose(&[ProposeReq { slot: 0, anchor: 5 }], &opts).err());
        errs
    });
    let e = &res[0];
    assert!(e[..5].iter().all(|x| matches!(x, Some(DraftError::Refused(_)))), "{e:?}");
    assert!(e[5].is_none(), "{e:?}");
}

// ---------------------------------------------------------------------------------------------------- golden

#[test]
fn golden_inkling2_dspark_hashes() {
    let _g = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    if pack().is_none() {
        return;
    }
    let taps = synth_taps(SYN, 31);
    let toks = synth_tokens(SYN + 1, 32);
    let lens = [1usize, 64, 1024, 1300];
    let tables = interleaved(lens.len(), (SYN + BLOCK).div_ceil(PAGE_TOKENS));
    let mut text = String::new();
    // the bf16 plane's lines, then the int8 plane's (prefixed `int8`)
    for (plane, tag) in [(PlaneFmt::Bf16, ""), (PlaneFmt::Int8, "int8 ")] {
        let got = tp_with(plane, 4, &tables, lens.len(), SYN + BLOCK, &taps, |r| {
            let segs: Vec<CommitSeg> =
                lens.iter().enumerate().map(|(s, &n)| CommitSeg { slot: s, pos0: 0, rows: n, tap_row0: 0 }).collect();
            r.commit(&segs).unwrap();
            let reqs: Vec<ProposeReq> = lens.iter().enumerate().map(|(s, &n)| ProposeReq { slot: s, anchor: toks[n] }).collect();
            let o = r.propose(&reqs, &ProposeOpts { force: None, trace: true }).unwrap();
            let kv: Vec<u16> = (0..LAYERS).flat_map(|l| r.d.kv.read_position(l, 3, 1299, &r.tables[3], &r.st).unwrap()).collect();
            (o.tokens, o.trace.unwrap(), kv)
        });
        for (rank, (tokens, trace, kv)) in got.iter().enumerate() {
            let hd: Vec<u16> = trace.iter().flat_map(|t| t.hd.iter().copied()).collect();
            let lg: Vec<f32> = trace.iter().flat_map(|t| t.logits.iter().copied()).collect();
            let st: Vec<u16> = trace.iter().flat_map(|t| t.state.iter().chain(&t.latent).copied()).collect();
            text += &format!(
                "{tag}rank {rank} lengths {lens:?} drafts {:016x} hd {:016x} markov {:016x} logits {:016x} kv@1299 {:016x}\n",
                fnv(bytes(tokens)),
                fnv(bytes(&hd)),
                fnv(bytes(&st)),
                fnv(bytes(&lg)),
                fnv(bytes(kv))
            );
        }
    }
    let path = common::repo_root().join("testdata/gpu/golden_inkling2_dspark.txt");
    if let Ok(dst) = std::env::var("REXL3_GOLDEN_OUT") {
        std::fs::write(&dst, &text).unwrap();
        eprintln!("wrote {dst}:\n{text}");
        return;
    }
    let want = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    assert_eq!(text, want, "golden hashes differ from {}", path.display());
}

#[test]
#[ignore]
fn bench_propose() {
    let _g = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    if pack().is_none() {
        return;
    }
    let taps = synth_taps(SYN, 41);
    let toks = synth_tokens(SYN + 1, 42);
    let tables = interleaved(1, (SYN + BLOCK).div_ceil(PAGE_TOKENS));
    let ms = tp(4, &tables, 1, SYN + BLOCK, &taps, |r| {
        r.commit(&[CommitSeg { slot: 0, pos0: 0, rows: SYN, tap_row0: 0 }]).unwrap();
        let req = [ProposeReq { slot: 0, anchor: toks[SYN] }];
        r.propose(&req, &ProposeOpts::default()).unwrap();
        let t = std::time::Instant::now();
        for _ in 0..10 {
            r.propose(&req, &ProposeOpts::default()).unwrap();
        }
        t.elapsed().as_secs_f64() * 100.0
    });
    eprintln!("propose at {SYN}, emulated TP4 (rank threads share one GPU): {:.2} ms", ms[0]);
}
