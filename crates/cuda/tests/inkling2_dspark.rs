//! Inkling 2's DSpark drafter (`gb_cuda::inkling2::dspark`) on the real drafter weights (`mtp.safetensors` of `REXL3_INKLING2_DIR`,
//! the pack or a rank's share; the target's embed / unembed from the same folder), TP4 emulated on one GPU: four rank threads, each
//! with its cut of the weights and its vocabulary shard, summing their partials through an in-process rank-order fp32 all-reduce.
//!
//! - against the lab's float64 reference (the DSpark reference oracle, fixtures of the oracle's scripts in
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
use gb_cuda::inkling2::{HIDDEN as H, VOCAB_PADDED, VOCAB_VALID};
use gb_cuda::nccl::{sum_slots_f32, SumOperand};
use gb_cuda::{device_available, CudaError, DevBuf, Stream};
use std::cell::UnsafeCell;
use std::collections::HashMap;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Barrier, LazyLock, Mutex};

/// `REXL3_REQUIRE_GPU=1`: a missing device or pack fails the test instead of letting it pass by not running (set by every gate run).
#[allow(dead_code)]
fn not_run(why: &str) {
    if std::env::var("REXL3_REQUIRE_GPU").as_deref() == Ok("1") {
        panic!("REXL3_REQUIRE_GPU=1 and {why}");
    }
    eprintln!("{why}: not run");
}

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
        not_run("no CUDA device");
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
    unembed: DevBuf,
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
                    let w = DraftWeights::upload(&host, &unembed, &st).unwrap();
                    assert_eq!(w.bytes(), weight_bytes(&host), "rank {rank}: the weights' device bytes");
                    drop(host);
                    let opts = DrafterOptions { slots: tables.len(), pages, max_reqs, max_context, plane };
                    let d = Drafter::new(w, opts).unwrap();
                    assert_eq!(d.bytes(), planned_bytes(geo, &opts), "rank {rank}: allocated != planned for {opts:?}");
                    let table = BlockTable::from_host(tables, max_blocks).unwrap();
                    let taps = DevBuf::from_slice(taps).unwrap();
                    gb_cuda::rt::device_sync().unwrap();
                    let comm: Box<dyn DraftComm> = if ranks == 1 { Box::new(Solo) } else { Box::new(EmuComm { rank, sh }) };
                    let mut r = Rank { d, comm, st, table, tables: tables.to_vec(), unembed, taps };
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

// ---------------------------------------------------------------------------------------------------- the Mini
//
// The Mini's drafter (`gb_cuda::inkling2::dspark::mini`) on the real `mtp.safetensors` of the Mini pack (`REXL3_INKLING2_LOOP_DIR`) and the
// target's EXL3 unembed and embedding from the same folder, one GPU, TP1. Against the lab's float64 reference
// (the oracle's scripts, cases in `REXL3_INKLING2_LOOP_DSPARK_ORACLE`): context K/V of every layer, `f_rnn`, the block's rows,
// the teacher-forced Markov state, latent and logits, and the greedy drafts; and, without the reference: incremental commit == one commit,
// rollback == replay, row invariance across windows (the 1,024 window edges included), the int8 plane against the bf16 plane, the slot
// snapshot, and graph replay == eager (with the programmatic-dependent-launch mask off and on).
mod mini_drafter {
    use super::{bf16, bytes, fnv, interleaved, to_bf, u16s, Err, ONE_AT_A_TIME};
    use crate::common::{read_npy, Rng};
    use crate::inkling2_support as pk;
    use gb_cuda::attention::BlockTable;
    use gb_cuda::exl3_linear::Exl3Weights;
    use gb_cuda::graph::Graph;
    use gb_cuda::inkling2::dspark::mini::*;
    use gb_cuda::inkling2::dspark::{
        attn_parts, CommitSeg, DraftError, DrafterOptions, PlaneFmt, ProposeOpts, ProposeOut, ProposeReq, Trace, BLOCK, DRAFTS, HEAD_DIM,
        MARKOV_RANK, PAGE_TOKENS, WINDOW,
    };
    use gb_cuda::inkling2::VOCAB_VALID;
    use gb_cuda::{device_available, DevBuf, Stream};
    use std::path::{Path, PathBuf};
    use std::sync::LazyLock;

    // ------------------------------------------------------------------------------------------------ the pack

    /// The drafter's host weights: its file is scanned alone (a folder holding a link to it) and every group and BF16 tensor read.
    static HOST: LazyLock<Option<MiniHostDrafter>> = LazyLock::new(|| {
        pk::mini_pack()?;
        let dir = PathBuf::from(std::env::var_os("REXL3_INKLING2_LOOP_DIR")?);
        let tmp = std::env::temp_dir().join(format!("rexl3-mini-mtp-{}", std::process::id()));
        std::fs::create_dir_all(&tmp).unwrap();
        let link = tmp.join("mtp.safetensors");
        let _ = std::fs::remove_file(&link);
        std::os::unix::fs::symlink(dir.join("mtp.safetensors"), &link).unwrap();
        let m = gb_exl3::checkpoint::scan(&tmp, true).expect("scan mtp.safetensors");
        assert!(m.bad.is_empty() && m.issues.is_empty(), "mtp.safetensors: {:?} {:?}", m.bad, m.issues);
        let plain = |n: &str| -> Vec<u16> {
            let e = m.plain.get(n).unwrap_or_else(|| panic!("{n}"));
            assert_eq!(e.dtype, "BF16", "{n}");
            m.read_u16(e).unwrap()
        };
        let grp = |p: &str| m.load_group(p).unwrap_or_else(|e| panic!("{p}: {e}"));
        let layers = (0..LAYERS)
            .map(|l| {
                let (p, a) = (format!("layers.{l}."), format!("layers.{l}.self_attn."));
                MiniLayerHost {
                    dflare_norm: plain(&format!("{p}dflare_norm.weight")),
                    input_norm: plain(&format!("{p}input_layernorm.weight")),
                    post_attention_norm: plain(&format!("{p}post_attention_layernorm.weight")),
                    q_norm: plain(&format!("{a}q_norm.weight")),
                    k_norm: plain(&format!("{a}k_norm.weight")),
                    k_norm_ctx: plain(&format!("{a}k_norm_ctx.weight")),
                    q_proj: grp(&format!("{a}q_proj")),
                    k_proj: grp(&format!("{a}k_proj")),
                    v_proj: grp(&format!("{a}v_proj")),
                    o_proj: grp(&format!("{a}o_proj")),
                    k_proj_ctx: grp(&format!("{a}k_proj_ctx")),
                    v_proj_ctx: grp(&format!("{a}v_proj_ctx")),
                    gate_proj: grp(&format!("{p}mlp.gate_proj")),
                    up_proj: grp(&format!("{p}mlp.up_proj")),
                    down_proj: grp(&format!("{p}mlp.down_proj")),
                }
            })
            .collect();
        let host = MiniHostDrafter {
            fuse_weight: plain("fuse_weight"),
            mask_embed: plain("mask_embed"),
            norm: plain("norm.weight"),
            layers,
            markov: MiniMarkovHost {
                dflare_norm: plain("markov_head.dflare_norm.weight"),
                rnn_proj: grp("markov_head.rnn_proj"),
                markov_w1: plain("markov_head.markov_w1.weight"),
                hidden_out: grp("markov_head.hidden_out"),
            },
        };
        let _ = std::fs::remove_dir_all(&tmp);
        host.check().expect("the pack's drafter is the Mini's geometry");
        Some(host)
    });

    static EMBED: LazyLock<Vec<u16>> = LazyLock::new(|| pk::mini_bf16_bits("model.llm.embed.weight"));

    /// The target's tables on the device.
    struct World {
        embed: DevBuf,
        embed_norm: DevBuf,
        unembed: Exl3Weights,
    }

    fn world() -> Option<(&'static MiniHostDrafter, World)> {
        if !device_available() {
            super::not_run("no CUDA device");
            return None;
        }
        let Some(host) = HOST.as_ref() else {
            super::not_run("REXL3_INKLING2_LOOP_DIR unset");
            return None;
        };
        let ck = pk::mini_pack().unwrap();
        let w = World {
            embed: DevBuf::from_slice(&EMBED).unwrap(),
            embed_norm: DevBuf::from_slice(&pk::mini_bf16_bits("model.llm.embed_norm.weight")).unwrap(),
            unembed: Exl3Weights::from_loaded(&ck.load_group("model.llm.unembed").unwrap()).unwrap(),
        };
        Some((host, w))
    }

    /// One drafter with its stream, page table and the host feature rows it commits from.
    struct Run {
        d: MiniDrafter,
        st: Stream,
        table: BlockTable,
        tables: Vec<Vec<u32>>,
        taps: DevBuf,
    }

    impl Run {
        fn new(host: &MiniHostDrafter, w: &World, plane: PlaneFmt, tables: &[Vec<u32>], max_reqs: usize, max_context: usize, taps: &[u16]) -> Run {
            let st = Stream::new().unwrap();
            let weights = MiniDraftWeights::upload(host, &w.unembed, &st).unwrap();
            let pages = tables.iter().flatten().max().map_or(1, |&m| m as usize + 1);
            let max_blocks = tables.iter().map(|t| t.len()).max().unwrap_or(1);
            let opts = DrafterOptions { slots: tables.len(), pages, max_reqs, max_context, plane };
            let d = MiniDrafter::new(weights, opts).unwrap();
            assert_eq!(d.bytes(), planned_bytes(&d.w, &opts), "allocated != planned for {opts:?}");
            let table = BlockTable::from_host(tables, max_blocks).unwrap();
            let taps = DevBuf::from_slice(taps).unwrap();
            gb_cuda::rt::device_sync().unwrap();
            Run { d, st, table, tables: tables.to_vec(), taps }
        }

        fn t<'a>(w: &'a World) -> MiniTargetTables<'a> {
            MiniTargetTables { embed: &w.embed, embed_norm: &w.embed_norm, unembed: &w.unembed }
        }

        fn propose(&mut self, w: &World, reqs: &[ProposeReq], opts: &ProposeOpts<'_>) -> ProposeOut {
            self.d.propose(reqs, &Self::t(w), &self.table, opts, &self.st).unwrap()
        }

        fn commit(&mut self, segs: &[CommitSeg]) {
            self.d.commit(segs, &self.taps, TAP_ROW, &self.table, &self.st).unwrap();
            self.st.sync().unwrap();
        }
    }

    const TRACE: ProposeOpts<'static> = ProposeOpts { force: None, trace: true };

    /// Seeded synthetic features `[n][4][2304]` (bf16 bits), tap t of scale 0.5, 1, 2, 4 (the generator's `long` case's scales).
    fn synth_taps(n: usize, seed: u64) -> Vec<u16> {
        let scale = [0.5f32, 1.0, 2.0, 4.0];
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

    // ------------------------------------------------------------------------------------------------ the oracle

    fn oracle_dir() -> Option<PathBuf> {
        let d = PathBuf::from(std::env::var_os("REXL3_INKLING2_LOOP_DSPARK_ORACLE")?);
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

    /// What the drafter brings back from an oracle case.
    struct CaseRun {
        tokens: Vec<[u32; DRAFTS]>,
        free: Vec<Trace>,
        forced_tokens: Vec<[u32; DRAFTS]>,
        forced: Vec<Trace>,
        /// `[layer][position][kv_row]`, the positions the last anchor's window reads
        kv: Vec<Vec<Vec<u16>>>,
    }

    fn run_case(host: &MiniHostDrafter, w: &World, plane: PlaneFmt, c: &Case) -> CaseRun {
        let max_ctx = c.n + BLOCK;
        let tables = interleaved(1, max_ctx.div_ceil(PAGE_TOKENS));
        let mut r = Run::new(host, w, plane, &tables, 1, max_ctx, &c.feats);
        let mut done = 0;
        let mut out = CaseRun { tokens: vec![], free: vec![], forced_tokens: vec![], forced: vec![], kv: vec![] };
        for (i, &p) in c.anchors.iter().enumerate() {
            if p > done {
                r.commit(&[CommitSeg { slot: 0, pos0: done, rows: p - done, tap_row0: done }]);
                done = p;
            }
            let req = [ProposeReq { slot: 0, anchor: c.tokens[p] as u32 }];
            let free = r.propose(w, &req, &TRACE);
            out.tokens.push(free.tokens[0]);
            out.free.push(free.trace.unwrap().remove(0));
            let force = [c.drafts[i]];
            let forced = r.propose(w, &req, &ProposeOpts { force: Some(&force), trace: true });
            out.forced_tokens.push(forced.tokens[0]);
            out.forced.push(forced.trace.unwrap().remove(0));
        }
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
    }

    /// Tolerances against the float64 reference, about 2-2.5x the first measured run (GB10, the `long` case, `kernels-draft` record): context
    /// K/V rel L2 9.3e-4 on the bf16 plane and 6.2e-3 on the int8 plane (the quantiser's own error), hd 1.2e-2 / 1.5e-2, Markov state 1.2e-2 /
    /// 1.5e-2, logits max |d| 0.375 / 0.5. The EXL3 launches round their rotated input to fp16 (5.6e-4 to 9.2e-4 of a row's rms against the exact
    /// decode, `kernels-dense`), so every linear is that far from the oracle's exact product before any bf16 rounding; f_rnn (no linear) is
    /// bit-equal.
    fn tol_kv_l2(plane: PlaneFmt) -> f64 {
        match plane {
            PlaneFmt::Bf16 => 2e-3,
            PlaneFmt::Int8 => 1.5e-2,
        }
    }
    const TOL_HD_L2: f64 = 3e-2;
    const TOL_MARKOV_L2: f64 = 3e-2;
    const TOL_LOGIT: f32 = 1.0;

    fn check_case(name: &str, plane: PlaneFmt, c: &Case, r: &CaseRun) {
        let p_count = c.anchors.len();
        let mut kv = Err::default();
        for (l, rows) in r.kv.iter().enumerate() {
            for (q, row) in rows.iter().enumerate() {
                if row.is_empty() {
                    continue;
                }
                for kvi in 0..2 {
                    for j in 0..KV_HEADS {
                        let at = (((l * c.n + q) * 2 + kvi) * KV_HEADS + j) * HEAD_DIM;
                        let o = (kvi * KV_HEADS + j) * HEAD_DIM;
                        kv.add(&row[o..o + HEAD_DIM], &c.ctxkv[at..at + HEAD_DIM]);
                    }
                }
            }
        }
        let (mut hd, mut frnn, mut markov, mut latent) = (Err::default(), Err::default(), Err::default(), Err::default());
        let (mut lg_max, mut lg_sum, mut lg_n) = (0f32, 0f64, 0usize);
        let (mut agree, mut forced_agree, mut flips, mut worst_gap) = (0usize, 0usize, 0usize, 0f32);
        let mut first_div = vec![];
        for i in 0..p_count {
            let fr = &r.free[i];
            for row in 0..BLOCK {
                hd.add(&fr.hd[row * H..(row + 1) * H], &c.hd[(i * BLOCK + row) * H..(i * BLOCK + row + 1) * H]);
            }
            frnn.add(&fr.frnn, &c.frnn[i * H..(i + 1) * H]);
            first_div.push((0..DRAFTS).find(|&s| r.tokens[i][s] != c.drafts[i][s]).unwrap_or(DRAFTS));
            agree += (0..DRAFTS).filter(|&s| r.tokens[i][s] == c.drafts[i][s]).count();
            let fo = &r.forced[i];
            for s in 0..DRAFTS {
                let at = (i * DRAFTS + s) * MARKOV_RANK;
                markov.add(&fo.state[s * MARKOV_RANK..(s + 1) * MARKOV_RANK], &c.state[at..at + MARKOV_RANK]);
                latent.add(&fo.latent[s * MARKOV_RANK..(s + 1) * MARKOV_RANK], &c.latent[at..at + MARKOV_RANK]);
                let want = &c.logits[(i * DRAFTS + s) * VOCAB_VALID..(i * DRAFTS + s + 1) * VOCAB_VALID];
                let got = &fo.logits[s * VOCAB_COLS..(s + 1) * VOCAB_COLS];
                for (v, &g) in got.iter().enumerate() {
                    if v < VOCAB_VALID {
                        let d = (g - want[v]).abs();
                        lg_max = lg_max.max(d);
                        lg_sum += d as f64;
                        lg_n += 1;
                    } else {
                        assert_eq!(g, f32::NEG_INFINITY, "{name}: padding column {v} not -inf");
                    }
                }
                let pick = r.forced_tokens[i][s] as usize;
                let refpick = c.drafts[i][s] as usize;
                if pick == refpick {
                    forced_agree += 1;
                } else {
                    // a different pick must be a near-tie in the reference's own logits
                    let gap = want[refpick] - want[pick];
                    worst_gap = worst_gap.max(gap);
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
        // the leading drafts that equal the tokens the target went on to produce (meaningful on a real-feature case only)
        let accepted: Vec<usize> = (0..p_count)
            .map(|i| {
                let p = c.anchors[i];
                let truth = &c.tokens[(p + 1).min(c.tokens.len())..(p + 1 + DRAFTS).min(c.tokens.len())];
                truth.iter().zip(&r.tokens[i]).take_while(|(a, b)| **a as u32 == **b).count()
            })
            .collect();
        eprintln!(
            "{name} (anchors {:?}):\n  ctx K/V {kv}\n  f_rnn {frnn}\n  hd {hd}\n  Markov state {markov}\n  Markov latent {latent}\n  logits max |d| {lg_max} mean {:.2e}\n  \
             drafts {agree}/{tot} equal (first divergence per anchor {first_div:?}); teacher-forced picks {forced_agree}/{tot} equal ({flips} flips, \
             worst reference gap {worst_gap})\n  drafts equal to the target's next tokens (greedy prefix, of at most {DRAFTS}): {accepted:?}",
            c.anchors,
            lg_sum / lg_n.max(1) as f64,
        );
        assert!(kv.rel_l2() <= tol_kv_l2(plane), "{name}: ctx K/V {kv}");
        assert!(hd.rel_l2() <= TOL_HD_L2, "{name}: hd {hd}");
        assert!(markov.rel_l2() <= TOL_MARKOV_L2 && latent.rel_l2() <= TOL_MARKOV_L2, "{name}: Markov {markov} {latent}");
        assert!(lg_max <= TOL_LOGIT, "{name}: logits {lg_max}");
    }

    #[test]
    fn mini_matches_the_oracle() {
        let _g = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let (Some((host, w)), Some(dir)) = (world(), oracle_dir()) else {
            eprintln!("REXL3_INKLING2_LOOP_DIR / REXL3_INKLING2_LOOP_DSPARK_ORACLE unset: not run");
            return;
        };
        // every case the folder holds (`C_meta.json`), the synthetic `long` first, then the real-feature cases by name
        let mut names: Vec<String> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok()?.file_name().to_str()?.strip_suffix("_meta.json").map(String::from))
            .collect();
        names.sort_by_key(|n| (n != "long", n.clone()));
        let mut ran = 0;
        for name in &names {
            let c = load_case(&dir, name);
            for plane in [PlaneFmt::Bf16, PlaneFmt::Int8] {
                let r = run_case(host, &w, plane, &c);
                check_case(&format!("{name} {plane:?} plane"), plane, &c, &r);
            }
            ran += 1;
        }
        assert!(ran > 0, "no oracle case found in {}", dir.display());
    }

    // ------------------------------------------------------------------------------------------------ invariance and state

    const SYN: usize = 1300;

    fn same(name: &str, a: &(Vec<[u32; DRAFTS]>, Vec<Trace>), b: &(Vec<[u32; DRAFTS]>, Vec<Trace>)) {
        assert_eq!(a.0, b.0, "{name}: drafts differ");
        for (x, y) in a.1.iter().zip(&b.1) {
            assert!(x == y, "{name}: traces differ");
        }
    }

    #[test]
    fn mini_rows_are_invariant_across_windows() {
        for plane in [PlaneFmt::Bf16, PlaneFmt::Int8] {
            rows_invariant(plane);
        }
    }

    fn rows_invariant(plane: PlaneFmt) {
        let _g = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let Some((host, w)) = world() else { return };
        let taps = synth_taps(SYN, 7);
        let toks = synth_tokens(SYN + 1, 8);
        // short, mid, the window edges (1,023 .. 1,033) and long contexts
        let lens = [5usize, 700, 1023, 1024, 1025, 1031, 1032, 1033, 1100, 1300];
        let tables = interleaved(lens.len(), (SYN + BLOCK).div_ceil(PAGE_TOKENS));
        let mut r = Run::new(host, &w, plane, &tables, lens.len(), SYN + BLOCK, &taps);
        let segs: Vec<CommitSeg> =
            lens.iter().enumerate().map(|(s, &n)| CommitSeg { slot: s, pos0: 0, rows: n, tap_row0: 0 }).collect();
        r.commit(&segs);
        let reqs: Vec<ProposeReq> = lens.iter().enumerate().map(|(s, &n)| ProposeReq { slot: s, anchor: toks[n] }).collect();
        let one = |r: &mut Run, q: &[ProposeReq]| {
            let o = r.propose(&w, q, &TRACE);
            (o.tokens, o.trace.unwrap())
        };
        let all = one(&mut r, &reqs);
        let alone: Vec<_> = reqs.iter().map(|q| one(&mut r, std::slice::from_ref(q))).collect();
        let rev: Vec<ProposeReq> = reqs.iter().rev().copied().collect();
        let rev = one(&mut r, &rev);
        let again = one(&mut r, &reqs);
        same("repeat", &all, &again);
        for (i, a) in alone.iter().enumerate() {
            same(&format!("request {i} (length {}) alone", lens[i]), &(vec![all.0[i]], vec![all.1[i].clone()]), a);
            let j = lens.len() - 1 - i;
            same(
                &format!("request {i} (length {}) reversed", lens[i]),
                &(vec![all.0[i]], vec![all.1[i].clone()]),
                &(vec![rev.0[j]], vec![rev.1[j].clone()]),
            );
        }
        eprintln!("{plane:?}: lengths {lens:?}: every request alone, in a reversed batch and repeated equals the batch (drafts and traces)");
        eprintln!("  drafts: {:?}", all.0);
    }

    #[test]
    fn mini_incremental_commit_equals_one_commit_and_rollback_equals_replay() {
        for plane in [PlaneFmt::Bf16, PlaneFmt::Int8] {
            rollback_restore(plane);
        }
    }

    fn rollback_restore(plane: PlaneFmt) {
        let _g = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let Some((host, w)) = world() else { return };
        // rows 0..1200 are the sequence; rows 1200.. are other features (a rejected window's rows)
        let mut taps = synth_taps(1200, 11);
        taps.extend(synth_taps(16, 12));
        let toks = synth_tokens(1300, 13);
        let tables = interleaved(5, 1216usize.div_ceil(PAGE_TOKENS));
        let mut r = Run::new(host, &w, plane, &tables, 1, 1216, &taps);
        let p = 1103;
        let req = |s| [ProposeReq { slot: s, anchor: toks[p] }];
        // slot 0: 1100 rows, a window of 8 rows of other features committed at 1100, then rewritten with 3 true rows
        r.commit(&[CommitSeg { slot: 0, pos0: 0, rows: 1100, tap_row0: 0 }]);
        r.commit(&[CommitSeg { slot: 0, pos0: 1100, rows: 8, tap_row0: 1200 }]);
        r.commit(&[CommitSeg { slot: 0, pos0: 1100, rows: 3, tap_row0: 1100 }]);
        let a = r.propose(&w, &req(0), &TRACE);
        // slot 1: the same 1103 rows in two chunks; slot 2: in one; slot 3: in chunks of 7 rows after 1000 (many incremental commits)
        r.commit(&[CommitSeg { slot: 1, pos0: 0, rows: 300, tap_row0: 0 }]);
        r.commit(&[CommitSeg { slot: 1, pos0: 300, rows: 803, tap_row0: 300 }]);
        let b = r.propose(&w, &req(1), &TRACE);
        r.commit(&[CommitSeg { slot: 2, pos0: 0, rows: 1103, tap_row0: 0 }]);
        let c = r.propose(&w, &req(2), &TRACE);
        r.commit(&[CommitSeg { slot: 3, pos0: 0, rows: 1000, tap_row0: 0 }]);
        let mut at = 1000;
        while at < 1103 {
            let n = (1103 - at).min(7);
            r.commit(&[CommitSeg { slot: 3, pos0: at, rows: n, tap_row0: at }]);
            at += n;
        }
        let d = r.propose(&w, &req(3), &TRACE);
        // slot 4: committed past the window and rewound by 3 rows twice
        r.commit(&[CommitSeg { slot: 4, pos0: 0, rows: 1106, tap_row0: 0 }]);
        r.commit(&[CommitSeg { slot: 4, pos0: 1103, rows: 3, tap_row0: 1200 }]);
        r.commit(&[CommitSeg { slot: 4, pos0: 1103, rows: 3, tap_row0: 1200 + 3 }]);
        r.commit(&[CommitSeg { slot: 4, pos0: 1100, rows: 3, tap_row0: 1100 }]);
        let e = r.propose(&w, &req(4), &TRACE);
        let key = |o: &ProposeOut| (o.tokens.clone(), o.trace.clone().unwrap());
        same("rollback == replay (slot 0 vs slot 2)", &key(&a), &key(&c));
        same("two chunks == one (slot 1 vs slot 2)", &key(&b), &key(&c));
        same("many small commits == one (slot 3 vs slot 2)", &key(&d), &key(&c));
        same("rewound twice == replay (slot 4 vs slot 2)", &key(&e), &key(&c));
        // the stored context is the same too, position by position, on every layer
        for l in 0..LAYERS {
            for q in (1103usize.saturating_sub(WINDOW)..1103).step_by(37).chain([1102]) {
                let x = r.d.kv.read_position(l, 2, q, &r.tables[2], &r.st).unwrap();
                for s in [0usize, 1, 3, 4] {
                    assert_eq!(r.d.kv.read_position(l, s, q, &r.tables[s], &r.st).unwrap(), x, "{plane:?} layer {l} position {q} slot {s}");
                }
            }
        }
        assert_eq!(r.d.kv.read_frnn(0, &r.st).unwrap(), r.d.kv.read_frnn(2, &r.st).unwrap());
        eprintln!("{plane:?}: drafts at {p}: {:?}; rollback, chunked and many-commit replays are bit-equal", a.tokens[0]);
    }

    #[test]
    fn mini_slot_snapshot_restores_the_bits() {
        let _g = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let Some((host, w)) = world() else { return };
        let taps = synth_taps(1250, 21);
        let toks = synth_tokens(1300, 22);
        let pages = 1260usize.div_ceil(PAGE_TOKENS);
        let tables = interleaved(2, pages);
        let mut r = Run::new(host, &w, PlaneFmt::Int8, &tables, 1, 1260, &taps);
        r.commit(&[CommitSeg { slot: 0, pos0: 0, rows: 1250, tap_row0: 0 }]);
        let a = r.propose(&w, &[ProposeReq { slot: 0, anchor: toks[1250] }], &TRACE);
        let mut snap = DevBuf::alloc(MiniDrafter::slot_snapshot_bytes()).unwrap();
        let book = r.d.save_slot(0, &mut snap, 0, &r.st).unwrap();
        // the engine copies the plane's pages with the target's
        for (s, d) in tables[0].iter().zip(&tables[1]) {
            r.d.copy_plane_page(*s, *d, &r.st).unwrap();
        }
        r.d.load_slot(1, &snap, 0, book, &r.st).unwrap();
        let b = r.propose(&w, &[ProposeReq { slot: 1, anchor: toks[1250] }], &TRACE);
        same("restored slot", &(a.tokens, a.trace.unwrap()), &(b.tokens, b.trace.unwrap()));
        eprintln!("a slot restored from its snapshot and plane pages proposes the same bits");
    }

    /// The norm rows at the Mini's width: a row of 2,304 is 9 columns on each of 256 threads (the Small's 4,608 is the same 9 on 512), summed in
    /// double by the warp shfl_xor tree and then the 8 warps in order, where this reference sums the 2,304 squares front to back. The two
    /// double sums differ by rounding at 2^-53, which moves a bf16 output only when a value sits that close to a rounding tie, so over
    /// 5.5 million outputs (2,400 rows x 2,304; f_rnn is the Markov head's mix: `bf16(rmsnorm_w(sum_t alpha[3][t] F_t, dflare_norm))`) none may differ.
    #[test]
    fn mini_norm_rows_equal_the_float64_reference() {
        let _g = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let Some((host, w)) = world() else { return };
        const SLOTS: usize = 48;
        const ROUNDS: usize = 50;
        let n = SLOTS * ROUNDS;
        let taps = synth_taps(n, 71);
        let tables = interleaved(SLOTS, 1);
        let mut r = Run::new(host, &w, PlaneFmt::Bf16, &tables, 1, 64, &taps);
        let alpha = fuse_alpha(&host.fuse_weight);
        let a = &alpha[(MIXES - 1) * TAPS..MIXES * TAPS];
        let nw = &host.markov.dflare_norm;
        let (mut diff, mut total, mut worst) = (0usize, 0usize, 0f64);
        for round in 0..ROUNDS {
            for s in 0..SLOTS {
                r.d.reset_slot(s);
                let row = round * SLOTS + s;
                r.commit(&[CommitSeg { slot: s, pos0: 0, rows: 1, tap_row0: row }]);
                let f = &taps[row * TAP_ROW..(row + 1) * TAP_ROW];
                let m: Vec<f64> = (0..H).map(|c| (0..TAPS).fold(0.0f64, |acc, t| acc + a[t] as f64 * bf16(f[t * H + c]) as f64)).collect();
                let inv = 1.0 / (m.iter().map(|x| x * x).sum::<f64>() / H as f64 + 1e-6).sqrt();
                let want: Vec<u16> = m.iter().enumerate().map(|(c, x)| to_bf(((x * inv) * bf16(nw[c]) as f64) as f32)).collect();
                let got = r.d.kv.read_frnn(s, &r.st).unwrap();
                for (g, x) in got.iter().zip(&want) {
                    diff += (g != x) as usize;
                    worst = worst.max((bf16(*g) as f64 - bf16(*x) as f64).abs() / (bf16(*x) as f64).abs().max(1e-30));
                }
                total += H;
            }
        }
        eprintln!("norm rows at 2,304 (256 threads of 9 columns) vs the float64 reference: {diff} of {total} bf16 outputs differ (worst relative {worst:.2e})");
        assert_eq!(diff, 0, "{diff} of {total} norm outputs differ from the float64 reference");
    }

    #[test]
    fn mini_refuses_what_it_cannot_draft() {
        let _g = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let Some((host, w)) = world() else { return };
        let taps = synth_taps(40, 31);
        let tables = interleaved(2, 1);
        let mut r = Run::new(host, &w, PlaneFmt::Bf16, &tables, 2, 64, &taps);
        let refused = |e: Result<ProposeOut, DraftError>| matches!(e, Err(DraftError::Refused(_)));
        let t = Run::t(&w);
        // nothing committed
        let req = [ProposeReq { slot: 0, anchor: 1 }];
        assert!(refused(r.d.propose(&req, &t, &r.table, &TRACE, &r.st)));
        r.commit(&[CommitSeg { slot: 0, pos0: 0, rows: 40, tap_row0: 0 }]);
        // an anchor past the vocabulary, the same slot twice, a hole in a commit, too many requests
        assert!(refused(r.d.propose(&[ProposeReq { slot: 0, anchor: 201_024 }], &t, &r.table, &TRACE, &r.st)));
        assert!(refused(r.d.propose(&[req[0], req[0]], &t, &r.table, &TRACE, &r.st)));
        assert!(r.d.commit(&[CommitSeg { slot: 1, pos0: 5, rows: 1, tap_row0: 0 }], &r.taps, TAP_ROW, &r.table, &r.st).is_err());
        assert!(r.d.propose(&[req[0], ProposeReq { slot: 1, anchor: 1 }, req[0]], &t, &r.table, &TRACE, &r.st).is_err());
        assert!(r.d.propose(&req, &t, &r.table, &TRACE, &r.st).is_ok());
        // a short tap stride, and a host drafter of the wrong geometry
        assert!(r.d.commit(&[CommitSeg { slot: 0, pos0: 0, rows: 1, tap_row0: 0 }], &r.taps, TAP_ROW - 8, &r.table, &r.st).is_err());
        let mut bad = host.clone();
        bad.layers.pop();
        assert!(matches!(bad.check(), Err(DraftError::Refused(_))));
        eprintln!("the drafter refuses an empty context, an anchor past the vocabulary, a repeated slot, a hole, a short stride, a wrong geometry");
    }

    #[test]
    fn mini_int8_plane_tracks_the_bf16_plane() {
        let _g = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let Some((host, w)) = world() else { return };
        let taps = synth_taps(SYN, 51);
        let toks = synth_tokens(SYN + 1, 52);
        let lens = [5usize, 300, 700, 1100, 1300];
        let tables = interleaved(lens.len(), (SYN + BLOCK).div_ceil(PAGE_TOKENS));
        let segs: Vec<CommitSeg> =
            lens.iter().enumerate().map(|(s, &n)| CommitSeg { slot: s, pos0: 0, rows: n, tap_row0: 0 }).collect();
        let reqs: Vec<ProposeReq> = lens.iter().enumerate().map(|(s, &n)| ProposeReq { slot: s, anchor: toks[n] }).collect();
        let mut out = vec![];
        for plane in [PlaneFmt::Bf16, PlaneFmt::Int8] {
            let mut r = Run::new(host, &w, plane, &tables, lens.len(), SYN + BLOCK, &taps);
            r.commit(&segs);
            let free = r.propose(&w, &reqs, &TRACE);
            let kv: Vec<Vec<u16>> = lens
                .iter()
                .enumerate()
                .map(|(s, &n)| r.d.kv.read_position(GLOBAL_LAYER, s, n - 1, &r.tables[s], &r.st).unwrap())
                .collect();
            out.push((free, kv));
        }
        let (mut kv, mut hd) = (Err::default(), Err::default());
        let mut agree = 0;
        for i in 0..lens.len() {
            kv.add(&out[1].1[i], &out[0].1[i]);
            for (a, b) in out[1].0.trace.as_ref().unwrap()[i].hd.chunks(H).zip(out[0].0.trace.as_ref().unwrap()[i].hd.chunks(H)) {
                hd.add(a, b);
            }
            agree += (0..DRAFTS).filter(|&s| out[0].0.tokens[i][s] == out[1].0.tokens[i][s]).count();
        }
        eprintln!(
            "int8 vs bf16 plane, lengths {lens:?}: free drafts agree {agree}/{}; layer-1 K/V {kv}; hd {hd}",
            lens.len() * DRAFTS
        );
        assert!(kv.rel_l2() < 2e-2 && hd.rel_l2() < 5e-2, "the int8 plane is far from the bf16 plane: {kv} / {hd}");
    }

    #[test]
    fn mini_graph_replay_equals_eager() {
        let _g = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let Some((host, w)) = world() else { return };
        let taps = synth_taps(SYN, 61);
        let toks = synth_tokens(SYN + 1, 62);
        let lens = [40usize, 1024, 1300];
        let tables = interleaved(lens.len(), (SYN + BLOCK).div_ceil(PAGE_TOKENS));
        for plane in [PlaneFmt::Bf16, PlaneFmt::Int8] {
            for mask in [0, gb_cuda::inkling2::linear::PDL_DECODE_CHAIN | 3] {
                gb_cuda::exl3_linear::set_pdl_mask(mask).unwrap();
                let mut r = Run::new(host, &w, plane, &tables, lens.len(), SYN + BLOCK, &taps);
                let segs: Vec<CommitSeg> =
                    lens.iter().enumerate().map(|(s, &n)| CommitSeg { slot: s, pos0: 0, rows: n, tap_row0: 0 }).collect();
                r.commit(&segs);
                let reqs: Vec<ProposeReq> = lens.iter().enumerate().map(|(s, &n)| ProposeReq { slot: s, anchor: toks[n] }).collect();
                let forced: Vec<[u32; DRAFTS]> = (0..lens.len()).map(|i| std::array::from_fn(|j| toks[i * 9 + j])).collect();
                for use_force in [false, true] {
                    let f = use_force.then_some(&forced[..]);
                    let t = Run::t(&w);
                    // eager
                    let b = r.d.stage_proposal(&reqs, f, &t, &r.st).unwrap();
                    r.d.enqueue_proposal(b, &t, &r.table, use_force, &r.st).unwrap();
                    let eager = r.d.finish_proposal(b, use_force, &r.st).unwrap();
                    let eager_blocks: Vec<_> = (0..b).map(|i| r.d.last_block(i, &r.st).unwrap()).collect();
                    // graph: capture the launches, re-stage, replay
                    let g = {
                        let (d, table, st) = (&mut r.d, &r.table, &r.st);
                        Graph::capture(st, || d.enqueue_proposal(b, &t, table, use_force, st)).map_err(|_| "capture").unwrap()
                    };
                    r.d.stage_proposal(&reqs, f, &t, &r.st).unwrap();
                    g.launch(&r.st).unwrap();
                    let replay = r.d.finish_proposal(b, use_force, &r.st).unwrap();
                    assert_eq!(replay, eager, "pdl mask {mask}, forced {use_force}: drafts differ");
                    for (i, e) in eager_blocks.iter().enumerate() {
                        assert!(r.d.last_block(i, &r.st).unwrap() == *e, "pdl mask {mask}, forced {use_force}: request {i}: hd / Markov state differ");
                    }
                    // and the graph is replayable
                    r.d.stage_proposal(&reqs, f, &t, &r.st).unwrap();
                    g.launch(&r.st).unwrap();
                    assert_eq!(r.d.finish_proposal(b, use_force, &r.st).unwrap(), eager, "second replay");
                }
                eprintln!("{plane:?}, pdl mask {mask}: graph replay == eager (free and forced; drafts, hd, Markov state)");
            }
        }
        gb_cuda::exl3_linear::set_pdl_mask(0).unwrap();
    }

    /// A proposal for 0 or for more requests than the scratch was sized for is refused by the graph-capture entry too (its scratch is
    /// `max_reqs * 8` rows: a larger batch would write past it).
    #[test]
    fn mini_enqueue_proposal_refuses_a_batch_the_scratch_cannot_hold() {
        let _g = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let Some((host, w)) = world() else { return };
        let taps = synth_taps(64, 41);
        let tables = interleaved(5, 1);
        let mut r = Run::new(host, &w, PlaneFmt::Bf16, &tables, 4, 64, &taps);
        let t = Run::t(&w);
        for b in [0usize, 5, 9] {
            let e = r.d.enqueue_proposal(b, &t, &r.table, false, &r.st);
            assert!(matches!(e, Err(DraftError::Refused(_))), "a proposal of {b} requests with max_reqs 4 was accepted: {e:?}");
        }
        gb_cuda::rt::device_sync().unwrap();
    }

    /// Contexts past the one-group range of the global layer: p = 4,095, 4,096, 4,097 and 5,000 (the global layer reads its context in groups of
    /// 4,096 keys: a second group from p = 4,097 and a merge over 3 or more partials with the block), four requests in ONE launch (the
    /// rank's `max_reqs`). Every request alone, in a reversed batch and repeated equals the batch (drafts and traces), on both planes, and the
    /// int8 plane's drafts track the bf16 plane's.
    #[test]
    fn mini_contexts_past_one_group_and_a_full_launch_are_row_invariant() {
        let _g = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let Some((host, w)) = world() else { return };
        let lens = [4095usize, 4096, 4097, 5000];
        let n = 5000;
        assert!(mini_attn_parts(false, 4097) >= 3, "the global layer at 4,097 merges 3 or more partials: {}", mini_attn_parts(false, 4097));
        assert!(mini_attn_parts(false, 4096) < mini_attn_parts(false, 4097), "4,097 is where the next tile starts");
        for local in [false, true] {
            for p in [0usize, 1, 255, 256, 257, 1024, 1025, 4095, 4097, 8192, 16385, 16640, 32769, 100_000, 1_048_576] {
                assert_eq!(mini_attn_parts_device(local, p), mini_attn_parts(local, p), "local {local} p {p}");
            }
        }
        let taps = synth_taps(n, 81);
        let toks = synth_tokens(n + 1, 82);
        let tables = interleaved(lens.len(), (n + BLOCK).div_ceil(PAGE_TOKENS));
        let mut drafts = vec![];
        for plane in [PlaneFmt::Bf16, PlaneFmt::Int8] {
            let mut r = Run::new(host, &w, plane, &tables, lens.len(), n + BLOCK, &taps);
            let segs: Vec<CommitSeg> =
                lens.iter().enumerate().map(|(s, &l)| CommitSeg { slot: s, pos0: 0, rows: l, tap_row0: 0 }).collect();
            r.commit(&segs);
            let reqs: Vec<ProposeReq> = lens.iter().enumerate().map(|(s, &l)| ProposeReq { slot: s, anchor: toks[l] }).collect();
            let one = |r: &mut Run, q: &[ProposeReq]| {
                let o = r.propose(&w, q, &TRACE);
                (o.tokens, o.trace.unwrap())
            };
            let all = one(&mut r, &reqs);
            assert_sane(&format!("{plane:?} full launch"), &all.0, &all.1);
            let rev: Vec<ProposeReq> = reqs.iter().rev().copied().collect();
            let rev = one(&mut r, &rev);
            same(&format!("{plane:?} repeat"), &all, &one(&mut r, &reqs));
            for (i, q) in reqs.iter().enumerate() {
                let alone = one(&mut r, std::slice::from_ref(q));
                same(&format!("{plane:?} length {} alone", lens[i]), &(vec![all.0[i]], vec![all.1[i].clone()]), &alone);
                let j = lens.len() - 1 - i;
                same(&format!("{plane:?} length {} reversed", lens[i]), &(vec![all.0[i]], vec![all.1[i].clone()]), &(vec![rev.0[j]], vec![rev.1[j].clone()]));
            }
            eprintln!("{plane:?}: lengths {lens:?} in one launch: alone == reversed == repeated == batch; drafts {:?}", all.0);
            drafts.push(all.0);
        }
        let agree = (0..lens.len()).map(|i| (0..DRAFTS).filter(|&j| drafts[0][i][j] == drafts[1][i][j]).count()).sum::<usize>();
        eprintln!("int8 vs bf16 plane at long contexts: {agree} of {} drafts agree", lens.len() * DRAFTS);
    }

    /// A replayed proposal graph follows the positions it is re-staged with: slots whose contexts grew by 3 rows after the capture give the
    /// drafts an eager proposal at the new positions gives (and not the captured positions' drafts: those differ).
    #[test]
    fn mini_graph_replay_follows_restaged_positions() {
        let _g = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let Some((host, w)) = world() else { return };
        let taps = synth_taps(SYN, 91);
        let toks = synth_tokens(SYN + 1, 92);
        let lens = [40usize, 700, 1024, 1290];
        let tables = interleaved(lens.len(), (SYN + BLOCK).div_ceil(PAGE_TOKENS));
        for plane in [PlaneFmt::Bf16, PlaneFmt::Int8] {
            let mut r = Run::new(host, &w, plane, &tables, lens.len(), SYN + BLOCK, &taps);
            let segs: Vec<CommitSeg> =
                lens.iter().enumerate().map(|(s, &n)| CommitSeg { slot: s, pos0: 0, rows: n, tap_row0: 0 }).collect();
            r.commit(&segs);
            let t = Run::t(&w);
            let propose = |r: &mut Run, lens: &[usize]| -> (usize, Vec<ProposeReq>) {
                let reqs: Vec<ProposeReq> = lens.iter().enumerate().map(|(s, &n)| ProposeReq { slot: s, anchor: toks[n] }).collect();
                let b = r.d.stage_proposal(&reqs, None, &t, &r.st).unwrap();
                (b, reqs)
            };
            let (b, _) = propose(&mut r, &lens);
            let g = {
                let (d, table, st) = (&mut r.d, &r.table, &r.st);
                Graph::capture(st, || d.enqueue_proposal(b, &t, table, false, st)).map_err(|_| "capture").unwrap()
            };
            g.launch(&r.st).unwrap();
            let before = r.d.finish_proposal(b, false, &r.st).unwrap();
            // every slot grows by 3 rows: new positions, the same shapes
            let grown: Vec<usize> = lens.iter().map(|n| n + 3).collect();
            let more: Vec<CommitSeg> = lens.iter().enumerate().map(|(s, &n)| CommitSeg { slot: s, pos0: n, rows: 3, tap_row0: n }).collect();
            r.commit(&more);
            let (b2, _) = propose(&mut r, &grown);
            r.d.enqueue_proposal(b2, &t, &r.table, false, &r.st).unwrap();
            let eager = r.d.finish_proposal(b2, false, &r.st).unwrap();
            propose(&mut r, &grown);
            g.launch(&r.st).unwrap();
            let replay = r.d.finish_proposal(b2, false, &r.st).unwrap();
            assert_eq!(replay, eager, "{plane:?}: the replay at the new positions differs from the eager proposal there");
            assert_ne!(eager, before, "{plane:?}: the grown contexts draft the same as the captured ones (the test pins no position)");
            eprintln!("{plane:?}: a graph captured at {lens:?} replays at {grown:?} as the eager proposal does");
        }
    }

    /// A million positions: the global layer's 4,096 tiles in 32 partials of 128 tiles plus the block (`max_parts` 33), one slot filled by 256
    /// commits of 4,096 rows over one reused feature buffer. The proposal is deterministic, sane, and its partial count is the host twin's.
    #[test]
    fn mini_a_million_positions_use_33_partials() {
        let _g = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let Some((host, w)) = world() else { return };
        const CTX: usize = 1_048_576;
        assert_eq!(mini_attn_parts(false, CTX), 33, "the host twin's partial count at a million positions");
        assert_eq!(mini_attn_parts_device(false, CTX), 33, "the kernel's own count");
        let taps = synth_taps(4096, 101);
        let toks = synth_tokens(64, 102);
        let tables = interleaved(1, (CTX + BLOCK).div_ceil(PAGE_TOKENS));
        let mut r = Run::new(host, &w, PlaneFmt::Int8, &tables, 1, CTX + BLOCK, &taps);
        let t0 = std::time::Instant::now();
        for c in 0..CTX / 4096 {
            r.commit(&[CommitSeg { slot: 0, pos0: c * 4096, rows: 4096, tap_row0: 0 }]);
        }
        eprintln!("a million positions committed in {:.1} s", t0.elapsed().as_secs_f64());
        let req = [ProposeReq { slot: 0, anchor: toks[0] }];
        let a = r.propose(&w, &req, &TRACE);
        let b = r.propose(&w, &req, &TRACE);
        assert_sane("a million positions", &a.tokens, a.trace.as_ref().unwrap());
        same("a million positions, twice", &(a.tokens.clone(), a.trace.clone().unwrap()), &(b.tokens, b.trace.unwrap()));
        eprintln!("a million positions: drafts {:?}", a.tokens[0]);
    }

    /// Golden hashes of one run on the pinned pack (`testdata/gpu/golden_inkling2_loop_dspark.txt`; `REXL3_GOLDEN_OUT=FILE` writes them
    /// instead): the drafts, the block rows, the Markov state and latent, the logits and the global layer's K/V at 1,299, on both planes.
    #[test]
    fn mini_golden_hashes() {
        let _g = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let Some((host, w)) = world() else { return };
        let taps = synth_taps(SYN, 31);
        let toks = synth_tokens(SYN + 1, 32);
        let lens = [1usize, 64, 1024, 1300];
        let tables = interleaved(lens.len(), (SYN + BLOCK).div_ceil(PAGE_TOKENS));
        let mut text = String::new();
        for (plane, tag) in [(PlaneFmt::Bf16, ""), (PlaneFmt::Int8, "int8 ")] {
            let mut r = Run::new(host, &w, plane, &tables, lens.len(), SYN + BLOCK, &taps);
            let segs: Vec<CommitSeg> =
                lens.iter().enumerate().map(|(s, &n)| CommitSeg { slot: s, pos0: 0, rows: n, tap_row0: 0 }).collect();
            r.commit(&segs);
            let reqs: Vec<ProposeReq> = lens.iter().enumerate().map(|(s, &n)| ProposeReq { slot: s, anchor: toks[n] }).collect();
            let o = r.propose(&w, &reqs, &TRACE);
            let trace = o.trace.unwrap();
            let kv: Vec<u16> = (0..LAYERS).flat_map(|l| r.d.kv.read_position(l, 3, 1299, &r.tables[3], &r.st).unwrap()).collect();
            let hd: Vec<u16> = trace.iter().flat_map(|t| t.hd.iter().copied()).collect();
            let lg: Vec<f32> = trace.iter().flat_map(|t| t.logits.iter().copied()).collect();
            let st: Vec<u16> = trace.iter().flat_map(|t| t.state.iter().chain(&t.latent).copied()).collect();
            text += &format!(
                "{tag}lengths {lens:?} drafts {:016x} hd {:016x} markov {:016x} logits {:016x} kv@1299 {:016x}\n",
                fnv(bytes(&o.tokens)),
                fnv(bytes(&hd)),
                fnv(bytes(&st)),
                fnv(bytes(&lg)),
                fnv(bytes(&kv))
            );
        }
        let path = crate::common::repo_root().join("testdata/gpu/golden_inkling2_loop_dspark.txt");
        if let Ok(dst) = std::env::var("REXL3_GOLDEN_OUT") {
            std::fs::write(&dst, &text).unwrap();
            eprintln!("wrote {dst}:\n{text}");
            return;
        }
        let want = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        assert_eq!(text, want, "golden hashes differ from {}", path.display());
        eprintln!("golden hashes equal {}", path.display());
    }

    #[test]
    fn mini_propose_timing() {
        let _g = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let Some((host, w)) = world() else { return };
        let taps = synth_taps(SYN, 41);
        let toks = synth_tokens(SYN + 1, 42);
        let tables = interleaved(1, (SYN + BLOCK).div_ceil(PAGE_TOKENS));
        let t0 = std::time::Instant::now();
        let mut r = Run::new(host, &w, PlaneFmt::Int8, &tables, 1, SYN + BLOCK, &taps);
        let upload_s = t0.elapsed().as_secs_f64();
        eprintln!(
            "weights on the device {} bytes (the fold's fold_w + fold_b {} of them); state and scratch {} bytes; upload with the fold {upload_s:.2} s",
            r.d.w.bytes(),
            VOCAB_COLS * (MARKOV_RANK + 1) * 2,
            r.d.bytes()
        );
        r.commit(&[CommitSeg { slot: 0, pos0: 0, rows: SYN, tap_row0: 0 }]);
        let req = [ProposeReq { slot: 0, anchor: toks[SYN] }];
        let t = Run::t(&w);
        let b = r.d.stage_proposal(&req, None, &t, &r.st).unwrap();
        let g = {
            r.d.enqueue_proposal(b, &t, &r.table, false, &r.st).unwrap();
            let (d, table, st) = (&mut r.d, &r.table, &r.st);
            Graph::capture(st, || d.enqueue_proposal(b, &t, table, false, st)).map_err(|_| "capture").unwrap()
        };
        r.st.sync().unwrap();
        let ms = |f: &mut dyn FnMut()| {
            f();
            let t0 = std::time::Instant::now();
            for _ in 0..20 {
                f();
            }
            t0.elapsed().as_secs_f64() * 1000.0 / 20.0
        };
        let eager = ms(&mut || {
            r.d.enqueue_proposal(b, &t, &r.table, false, &r.st).unwrap();
            r.st.sync().unwrap();
        });
        let graph = ms(&mut || {
            g.launch(&r.st).unwrap();
            r.st.sync().unwrap();
        });
        let commit8 = {
            let segs = [CommitSeg { slot: 0, pos0: SYN - 8, rows: 8, tap_row0: SYN - 8 }];
            ms(&mut || r.commit(&segs))
        };
        eprintln!("timing at {SYN} positions, one request, int8 plane: propose {eager:.2} ms eager, {graph:.2} ms as a graph; commit of 8 rows {commit8:.2} ms");
        assert!(eager.is_finite() && graph.is_finite() && commit8.is_finite());
    }

    // ------------------------------------------------------------------------------------------------ Markov head variant (c): no fold

    fn median(v: &mut [f64]) -> f64 {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        (v[(v.len() - 1) / 2] + v[v.len() / 2]) / 2.0
    }

    fn assert_sane(name: &str, tokens: &[[u32; DRAFTS]], trace: &[Trace]) {
        for t in tokens.iter().flatten() {
            assert!((*t as usize) < VOCAB_VALID, "{name}: pick {t} is not a valid id");
        }
        for tr in trace {
            assert!(tr.logits.iter().all(|x| !x.is_nan()), "{name}: NaN logit");
            assert!(tr.latent.iter().chain(&tr.state).chain(&tr.hd).all(|&x| bf16(x).is_finite()), "{name}: non-finite state");
        }
    }

    #[test]
    fn mini_markov_variant_c_is_deterministic_and_graph_safe() {
        let _g = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let Some((host, w)) = world() else { return };
        let taps = synth_taps(SYN, 71);
        let toks = synth_tokens(SYN + 1, 72);
        let lens = [40usize, 1024, 1300];
        let tables = interleaved(lens.len(), (SYN + BLOCK).div_ceil(PAGE_TOKENS));
        for plane in [PlaneFmt::Bf16, PlaneFmt::Int8] {
            for mask in [0, gb_cuda::inkling2::linear::PDL_DECODE_CHAIN | 3] {
                gb_cuda::exl3_linear::set_pdl_mask(mask).unwrap();
                let mut r = Run::new(host, &w, plane, &tables, lens.len(), SYN + BLOCK, &taps);
                assert_eq!(r.d.markov_variant(), MarkovVariant::Folded);
                r.d.set_markov_variant(MarkovVariant::Unfolded, &r.st).unwrap();
                assert_eq!(r.d.markov_variant(), MarkovVariant::Unfolded);
                let o = r.d.options();
                assert_eq!(r.d.bytes(), planned_bytes_for(&r.d.w, &o, MarkovVariant::Unfolded), "variant c: allocated != planned");
                let segs: Vec<CommitSeg> =
                    lens.iter().enumerate().map(|(s, &n)| CommitSeg { slot: s, pos0: 0, rows: n, tap_row0: 0 }).collect();
                r.commit(&segs);
                let reqs: Vec<ProposeReq> = lens.iter().enumerate().map(|(s, &n)| ProposeReq { slot: s, anchor: toks[n] }).collect();
                let forced: Vec<[u32; DRAFTS]> = (0..lens.len()).map(|i| std::array::from_fn(|j| toks[i * 9 + j])).collect();
                for use_force in [false, true] {
                    let f = use_force.then_some(&forced[..]);
                    let opts = ProposeOpts { force: f, trace: true };
                    // the same proposal twice
                    let p1 = r.propose(&w, &reqs, &opts);
                    let p2 = r.propose(&w, &reqs, &opts);
                    assert_eq!(p1.tokens, p2.tokens, "{plane:?} mask {mask} forced {use_force}: proposals differ");
                    assert!(p1.trace == p2.trace, "{plane:?} mask {mask} forced {use_force}: traces differ");
                    assert_sane("variant c", &p1.tokens, p1.trace.as_ref().unwrap());
                    let t = Run::t(&w);
                    // eager
                    let b = r.d.stage_proposal(&reqs, f, &t, &r.st).unwrap();
                    r.d.enqueue_proposal(b, &t, &r.table, use_force, &r.st).unwrap();
                    let eager = r.d.finish_proposal(b, use_force, &r.st).unwrap();
                    let eager_blocks: Vec<_> = (0..b).map(|i| r.d.last_block(i, &r.st).unwrap()).collect();
                    if !use_force {
                        assert_eq!(eager, p1.tokens, "propose and eager enqueue differ");
                    }
                    // graph: capture, re-stage, replay twice
                    let g = {
                        let (d, table, st) = (&mut r.d, &r.table, &r.st);
                        Graph::capture(st, || d.enqueue_proposal(b, &t, table, use_force, st)).map_err(|_| "capture").unwrap()
                    };
                    r.d.stage_proposal(&reqs, f, &t, &r.st).unwrap();
                    g.launch(&r.st).unwrap();
                    let replay = r.d.finish_proposal(b, use_force, &r.st).unwrap();
                    assert_eq!(replay, eager, "{plane:?} mask {mask} forced {use_force}: graph drafts differ");
                    for (i, e) in eager_blocks.iter().enumerate() {
                        assert!(r.d.last_block(i, &r.st).unwrap() == *e, "{plane:?} mask {mask} forced {use_force}: request {i}: hd / Markov state differ");
                    }
                    r.d.stage_proposal(&reqs, f, &t, &r.st).unwrap();
                    g.launch(&r.st).unwrap();
                    assert_eq!(r.d.finish_proposal(b, use_force, &r.st).unwrap(), eager, "second replay");
                }
                // back to the fold: the allocation is the default's again
                r.d.set_markov_variant(MarkovVariant::Folded, &r.st).unwrap();
                assert_eq!(r.d.bytes(), planned_bytes(&r.d.w, &o), "folded again: allocated != planned");
                eprintln!("MARKOV_VARIANT_GRAPH {plane:?} pdl mask {mask}: variant c twice equal, graph replay == eager (free and forced)");
            }
        }
        gb_cuda::exl3_linear::set_pdl_mask(0).unwrap();
    }

    /// One variant's run over `anchors` of one sequence: the free proposals, the teacher-forced traces (forced to `forced`, or to the variant's
    /// own free drafts) and the picks.
    struct MarkovPass {
        free: Vec<[u32; DRAFTS]>,
        forced_in: Vec<[u32; DRAFTS]>,
        forced_trace: Vec<Trace>,
    }

    fn markov_pass(
        host: &MiniHostDrafter,
        w: &World,
        variant: MarkovVariant,
        feats: &[u16],
        toks: &[u32],
        anchors: &[usize],
        forced: Option<&[[u32; DRAFTS]]>,
    ) -> MarkovPass {
        let max_ctx = feats.len() / TAP_ROW + BLOCK;
        let tables = interleaved(1, max_ctx.div_ceil(PAGE_TOKENS));
        let mut r = Run::new(host, w, PlaneFmt::Bf16, &tables, 1, max_ctx, feats);
        r.d.set_markov_variant(variant, &r.st).unwrap();
        let mut out = MarkovPass { free: vec![], forced_in: vec![], forced_trace: vec![] };
        let mut done = 0;
        for (i, &p) in anchors.iter().enumerate() {
            if p > done {
                r.commit(&[CommitSeg { slot: 0, pos0: done, rows: p - done, tap_row0: done }]);
                done = p;
            }
            let req = [ProposeReq { slot: 0, anchor: toks[p] }];
            let free = r.propose(w, &req, &TRACE);
            assert_sane(&format!("{variant:?} free"), &free.tokens, free.trace.as_ref().unwrap());
            let f = [forced.map_or(free.tokens[0], |f| f[i])];
            let fo = r.propose(w, &req, &ProposeOpts { force: Some(&f), trace: true });
            assert_sane(&format!("{variant:?} forced"), &fo.tokens, fo.trace.as_ref().unwrap());
            out.free.push(free.tokens[0]);
            out.forced_in.push(f[0]);
            out.forced_trace.push(fo.trace.unwrap().remove(0));
        }
        out
    }

    #[test]
    fn mini_markov_variant_c_agrees_with_a() {
        let _g = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let Some((host, w)) = world() else { return };
        // the real-feature case when the oracle planes are present (its first non-`long` case, else `long`), else synthetic features
        let (label, feats, toks, anchors, forced): (String, Vec<u16>, Vec<u32>, Vec<usize>, Option<Vec<[u32; DRAFTS]>>) = match oracle_dir() {
            Some(dir) => {
                let mut names: Vec<String> = std::fs::read_dir(&dir)
                    .unwrap()
                    .filter_map(|e| e.ok()?.file_name().to_str()?.strip_suffix("_meta.json").map(String::from))
                    .collect();
                names.sort_by_key(|n| (n == "long", n.clone()));
                match names.first() {
                    Some(name) => {
                        let c = load_case(&dir, name);
                        let toks = c.tokens.iter().map(|&t| t as u32).collect();
                        (format!("oracle case {name}"), c.feats, toks, c.anchors, Some(c.drafts))
                    }
                    None => panic!("no oracle case found in {}", dir.display()),
                }
            }
            None => (
                "synthetic features".to_string(),
                synth_taps(SYN, 81),
                synth_tokens(SYN + 1, 82),
                vec![5, 40, 300, 700, 1024, 1100, 1300],
                None,
            ),
        };
        let a = markov_pass(host, &w, MarkovVariant::Folded, &feats, &toks, &anchors, forced.as_deref());
        let c = markov_pass(host, &w, MarkovVariant::Unfolded, &feats, &toks, &anchors, Some(&a.forced_in));
        assert_eq!(a.forced_in, c.forced_in);
        let n = anchors.len();
        let eq_free: Vec<usize> = (0..DRAFTS).map(|s| (0..n).filter(|&i| a.free[i][s] == c.free[i][s]).count()).collect();
        // the teacher-forced picks (the argmax of each step's logits given the same previous drafts)
        let pick = |t: &Trace, s: usize| -> usize {
            let l = &t.logits[s * VOCAB_COLS..(s + 1) * VOCAB_COLS];
            (0..VOCAB_VALID).max_by(|&x, &y| l[x].partial_cmp(&l[y]).unwrap().then(y.cmp(&x))).unwrap()
        };
        let eq_forced: Vec<usize> =
            (0..DRAFTS).map(|s| (0..n).filter(|&i| pick(&a.forced_trace[i], s) == pick(&c.forced_trace[i], s)).count()).collect();
        let (mut max_d, mut sum_d, mut cnt) = (0f32, 0f64, 0usize);
        let mut per_step = [0f32; DRAFTS];
        for i in 0..n {
            for s in 0..DRAFTS {
                let la = &a.forced_trace[i].logits[s * VOCAB_COLS..(s + 1) * VOCAB_COLS];
                let lc = &c.forced_trace[i].logits[s * VOCAB_COLS..(s + 1) * VOCAB_COLS];
                for v in 0..VOCAB_COLS {
                    if v < VOCAB_VALID {
                        let d = (la[v] - lc[v]).abs();
                        assert!(!d.is_nan(), "NaN difference at anchor {i} step {} column {v}", s + 1);
                        max_d = max_d.max(d);
                        per_step[s] = per_step[s].max(d);
                        sum_d += d as f64;
                        cnt += 1;
                    } else {
                        assert_eq!((la[v], lc[v]), (f32::NEG_INFINITY, f32::NEG_INFINITY), "padding column {v} not -inf");
                    }
                }
            }
        }
        eprintln!("MARKOV_VARIANT_AGREE {label}, {n} anchors {anchors:?}");
        eprintln!("MARKOV_VARIANT_AGREE free drafts equal (a vs c) at positions 1..7 of {n}: {eq_free:?}");
        eprintln!("MARKOV_VARIANT_AGREE teacher-forced argmax equal (a vs c) at positions 1..7 of {n}: {eq_forced:?}");
        eprintln!(
            "MARKOV_VARIANT_AGREE teacher-forced logits max |a - c| {max_d} (per step {per_step:?}), mean {:.3e}",
            sum_d / cnt.max(1) as f64
        );
        if let Some(d) = &forced {
            let eq = |p: &MarkovPass| -> Vec<usize> { (0..DRAFTS).map(|s| (0..n).filter(|&i| p.free[i][s] == d[i][s]).count()).collect() };
            eprintln!("MARKOV_VARIANT_AGREE free drafts equal to the oracle's at positions 1..7: a {:?}, c {:?}", eq(&a), eq(&c));
        }
    }

    #[test]
    fn mini_markov_variant_c_timing() {
        let _g = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let Some((host, w)) = world() else { return };
        let taps = synth_taps(SYN, 91);
        let toks = synth_tokens(SYN + 1, 92);
        let tables = interleaved(4, (SYN + BLOCK).div_ceil(PAGE_TOKENS));
        let mut r = Run::new(host, &w, PlaneFmt::Int8, &tables, 4, SYN + BLOCK, &taps);
        let segs: Vec<CommitSeg> = (0..4).map(|s| CommitSeg { slot: s, pos0: 0, rows: SYN, tap_row0: 0 }).collect();
        r.commit(&segs);
        let t = Run::t(&w);
        for b in [1usize, 4] {
            let reqs: Vec<ProposeReq> = (0..b).map(|s| ProposeReq { slot: s, anchor: toks[SYN - s] }).collect();
            let opts = ProposeOpts { force: None, trace: false };
            let mut med = [0f64; 2];
            for (k, v) in [MarkovVariant::Folded, MarkovVariant::Unfolded].into_iter().enumerate() {
                r.d.set_markov_variant(v, &r.st).unwrap();
                for _ in 0..3 {
                    r.d.propose(&reqs, &t, &r.table, &opts, &r.st).unwrap();
                }
                let mut ms: Vec<f64> = (0..20)
                    .map(|_| {
                        let t0 = std::time::Instant::now();
                        r.d.propose(&reqs, &t, &r.table, &opts, &r.st).unwrap();
                        t0.elapsed().as_secs_f64() * 1000.0
                    })
                    .collect();
                med[k] = median(&mut ms);
            }
            eprintln!(
                "MARKOV_VARIANT_TIMING b={b} at {SYN} positions (int8 plane, median of 20 propose calls): a {:.3} ms, c {:.3} ms, c - a {:.3} ms per round",
                med[0],
                med[1],
                med[1] - med[0]
            );
            assert!(med[0].is_finite() && med[1].is_finite());
        }
    }

    // ------------------------------------------------------------------------------------------------ DraftSlim

    fn first_max(l: &[f32]) -> usize {
        let mut b = 0;
        for (i, &x) in l.iter().enumerate() {
            if x > l[b] {
                b = i;
            }
        }
        b
    }

    /// DraftSlim against the full head on the real-feature cases of `REXL3_INKLING2_LOOP_DSPARK_ORACLE`: every `SLIM_STRIDE`th anchor (default 1)
    /// from position 16, the drafts DraftSlim picks, step by step, against the first maximum of the full logits of the same run (the trace
    /// still computes them), and the 7-token draft against a second run with DraftSlim off. Prints the counts (`SLIM_AGREE`).
    #[test]
    fn slim_picks_the_full_heads_winner() {
        let _g = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let (Some((host, w)), Some(dir)) = (world(), oracle_dir()) else {
            eprintln!("REXL3_INKLING2_LOOP_DIR / REXL3_INKLING2_LOOP_DSPARK_ORACLE unset: not run");
            return;
        };
        let stride: usize = std::env::var("SLIM_STRIDE").ok().and_then(|s| s.parse().ok()).unwrap_or(1);
        let mut names: Vec<String> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok()?.file_name().to_str()?.strip_suffix("_meta.json").map(String::from))
            .collect();
        names.sort();
        let (mut anchors, mut steps, mut step_miss, mut seq_diff, mut slim_vs_full_step) = (0usize, 0usize, 0usize, 0usize, 0usize);
        for name in names.iter().filter(|n| n.starts_with("real_")) {
            let c = load_case(&dir, name);
            if c.n < 40 {
                continue;
            }
            let max_ctx = c.n + BLOCK;
            let tables = interleaved(1, max_ctx.div_ceil(PAGE_TOKENS));
            let mut r = Run::new(host, &w, PlaneFmt::Int8, &tables, 1, max_ctx, &c.feats);
            assert!(r.d.slim(), "DraftSlim is not on (REXL3_INKLING2_LOOP_DRAFT_SLIM=0?)");
            let (mut done, mut case_anchors, mut case_miss) = (0, 0usize, 0usize);
            for p in (16..c.n - 1).step_by(stride) {
                if p > done {
                    r.commit(&[CommitSeg { slot: 0, pos0: done, rows: p - done, tap_row0: done }]);
                    done = p;
                }
                let req = [ProposeReq { slot: 0, anchor: c.tokens[p] as u32 }];
                let slim = r.propose(&w, &req, &TRACE);
                let tr = &slim.trace.as_ref().unwrap()[0];
                for s in 0..DRAFTS {
                    let want = first_max(&tr.logits[s * VOCAB_COLS..(s + 1) * VOCAB_COLS]) as u32;
                    steps += 1;
                    if want != slim.tokens[0][s] {
                        step_miss += 1;
                        case_miss += 1;
                    }
                }
                r.d.set_slim(false).unwrap();
                let full = r.propose(&w, &req, &ProposeOpts { force: None, trace: false });
                r.d.set_slim(true).unwrap();
                if full.tokens[0] != slim.tokens[0] {
                    seq_diff += 1;
                    slim_vs_full_step += (0..DRAFTS).filter(|&s| full.tokens[0][s] != slim.tokens[0][s]).count();
                }
                anchors += 1;
                case_anchors += 1;
            }
            eprintln!("SLIM_AGREE {name}: {case_anchors} anchors, {case_miss} steps where the pick is not the full argmax");
        }
        eprintln!(
            "SLIM_AGREE real cases (stride {stride}): {anchors} anchors, {steps} steps; steps whose pick is not the full argmax {step_miss}; drafts that differ \
             from DraftSlim off {seq_diff} ({slim_vs_full_step} tokens)"
        );
        assert!(anchors > 0);
        assert!(step_miss * 500 <= steps, "DraftSlim missed the full argmax at {step_miss} of {steps} steps");
    }

    /// Proposal time with DraftSlim off and on at 1, 2 and 4 requests (median of 20 `propose` calls, synthetic features, int8 plane) at
    /// `SLIM_CTX` positions (default 4,096).
    #[test]
    fn slim_proposal_timing() {
        let _g = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let Some((host, w)) = world() else { return };
        let ctx: usize = std::env::var("SLIM_CTX").ok().and_then(|s| s.parse().ok()).unwrap_or(4096);
        let taps = synth_taps(ctx, 91);
        let toks = synth_tokens(ctx + 1, 92);
        let tables = interleaved(4, (ctx + BLOCK).div_ceil(PAGE_TOKENS));
        let mut r = Run::new(host, &w, PlaneFmt::Int8, &tables, 4, ctx + BLOCK, &taps);
        let segs: Vec<CommitSeg> = (0..4).map(|s| CommitSeg { slot: s, pos0: 0, rows: ctx, tap_row0: 0 }).collect();
        r.commit(&segs);
        let t = Run::t(&w);
        let opts = ProposeOpts { force: None, trace: false };
        for b in [1usize, 2, 4] {
            let reqs: Vec<ProposeReq> = (0..b).map(|s| ProposeReq { slot: s, anchor: toks[ctx - s] }).collect();
            let mut med = [0f64; 2];
            for (k, on) in [false, true].into_iter().enumerate() {
                r.d.set_slim(on).unwrap();
                for _ in 0..3 {
                    r.d.propose(&reqs, &t, &r.table, &opts, &r.st).unwrap();
                }
                let mut ms: Vec<f64> = (0..20)
                    .map(|_| {
                        let t0 = std::time::Instant::now();
                        r.d.propose(&reqs, &t, &r.table, &opts, &r.st).unwrap();
                        t0.elapsed().as_secs_f64() * 1000.0
                    })
                    .collect();
                ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
                med[k] = ms[ms.len() / 2];
            }
            eprintln!("SLIM_TIMING ctx {ctx} b={b}: DraftSlim off {:.3} ms, on {:.3} ms, saved {:.3} ms", med[0], med[1], med[0] - med[1]);
        }
    }

    // unused-import guards for names only some cfgs touch
    #[allow(dead_code)]
    fn _names(_: &[u8]) {
        let _ = (bytes::<u8>, fnv, bf16 as fn(u16) -> f32);
    }
}
