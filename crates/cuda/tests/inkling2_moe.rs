//! Inkling 2's routed experts (`gb_cuda::inkling2::moe`): the softcapped activation epilogue on REXL3's grouped EXL3 MoE kernels, the
//! E mod 4 ownership and the bf16 rank partial with the routing weight after the down projection.
//!
//! - against the float64 reference (`gb_exl3::forward` per expert + `inkling2::reference`): synthetic mcg layers, and with
//!   `REXL3_INKLING2_DIR` (the pack, or rank 3's share) layers 0 and 47 of the real pack on the real router; with
//!   `REXL3_INKLING2_ORACLE` also against the oracle's own rank-3 partial;
//! - decode == prefill bit for bit at every row count and routing; a row alone == in a batch; graph == eager;
//! - the four E mod 4 rank banks' partials, summed in rank order in fp32, are the TP4 result; a rank bank equals a masked whole bank;
//! - golden hashes (`testdata/gpu/golden_inkling2_moe.txt`; `REXL3_GOLDEN_OUT=FILE` rewrites them).
//!
//! ```text
//! cargo test --release -p gb-cuda --test inkling2_moe -- --test-threads=1
//! REXL3_INKLING2_DIR=... cargo test --release -p gb-cuda --test inkling2_moe -- --ignored --nocapture bench_   # timings
//! ```
#![cfg(not(gb_no_cuda))]
#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]
mod common;
mod inkling2_support;

use common::exl3_synth::synth_group;
use common::*;
use gb_cuda::graph::Graph;
use gb_cuda::inkling2::moe::{dims, ownership, SoftcapAct};
use gb_cuda::inkling2::reference as rf;
use gb_cuda::inkling2::router::Router;
use gb_cuda::inkling2::{EXPERTS, GATE_CAP, HIDDEN, ROUTE_SCALE, TOPK, UP_CAP};
use gb_cuda::moe::{EventTimer, MoeDims, MoeExperts, MoeScratch};
use gb_cuda::moe_owned::{ExpertOwnership, OwnScratch};
use gb_cuda::moe_prefill::PrefillScratch;
use gb_cuda::num::{bf16_to_f32, f32_to_bf16};
use gb_cuda::{device_available, DevBuf, Stream};
use gb_exl3::checkpoint::LoadedGroup;
use gb_exl3::Codebook;
use inkling2_support as pk;

/// `REXL3_REQUIRE_GPU=1`: a missing device or pack fails the test instead of letting it pass by not running (set by every gate run).
#[allow(dead_code)]
fn not_run(why: &str) {
    if std::env::var("REXL3_REQUIRE_GPU").as_deref() == Ok("1") {
        panic!("REXL3_REQUIRE_GPU=1 and {why}");
    }
    eprintln!("{why}: not run");
}

macro_rules! gpu {
    () => {
        if !device_available() {
            not_run("no CUDA device");
            return;
        }
    };
}

fn normal(r: &mut Rng) -> f64 {
    let (a, b) = ((r.next_u64() >> 11) as f64 / (1u64 << 53) as f64, (r.next_u64() >> 11) as f64 / (1u64 << 53) as f64);
    (-2.0 * a.max(1e-300).ln()).sqrt() * (2.0 * std::f64::consts::PI * b).cos()
}

fn rand_bf16(r: &mut Rng, n: usize, scale: f64) -> Vec<f64> {
    (0..n).map(|_| rf::bf16(scale * normal(r))).collect()
}

fn up_bf16(v: &[f64]) -> DevBuf {
    DevBuf::from_slice(&v.iter().map(|&x| f32_to_bf16(x as f32)).collect::<Vec<u16>>()).unwrap()
}

fn up<T: Copy>(v: &[T]) -> DevBuf {
    DevBuf::from_slice(v).unwrap()
}

fn dl<T: Copy + Default>(b: &DevBuf, n: usize, st: &Stream) -> Vec<T> {
    st.sync().unwrap();
    let v: Vec<T> = b.to_vec().unwrap();
    v[..n].to_vec()
}

fn same_bits(what: &str, a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len(), "{what}: length");
    if let Some(i) = a.iter().zip(b).position(|(x, y)| x.to_bits() != y.to_bits()) {
        panic!("{what}: element {i} differs: {} vs {}", a[i], b[i]);
    }
}

fn hash_f32(v: &[f32]) -> u64 {
    gb_exl3::fnv1a(v.iter().flat_map(|x| x.to_bits().to_le_bytes()))
}

fn small_dims() -> MoeDims {
    MoeDims { hidden: 512, inter: 256, experts: 32, topk: 8, scale: ROUTE_SCALE, limit: 0.0 }
}

/// One layer's expert groups on the host: `index[e]` is global expert `e`'s position in the vectors (`usize::MAX`: not held).
struct Layer {
    gate: Vec<LoadedGroup>,
    up: Vec<LoadedGroup>,
    down: Vec<LoadedGroup>,
    index: Vec<usize>,
}

fn synth(d: &MoeDims, bits: usize, seed: u64) -> Layer {
    synth_cb(d, bits, Codebook::Mcg, seed)
}

fn synth_cb(d: &MoeDims, bits: usize, cb: Codebook, seed: u64) -> Layer {
    let mk = |k, n, tag: u64| -> Vec<LoadedGroup> {
        (0..d.experts).map(|e| synth_group(k, n, bits, cb, seed * 1000 + tag * 100 + e as u64)).collect()
    };
    Layer {
        gate: mk(d.hidden, d.inter, 1),
        up: mk(d.hidden, d.inter, 2),
        down: mk(d.inter, d.hidden, 3),
        index: (0..d.experts).collect(),
    }
}

fn bank(l: &Layer, d: &MoeDims, own: Option<&ExpertOwnership>) -> MoeExperts {
    match own {
        None => MoeExperts::from_groups(&l.gate, &l.up, &l.down, *d).unwrap(),
        Some(o) => {
            let pick =
                |v: &[LoadedGroup]| -> Vec<LoadedGroup> { o.owned().iter().map(|&e| v[l.index[e as usize]].clone()).collect() };
            MoeExperts::from_groups_owned(&pick(&l.gate), &pick(&l.up), &pick(&l.down), *d, o.clone()).unwrap()
        }
    }
}

/// Distinct random experts a row and weights like the router's (positive, summing to 8).
fn picks(r: &mut Rng, rows: usize, d: &MoeDims, hot: bool) -> (Vec<i32>, Vec<f32>) {
    let (mut p, mut w) = (Vec::new(), Vec::new());
    for _ in 0..rows {
        let mut all: Vec<usize> = (0..d.experts).collect();
        for i in (1..all.len()).rev() {
            all.swap(i, (r.next_u64() % (i as u64 + 1)) as usize);
        }
        let ids: Vec<usize> = if hot { (0..d.topk).collect() } else { all[..d.topk].to_vec() };
        let s: Vec<f64> = (0..d.topk).map(|_| 0.1 + (r.next_u64() >> 40) as f64 / 16777216.0).collect();
        let tot: f64 = s.iter().sum();
        for (k, &e) in ids.iter().enumerate() {
            p.push(e as i32);
            w.push((s[k] / tot * 8.0) as f32);
        }
    }
    (p, w)
}

struct Scratch {
    dec: MoeScratch,
    pf: PrefillScratch,
    os: OwnScratch,
}

impl Scratch {
    fn new(d: &MoeDims, rows: usize) -> Self {
        Self {
            dec: MoeScratch::new(d, 128).unwrap(),
            pf: PrefillScratch::new(d, rows.max(1)).unwrap(),
            os: OwnScratch::new(d, rows.max(128)).unwrap(),
        }
    }
}

const ACT: SoftcapAct = SoftcapAct::INKLING2;

/// The decode path in windows of at most 128 rows.
fn decode(ex: &MoeExperts, s: &mut Scratch, x: &[f64], pick: &[i32], wts: &[f32], rows: usize, st: &Stream) -> Vec<f32> {
    let d = ex.dims;
    let mut out = Vec::new();
    let mut at = 0;
    while at < rows {
        let n = 128.min(rows - at);
        let xb = up_bf16(&x[at * d.hidden..(at + n) * d.hidden]);
        let (pb, wb) = (up(&pick[at * d.topk..(at + n) * d.topk]), up(&wts[at * d.topk..(at + n) * d.topk]));
        let mut o = DevBuf::zeroed(n * d.hidden * 4).unwrap();
        ex.run_softcap_partial(&xb, n, &pb, &wb, ACT, &mut s.dec, &mut s.os, &mut o, st).unwrap();
        out.extend(dl::<f32>(&o, n * d.hidden, st));
        at += n;
    }
    out
}

fn prefill(ex: &MoeExperts, s: &mut Scratch, x: &[f64], pick: &[i32], wts: &[f32], rows: usize, st: &Stream) -> Vec<f32> {
    let d = ex.dims;
    let xb = up_bf16(x);
    let (pb, wb) = (up(pick), up(wts));
    let mut o = DevBuf::zeroed(rows * d.hidden * 4).unwrap();
    gb_cuda::rt::device_sync().unwrap();
    ex.run_prefill_softcap_partial(&xb, rows, &pb, &wb, ACT, &mut s.pf, &mut s.os, &mut o, st).unwrap();
    dl::<f32>(&o, rows * d.hidden, st)
}

/// The float64 reference partial of `rows` rows over the experts `own` holds: per (row, owned slot) g, u = the EXL3 layers in float64
/// (fp32 rounded), act = bf16(softcapped), y = the down layer; out = bf16(sum_j w_j y_j).
fn reference(l: &Layer, d: &MoeDims, x: &[f64], pick: &[i32], wts: &[f32], rows: usize, own: impl Fn(usize) -> bool) -> Vec<f64> {
    let table = |g: &LoadedGroup| gb_exl3::codebook(g.group.codebook);
    let fwd = |g: &LoadedGroup, xr: &[f64]| {
        gb_exl3::forward(xr, 1, &g.trellis, g.kt, g.nt, g.group.bits, &table(g), &g.suh, &g.svh, None)
    };
    let mut out = vec![0.0; rows * d.hidden];
    for t in 0..rows {
        let xr = &x[t * d.hidden..(t + 1) * d.hidden];
        let mut acc = vec![0.0; d.hidden];
        for k in 0..d.topk {
            let e = pick[t * d.topk + k];
            if e < 0 || !own(e as usize) {
                continue;
            }
            let e = l.index[e as usize];
            let (g, u) = (fwd(&l.gate[e], xr), fwd(&l.up[e], xr));
            let a: Vec<f64> = g.iter().zip(&u).map(|(&g, &u)| rf::softcap_act(g, u, GATE_CAP as f64, UP_CAP as f64)).collect();
            let y = fwd(&l.down[e], &a);
            let w = wts[t * d.topk + k] as f64;
            acc.iter_mut().zip(&y).for_each(|(a, y)| *a += w * y);
        }
        for (o, a) in out[t * d.hidden..(t + 1) * d.hidden].iter_mut().zip(acc) {
            *o = rf::bf16(a);
        }
    }
    out
}

/// (cosine, max |got - want| / rms(want) over rows) of a partial: REXL3's expert path rounds the rotated inputs and the down input to
/// fp16 and sums in fp32, so it is checked by tolerance.
fn closeness(got: &[f32], want: &[f64], hidden: usize) -> (f64, f64) {
    let g: Vec<f32> = got.to_vec();
    let w: Vec<f32> = want.iter().map(|&v| v as f32).collect();
    let (cos, _) = cos_rel_rms(&g, &w);
    let mut worst = 0f64;
    for (gr, wr) in got.chunks(hidden).zip(want.chunks(hidden)) {
        let rms = (wr.iter().map(|v| v * v).sum::<f64>() / hidden as f64).sqrt();
        if rms == 0.0 {
            assert!(gr.iter().all(|&v| v == 0.0));
            continue;
        }
        worst = worst.max(gr.iter().zip(wr).map(|(&a, &b)| (a as f64 - b).abs()).fold(0.0, f64::max) / rms);
    }
    (cos, worst)
}

// ---------------------------------------------------------------------------------------------------------------------------------
// synthetic layers

/// Cosine >= 0.9999 and max error <= 3% of the row's RMS against the float64 reference, for the whole bank and a rank's share.
#[test]
fn partial_equals_the_float64_reference() {
    gpu!();
    let st = Stream::new().unwrap();
    let d = small_dims();
    let l = synth(&d, 4, 1);
    let mut r = Rng(3);
    let rows = 6;
    let x = rand_bf16(&mut r, rows * d.hidden, 1.0);
    let (pick, wts) = picks(&mut r, rows, &d, false);
    for rank in [None, Some(3usize)] {
        let own = rank.map(|k| ownership(d.experts, k, 4).unwrap());
        let ex = bank(&l, &d, own.as_ref());
        let mut s = Scratch::new(&d, rows);
        let got = decode(&ex, &mut s, &x, &pick, &wts, rows, &st);
        let want = reference(&l, &d, &x, &pick, &wts, rows, |e| rank.is_none_or(|k| e % 4 == k));
        let (cos, worst) = closeness(&got, &want, d.hidden);
        eprintln!("rank {rank:?}: cosine {cos:.7}, max error {worst:.4} of the row RMS");
        assert!(cos >= 0.9999 && worst <= 0.03, "rank {rank:?}: cosine {cos}, max error {worst}");
        assert!(got.iter().all(|&v| v == bf16_to_f32(f32_to_bf16(v))), "the partial is bf16-rounded");
    }
}

/// The prefill path equals the decode path bit for bit (rows on both sides of the 128-row decode window and the 16-row tiles, uniform
/// and hot routing, a whole bank and a rank bank), and a row alone equals the row in a batch.
#[test]
fn prefill_equals_decode_and_rows_are_invariant() {
    gpu!();
    let st = Stream::new().unwrap();
    let d = small_dims();
    let l = synth(&d, 4, 2);
    let mut r = Rng(4);
    // the plan builders: the single-block one, the parallel one, and the parallel one with every group of an expert in one list (the engine's)
    for (own, (parallel, fused)) in [None, Some(ownership(d.experts, 1, 4).unwrap())]
        .into_iter()
        .flat_map(|o| [(false, false), (true, false), (true, true)].map(move |m| (o.clone(), m)))
    {
        let ex = bank(&l, &d, own.as_ref());
        let mut s = Scratch::new(&d, 300);
        s.pf.use_parallel_plan(parallel);
        s.pf.use_fused_groups(fused);
        for rows in [1usize, 7, 16, 17, 128, 129, 300] {
            for hot in [false, true] {
                let x = rand_bf16(&mut r, rows * d.hidden, 1.5);
                let (pick, wts) = picks(&mut r, rows, &d, hot);
                let dec = decode(&ex, &mut s, &x, &pick, &wts, rows, &st);
                let pf = prefill(&ex, &mut s, &x, &pick, &wts, rows, &st);
                same_bits(&format!("rows={rows} hot={hot} own={} parallel={parallel} fused={fused}", own.is_some()), &pf, &dec);
                let t = rows / 2;
                let one = decode(
                    &ex,
                    &mut s,
                    &x[t * d.hidden..(t + 1) * d.hidden],
                    &pick[t * d.topk..(t + 1) * d.topk],
                    &wts[t * d.topk..(t + 1) * d.topk],
                    1,
                    &st,
                );
                same_bits("row alone", &one, &dec[t * d.hidden..(t + 1) * d.hidden]);
            }
        }
    }
}

/// The mul1 codebook (the Mini's) at 4 and 5 bits, the prefill softcap gate/up kernel's new instantiations: the prefill path equals the decode path
/// bit for bit, row counts on both sides of the decode window and the 16-row tiles, in the three plan modes, uniform and hot routing.
#[test]
fn mul1_prefill_equals_decode_at_k4_and_k5() {
    gpu!();
    let st = Stream::new().unwrap();
    let d = small_dims();
    let mut r = Rng(24);
    for bits in [4usize, 5] {
        let l = synth_cb(&d, bits, Codebook::Mul1, 20 + bits as u64);
        let ex = bank(&l, &d, None);
        let mut s = Scratch::new(&d, 300);
        for (parallel, fused) in [(false, false), (true, false), (true, true)] {
            s.pf.use_parallel_plan(parallel);
            s.pf.use_fused_groups(fused);
            for rows in [1usize, 7, 16, 17, 128, 129, 300] {
                for hot in [false, true] {
                    let x = rand_bf16(&mut r, rows * d.hidden, 1.5);
                    let (pick, wts) = picks(&mut r, rows, &d, hot);
                    let dec = decode(&ex, &mut s, &x, &pick, &wts, rows, &st);
                    let pf = prefill(&ex, &mut s, &x, &pick, &wts, rows, &st);
                    same_bits(&format!("mul1 K{bits} rows={rows} hot={hot} parallel={parallel} fused={fused}"), &pf, &dec);
                }
            }
        }
    }
}

/// Round-robin routing (row t picks experts t * topk .. t * topk + topk - 1 mod E): every expert of the whole bank gets rows * topk / E picks, 16, 32,
/// 48, 64 or 80 here, i.e. exactly 1, 2, 3, 4 or 5 tiles each, which fills a launch's class (1 tile: class A, 2: B, 3-4: C) to its grid bound. The
/// prefill's launches use the grid each class needs (`class_grid`), not the scratch's capacity: the result equals the decode path's bit for bit, and
/// no class holds more items than its grid has blocks.
#[test]
fn prefill_with_tight_class_grids_equals_decode() {
    gpu!();
    use gb_cuda::moe_prefill::{class_grid, class_grid_fused};
    let st = Stream::new().unwrap();
    let d = small_dims();
    let l = synth(&d, 4, 12);
    let mut r = Rng(14);
    for (own, fused) in
        [None, Some(ownership(d.experts, 1, 4).unwrap())].into_iter().flat_map(|o| [false, true].map(move |f| (o.clone(), f)))
    {
        let ex = bank(&l, &d, own.as_ref());
        let local = own.as_ref().map_or(d.experts, |o| o.owned().len());
        let mut s = Scratch::new(&d, 320);
        s.pf.use_parallel_plan(fused); // the fused plan is the parallel builder's
        s.pf.use_fused_groups(fused);
        for rows in [4usize, 64, 128, 192, 256, 320] {
            let x = rand_bf16(&mut r, rows * d.hidden, 1.5);
            let pick: Vec<i32> = (0..rows * d.topk).map(|i| ((i) % d.experts) as i32).collect();
            let wts = vec![1.0f32; rows * d.topk];
            let dec = decode(&ex, &mut s, &x, &pick, &wts, rows, &st);
            let pf = prefill(&ex, &mut s, &x, &pick, &wts, rows, &st);
            same_bits(&format!("round-robin rows={rows} own={} fused={fused}", own.is_some()), &pf, &dec);
            let counts = s.pf.item_counts().unwrap();
            let grid = if fused { class_grid_fused(rows * d.topk, local) } else { class_grid(rows * d.topk, local) };
            for c in 0..3 {
                assert!(counts[c] as usize <= grid[c], "rows={rows} class {c}: {} items, grid {}", counts[c], grid[c]);
            }
        }
    }
}

/// TP4: the rank banks' partials summed in rank order in fp32 and rounded once to bf16 are within tolerance of the reference all-reduce;
/// each rank bank (96 of 384 at Inkling's shape: here 8 of 32) equals the whole bank masked to the same experts, bit for bit.
#[test]
fn four_rank_banks_sum_to_the_tp4_result() {
    gpu!();
    let st = Stream::new().unwrap();
    let d = small_dims();
    let l = synth(&d, 4, 5);
    let mut r = Rng(6);
    let rows = 5;
    let x = rand_bf16(&mut r, rows * d.hidden, 1.0);
    let (pick, wts) = picks(&mut r, rows, &d, false);
    let whole = bank(&l, &d, None);
    let mut parts = Vec::new();
    let mut refs = Vec::new();
    for rank in 0..4 {
        let own = ownership(d.experts, rank, 4).unwrap();
        assert_eq!(own.local(), d.experts / 4);
        assert!(own.owned().iter().all(|&e| e as usize % 4 == rank));
        let ex = bank(&l, &d, Some(&own));
        let mut s = Scratch::new(&d, rows);
        let got = decode(&ex, &mut s, &x, &pick, &wts, rows, &st);
        // the whole bank with a masked ownership table computes the same share
        let mut sm = Scratch::new(&d, rows);
        sm.os = OwnScratch::masked(&d, 128, &own).unwrap();
        same_bits(
            &format!("rank {rank}: rank bank == masked whole bank"),
            &decode(&whole, &mut sm, &x, &pick, &wts, rows, &st),
            &got,
        );
        refs.push(reference(&l, &d, &x, &pick, &wts, rows, |e| e % 4 == rank));
        parts.push(got);
    }
    // the one-shot all-reduce: rank 0's partial, then + rank 1, + rank 2, + rank 3 in fp32; one bf16 rounding
    let summed: Vec<f32> =
        (0..rows * d.hidden).map(|i| bf16_to_f32(f32_to_bf16(parts[1..].iter().fold(parts[0][i], |a, p| a + p[i])))).collect();
    let rr: Vec<&[f64]> = refs.iter().map(|v| v.as_slice()).collect();
    let want = rf::allreduce(&rr);
    let (cos, worst) = closeness(&summed, &want, d.hidden);
    eprintln!("TP4 sum: cosine {cos:.7}, max error {worst:.4} of the row RMS");
    assert!(cos >= 0.9999 && worst <= 0.03);
}

#[test]
fn graph_replay_equals_eager() {
    gpu!();
    let st = Stream::new().unwrap();
    let d = small_dims();
    let l = synth(&d, 4, 8);
    let ex = bank(&l, &d, Some(&ownership(d.experts, 2, 4).unwrap()));
    let mut r = Rng(9);
    for rows in [4usize, 200] {
        let x = up_bf16(&rand_bf16(&mut r, rows * d.hidden, 1.0));
        let (pick, wts) = picks(&mut r, rows, &d, false);
        let (pb, wb) = (up(&pick), up(&wts));
        let mut s = Scratch::new(&d, rows);
        let mut eager = DevBuf::zeroed(rows * d.hidden * 4).unwrap();
        let mut o = DevBuf::zeroed(rows * d.hidden * 4).unwrap();
        gb_cuda::rt::device_sync().unwrap();
        if rows <= 128 {
            ex.run_softcap_partial(&x, rows, &pb, &wb, ACT, &mut s.dec, &mut s.os, &mut eager, &st).unwrap();
            let g = Graph::capture(&st, || ex.run_softcap_partial(&x, rows, &pb, &wb, ACT, &mut s.dec, &mut s.os, &mut o, &st))
                .map_err(|_| "capture")
                .unwrap();
            g.launch(&st).unwrap();
        } else {
            ex.run_prefill_softcap_partial(&x, rows, &pb, &wb, ACT, &mut s.pf, &mut s.os, &mut eager, &st).unwrap();
            let g = Graph::capture(&st, || {
                ex.run_prefill_softcap_partial(&x, rows, &pb, &wb, ACT, &mut s.pf, &mut s.os, &mut o, &st)
            })
            .map_err(|_| "capture")
            .unwrap();
            g.launch(&st).unwrap();
        }
        same_bits(
            &format!("graph == eager at {rows} rows"),
            &dl::<f32>(&o, rows * d.hidden, &st),
            &dl::<f32>(&eager, rows * d.hidden, &st),
        );
    }
}

/// Golden hashes of the decode and prefill partials (synthetic mcg layers at 4 and 3 bits, a rank bank and a whole bank).
#[test]
fn golden_inkling2_moe_hashes() {
    gpu!();
    let st = Stream::new().unwrap();
    let d = small_dims();
    let mut lines = Vec::new();
    for (bits, seed) in [(4usize, 600u64), (3, 601)] {
        let l = synth(&d, bits, seed);
        for own in [None, Some(ownership(d.experts, 3, 4).unwrap())] {
            let ex = bank(&l, &d, own.as_ref());
            let mut s = Scratch::new(&d, 300);
            let mut r = Rng(seed + 7);
            for rows in [1usize, 8, 300] {
                let x = rand_bf16(&mut r, rows * d.hidden, 1.0);
                let (pick, wts) = picks(&mut r, rows, &d, false);
                let pf = prefill(&ex, &mut s, &x, &pick, &wts, rows, &st);
                lines.push(format!("moe softcap bits={bits} rank3={} rows={rows} {:016x}", own.is_some(), hash_f32(&pf)));
            }
        }
    }
    let text = lines.join("\n") + "\n";
    if let Ok(path) = std::env::var("REXL3_GOLDEN_OUT") {
        std::fs::write(&path, &text).unwrap();
        eprintln!("wrote {path}");
        return;
    }
    let committed = repo_root().join("testdata/gpu/golden_inkling2_moe.txt");
    let want = std::fs::read_to_string(&committed).unwrap_or_else(|e| panic!("{}: {e}", committed.display()));
    assert_eq!(text, want, "golden hashes moved (REXL3_GOLDEN_OUT=FILE rewrites them)");
}

// ---------------------------------------------------------------------------------------------------------------------------------
// the real pack (REXL3_INKLING2_DIR): rank 3's experts of layers 0 and 47

/// The rank whose experts the real-pack tests load: 3, or `REXL3_INKLING2_RANK` (a node holds only its own rank's share of the pack).
fn rank() -> usize {
    std::env::var("REXL3_INKLING2_RANK").ok().and_then(|v| v.parse().ok()).unwrap_or(3)
}

/// Rank `rank()`'s 96 experts of `layer` from the pack (the rank's share holds exactly these), as a rank bank and as host groups.
fn real_layer(layer: usize) -> (MoeExperts, Layer, ExpertOwnership) {
    let ck = pk::pack().unwrap();
    let own = ownership(EXPERTS, rank(), 4).unwrap();
    let load = |proj: &str| -> Vec<LoadedGroup> {
        own.owned().iter().map(|&e| ck.load_group(&format!("model.llm.layers.{layer}.mlp.experts.{e}.{proj}")).unwrap()).collect()
    };
    let (g, u, dn) = (load("gate_proj"), load("up_proj"), load("down_proj"));
    assert!(g.iter().chain(&u).chain(&dn).all(|x| x.group.codebook == Codebook::Mcg && x.group.bits.twice() == 8), "mcg 4-bit");
    let ex = MoeExperts::from_groups_owned(&g, &u, &dn, dims(), own.clone()).unwrap();
    let mut index = vec![usize::MAX; EXPERTS];
    for (i, &e) in own.owned().iter().enumerate() {
        index[e as usize] = i;
    }
    (ex, Layer { gate: g, up: u, down: dn, index }, own)
}

fn real_router(layer: usize) -> Router {
    let gate = pk::tensor(&format!("model.llm.layers.{layer}.mlp.gate.weight"));
    let bias = pk::tensor(&format!("model.llm.layers.{layer}.mlp.gate.bias"));
    Router::new(
        &gate.iter().map(|&v| f32_to_bf16(v as f32)).collect::<Vec<_>>(),
        &bias.iter().map(|&v| v as f32).collect::<Vec<_>>(),
        HIDDEN,
        TOPK,
        ROUTE_SCALE,
    )
    .unwrap()
}

fn real_route(rt: &Router, x: &DevBuf, rows: usize, st: &Stream) -> (DevBuf, DevBuf) {
    let mut lg = DevBuf::zeroed(rt.logits_bytes(rows)).unwrap();
    let mut pick = DevBuf::zeroed(rows * TOPK * 4).unwrap();
    let mut wts = DevBuf::zeroed(rows * TOPK * 4).unwrap();
    rt.route(x, rows, &mut lg, &mut pick, &mut wts, None, st).unwrap();
    (pick, wts)
}

/// Normalised activations like `mlp_in` (an RMSNorm with the layer's own mlp_norm).
fn mlp_in(r: &mut Rng, layer: usize, rows: usize) -> Vec<f64> {
    let gamma = pk::tensor(&format!("model.llm.layers.{layer}.mlp_norm.weight"));
    let mut x = Vec::with_capacity(rows * HIDDEN);
    for _ in 0..rows {
        let p: Vec<f64> = (0..HIDDEN).map(|_| 3.0 * normal(r)).collect();
        let rr = 1.0 / (p.iter().map(|v| v * v).sum::<f64>() / HIDDEN as f64 + 1e-6).sqrt();
        x.extend(p.iter().zip(&gamma).map(|(v, g)| rf::bf16(v * rr * g)));
    }
    x
}

/// Layers 0 and 47 of the real pack, rank 3: the routed partial against the float64 reference on the GPU router's picks (cosine >=
/// 0.9999, max error <= 3% of the row RMS), decode == prefill bit for bit; with the oracle fixtures, against the oracle's own partial
/// on the oracle's routing (same tolerance) and the Rust reference == the oracle to bf16 noise.
#[test]
fn real_layers_equal_the_reference_and_the_oracle() {
    gpu!();
    if pk::pack().is_none() {
        eprintln!("REXL3_INKLING2_DIR unset: not run");
        return;
    }
    let st = Stream::new().unwrap();
    let d = dims();
    let oracle =
        std::env::var_os("REXL3_INKLING2_ORACLE").map(std::path::PathBuf::from).filter(|p| p.join("moe_l0_x.npy").exists());
    for layer in [0usize, 47] {
        let (ex, l, _) = real_layer(layer);
        let rt = real_router(layer);
        let mut r = Rng(70 + layer as u64);
        let rows = 4;
        let x = mlp_in(&mut r, layer, rows);
        let xb = up_bf16(&x);
        let (pb, wb) = real_route(&rt, &xb, rows, &st);
        let (pick, wts): (Vec<i32>, Vec<f32>) = (dl(&pb, rows * TOPK, &st), dl(&wb, rows * TOPK, &st));
        let mut s = Scratch::new(&d, 64);
        let got = decode(&ex, &mut s, &x, &pick, &wts, rows, &st);
        let want = reference(&l, &d, &x, &pick, &wts, rows, |e| e % 4 == rank());
        let (cos, worst) = closeness(&got, &want, d.hidden);
        let owned = pick.iter().filter(|&&e| e as usize % 4 == rank()).count();
        eprintln!(
            "layer {layer}: {owned} of {} picks on rank {}; cosine {cos:.7}, max error {worst:.4} of the row RMS",
            rows * TOPK,
            rank()
        );
        assert!(cos >= 0.9999 && worst <= 0.03, "layer {layer}: cosine {cos}, max error {worst}");
        same_bits("real layer: prefill == decode", &prefill(&ex, &mut s, &x, &pick, &wts, rows, &st), &got);
        if let Some(dir) = &oracle {
            let f = |n: &str| read_npy(&dir.join(format!("moe_l{layer}_{n}.npy")));
            let xo: Vec<f64> = f("x").to_f32().into_iter().map(|v| v as f64).collect();
            let po: Vec<i32> = f("idx").to_i64().into_iter().map(|v| v as i32).collect();
            let wo: Vec<f32> = f("w").to_f32();
            let want_o: Vec<f64> = f(&format!("partial{}", rank())).to_f32().into_iter().map(|v| v as f64).collect();
            let ro = xo.len() / HIDDEN;
            let got = decode(&ex, &mut s, &xo, &po, &wo, ro, &st);
            let (cos, worst) = closeness(&got, &want_o, d.hidden);
            let rust = reference(&l, &d, &xo, &po, &wo, ro, |e| e % 4 == rank());
            let (rcos, rworst) = closeness(&rust.iter().map(|&v| v as f32).collect::<Vec<_>>(), &want_o, d.hidden);
            eprintln!("layer {layer} vs the oracle: GPU cosine {cos:.7} max {worst:.4}; Rust reference cosine {rcos:.9} max {rworst:.5}");
            assert!(cos >= 0.9999 && worst <= 0.03, "layer {layer} vs the oracle: cosine {cos}, max error {worst}");
            assert!(rcos >= 0.9999999 && rworst <= 0.01, "the Rust reference vs the oracle: {rcos} {rworst}");
        }
    }
}

/// Milliseconds a layer on rank 3's real experts: decode at 1, 4, 8 rows (real routing of random normalised rows; rank 3 runs the
/// ~quarter of the picks it owns) and prefill at 2,048 rows (a lane of the engine's 4,096-row chunk) and at 4,096 rows, L2 flushed before each
/// call; the router alongside.
#[test]
#[ignore]
fn bench_real_moe_layer() {
    gpu!();
    if pk::pack().is_none() {
        eprintln!("REXL3_INKLING2_DIR unset: not run");
        return;
    }
    let st = Stream::new().unwrap();
    let d = dims();
    let flush = DevBuf::zeroed(256 << 20).unwrap();
    let mut flush_out = DevBuf::zeroed(16).unwrap();
    for layer in [0usize, 47] {
        let (ex, _, _) = real_layer(layer);
        let rt = real_router(layer);
        let mut r = Rng(90);
        let x = up_bf16(&mlp_in(&mut r, layer, 4096));
        let mut s = Scratch::new(&d, 4096);
        s.pf.use_parallel_plan(true); // as the engine's model does (model.rs): the parallel plan, every group of an expert in one list
        s.pf.use_fused_groups(std::env::var("REXL3_BENCH_UNFUSED").is_err());
        let t = EventTimer::new(2).unwrap();
        let mut line = format!("layer {layer} rank {} (96 experts, {:.2} GB):", rank(), ex.expert_bytes as f64 * 96.0 / 1e9);
        for rows in [1usize, 4, 8, 79, 225, 2048, 4096] {
            let (pb, wb) = real_route(&rt, &x, rows, &st);
            let mut o = DevBuf::zeroed(rows * d.hidden * 4).unwrap();
            let iters = if rows > 8 { 12 } else { 20 };
            let (mut tot, mut best) = (0f64, f64::MAX);
            for it in 0..iters + 1 {
                gb_cuda::moe::read_probe(&flush, 256 << 20, &mut flush_out, &st).unwrap();
                t.record(0, &st).unwrap();
                if rows <= 8 {
                    ex.run_softcap_partial(&x, rows, &pb, &wb, ACT, &mut s.dec, &mut s.os, &mut o, &st).unwrap();
                } else {
                    ex.run_prefill_softcap_partial(&x, rows, &pb, &wb, ACT, &mut s.pf, &mut s.os, &mut o, &st).unwrap();
                }
                t.record(1, &st).unwrap();
                if it > 0 {
                    let ms = t.ms(0, 1).unwrap() as f64;
                    tot += ms / iters as f64;
                    best = best.min(ms);
                }
            }
            let picks: Vec<i32> = dl(&pb, rows * TOPK, &st);
            let mut mine: Vec<i32> = picks.iter().copied().filter(|&e| e as usize % 4 == rank()).collect();
            let n_pairs = mine.len();
            // work items of an unfused plan (1-, 2-, 3-4-tile classes): each streams its expert's weights (gate, up and down: 15.9 MB)
            let mut counts = std::collections::BTreeMap::new();
            for &e in &mine {
                *counts.entry(e).or_insert(0usize) += 1;
            }
            let (mut na, mut nb, mut nc) = (0usize, 0usize, 0usize);
            for &c in counts.values() {
                let tiles = c.div_ceil(16);
                na += (tiles & 3 == 1) as usize;
                nb += (tiles & 3 == 2) as usize;
                nc += (tiles >> 2) + (tiles & 3 == 3) as usize;
            }
            mine.sort_unstable();
            mine.dedup();
            line += &format!(
                " | {rows} rows: {tot:.3} ms, best {best:.3} ({n_pairs} pairs, {} experts, unfused items A/B/C {na}/{nb}/{nc} = {:.1}x the experts' weights)",
                mine.len(),
                (na + nb + nc) as f64 / mine.len().max(1) as f64
            );
        }
        println!("{line}");
    }
}
