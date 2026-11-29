//! Mixed widths inside one layer of Inkling 2 Mini's routed experts (`gb_cuda::inkling2::moe`): the softcapped decode and prefill paths
//! over the layer's width bands (`run_softcap_bands`, `run_prefill_softcap_bands`) and the mul1 prefill gate/up kernel.
//!
//! - decode == prefill, byte for byte per row AND per pair (`y_pairs`), at mul1 for K = 4 and 5 on synthetic mixed layers, in the three plan
//!   modes, on both sides of the 128-row decode window and the 16-row tiles, with every band, one band, and no pick in a band;
//! - band split == single band, per pair: a mixed layer's pair equals the same expert's pair in a uniform layer of its class (the Small's
//!   single-band chain), and the layer's output is the fp32 `fmaf` chain of those pairs in slot order, rounded once to bf16;
//! - a poisoned scratch: every pick's `y_pairs` row is written, by exactly one band (no filler at TP1);
//! - graph replay == eager over bands;
//! - the Mini's shape (2304 x 1152, 128 experts, top 8) on REAL tensors of layers 12, 22 and 23 against the oracle's expert FFN
//!   (`REXL3_INKLING2_LOOP_DIR` or `REXL3_INKLING2_DIR` = the Mini pack; goldens `testdata/inkling2_loop/gpu/moe_layer{12,22,23}.safetensors`,
//!   see its README);
//! - `bench_` (needs `REXL3_MOE_BENCH=1`): the cost of a decode token over bands.
//!
//! ```text
//! cargo test --release -p gb-cuda --test inkling2_moe_mixed -- --test-threads=1
//! REXL3_MOE_BENCH=1 REXL3_INKLING2_DIR=<mini pack> cargo test --release -p gb-cuda --test inkling2_moe_mixed -- --nocapture bench_
//! ```
#![cfg(not(gb_no_cuda))]
#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]
mod common;


use common::exl3_synth::synth_group;
use common::*;
use gb_cuda::graph::Graph;
use gb_cuda::inkling2::moe::SoftcapAct;
use gb_cuda::inkling2::ROUTE_SCALE;
use gb_cuda::moe::{EventTimer, MoeDims, MoeExperts, MoeScratch};
use gb_cuda::moe_owned::OwnScratch;
use gb_cuda::moe_prefill::PrefillScratch;
use gb_cuda::num::{bf16_to_f32, f32_to_bf16};
use gb_cuda::{device_available, DevBuf, Stream};
use gb_exl3::checkpoint::LoadedGroup;
use gb_exl3::Codebook;

/// `REXL3_REQUIRE_GPU=1`: a missing device or pack fails the test instead of letting it pass by not running (set by every gate run).
#[allow(dead_code)]
fn not_run(why: &str) {
    if std::env::var("REXL3_REQUIRE_GPU").as_deref() == Ok("1") {
        panic!("REXL3_REQUIRE_GPU=1 and {why}");
    }
    eprintln!("{why}: not run");
}

/// The Mini pack: `REXL3_INKLING2_LOOP_DIR` (the node scripts set it) or `REXL3_INKLING2_DIR`, scanned once.
mod pk {
    use gb_exl3::checkpoint::{scan_indexed, Checkpoint};
    use std::sync::LazyLock;

    static CK: LazyLock<Option<Checkpoint>> = LazyLock::new(|| {
        let dir = std::env::var_os("REXL3_INKLING2_LOOP_DIR")
            .into_iter()
            .chain(std::env::var_os("REXL3_INKLING2_DIR"))
            .map(std::path::PathBuf::from)
            .find(|p| p.join("model.safetensors.index.json").is_file())?;
        Some(scan_indexed(&dir, true).expect("scan the Mini pack"))
    });

    pub fn pack() -> Option<&'static Checkpoint> {
        CK.as_ref()
    }
}

macro_rules! gpu {
    () => {
        if !device_available() {
            not_run("no CUDA device");
            return;
        }
    };
}

const ACT: SoftcapAct = SoftcapAct::INKLING2;

fn normal(r: &mut Rng) -> f64 {
    let (a, b) = ((r.next_u64() >> 11) as f64 / (1u64 << 53) as f64, (r.next_u64() >> 11) as f64 / (1u64 << 53) as f64);
    (-2.0 * a.max(1e-300).ln()).sqrt() * (2.0 * std::f64::consts::PI * b).cos()
}

fn rand_bf16(r: &mut Rng, n: usize, scale: f64) -> Vec<f64> {
    (0..n).map(|_| bf16_to_f32(f32_to_bf16((scale * normal(r)) as f32)) as f64).collect()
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

/// A small shape (the plans and tiles are the Mini's kind, 8 experts' worth of picks over few experts) and the Mini's own.
fn small_dims() -> MoeDims {
    MoeDims { hidden: 512, inter: 256, experts: 32, topk: 8, scale: ROUTE_SCALE, limit: 0.0 }
}

fn mini_dims() -> MoeDims {
    MoeDims { hidden: 2304, inter: 1152, experts: 128, topk: 8, scale: ROUTE_SCALE, limit: 0.0 }
}

/// An expert class: whole bits of gate and up, and of down (the Mini has (4, 4), (4, 5), (5, 5)).
#[derive(Clone, Copy, Debug)]
struct Class {
    gu: usize,
    down: usize,
}

const CLASSES: [Class; 3] = [Class { gu: 4, down: 4 }, Class { gu: 4, down: 5 }, Class { gu: 5, down: 5 }];

type Groups = (Vec<LoadedGroup>, Vec<LoadedGroup>, Vec<LoadedGroup>);

/// Every expert of the layer at class `c` (gate, up, down): the data a uniform layer of the class holds and the mixed layer draws its
/// experts of that class from.
fn groups(d: &MoeDims, c: Class, cb: Codebook, seed: u64) -> Groups {
    let mk = |k, n, bits, tag: u64| -> Vec<LoadedGroup> {
        (0..d.experts).map(|e| synth_group(k, n, bits, cb, seed * 1_000_000 + tag * 10_000 + e as u64 + 1)).collect()
    };
    (mk(d.hidden, d.inter, c.gu, 1), mk(d.hidden, d.inter, c.gu, 2), mk(d.inter, d.hidden, c.down, 3))
}

fn uniform_bank(d: &MoeDims, g: &Groups) -> MoeExperts {
    MoeExperts::from_groups(&g.0, &g.1, &g.2, *d).unwrap()
}

fn mixed_bank(d: &MoeDims, gs: &[Groups], class_of: &[usize]) -> MoeExperts {
    let pick = |f: fn(&Groups) -> &Vec<LoadedGroup>| -> Vec<LoadedGroup> {
        (0..d.experts).map(|e| f(&gs[class_of[e]])[e].clone()).collect()
    };
    MoeExperts::from_groups(&pick(|g| &g.0), &pick(|g| &g.1), &pick(|g| &g.2), *d).unwrap()
}

/// Which class an expert is of: three bands of different sizes (the order of first occurrence puts class 0 first), or two 1-expert bands
/// (the Mini's layers 21-23 have a band of one expert).
fn layout(e: usize, tiny_bands: bool) -> Vec<usize> {
    (0..e)
        .map(|i| {
            if tiny_bands {
                if i == e - 1 {
                    2
                } else if i == e / 2 {
                    1
                } else {
                    0
                }
            } else if i % 7 == 3 {
                2
            } else if i % 3 == 1 {
                1
            } else {
                0
            }
        })
        .collect()
}

/// Distinct random experts of `pool` (all experts when `None`; the first `topk` of it when `hot`) a row, and weights like the router's
/// (positive, summing to 8).
fn picks(r: &mut Rng, rows: usize, d: &MoeDims, pool: Option<&[usize]>, hot: bool) -> (Vec<i32>, Vec<f32>) {
    let (mut p, mut w) = (Vec::new(), Vec::new());
    for _ in 0..rows {
        let mut all: Vec<usize> = pool.map_or_else(|| (0..d.experts).collect(), |s| s.to_vec());
        assert!(all.len() >= d.topk);
        if !hot {
            for i in (1..all.len()).rev() {
                all.swap(i, (r.next_u64() % (i as u64 + 1)) as usize);
            }
        }
        let s: Vec<f64> = (0..d.topk).map(|_| 0.1 + (r.next_u64() >> 40) as f64 / 16777216.0).collect();
        let tot: f64 = s.iter().sum();
        for k in 0..d.topk {
            p.push(all[k] as i32);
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

/// A call's result: `out` f32 `[rows, hidden]` and the pairs' y f32 `[rows * topk, hidden]` (empty when not asked for).
struct Run {
    out: Vec<f32>,
    pairs: Vec<f32>,
}

/// The decode path over bands in windows of at most 128 rows.
fn decode(ex: &MoeExperts, s: &mut Scratch, x: &[f64], pick: &[i32], wts: &[f32], rows: usize, want_pairs: bool, st: &Stream) -> Run {
    let d = ex.dims;
    let mut run = Run { out: Vec::new(), pairs: Vec::new() };
    let mut at = 0;
    while at < rows {
        let n = 128.min(rows - at);
        let xb = up_bf16(&x[at * d.hidden..(at + n) * d.hidden]);
        let (pb, wb) = (up(&pick[at * d.topk..(at + n) * d.topk]), up(&wts[at * d.topk..(at + n) * d.topk]));
        let mut o = DevBuf::zeroed(n * d.hidden * 4).unwrap();
        ex.run_softcap_bands(&xb, n, &pb, &wb, ACT, want_pairs, &mut s.dec, &mut s.os, &mut o, st).unwrap();
        run.out.extend(dl::<f32>(&o, n * d.hidden, st));
        if want_pairs {
            run.pairs.extend(dl::<f32>(&s.dec.y_pairs, n * d.topk * d.hidden, st));
        }
        at += n;
    }
    run
}

fn prefill(ex: &MoeExperts, s: &mut Scratch, x: &[f64], pick: &[i32], wts: &[f32], rows: usize, st: &Stream) -> Run {
    let d = ex.dims;
    let (xb, pb, wb) = (up_bf16(x), up(pick), up(wts));
    let mut o = DevBuf::zeroed(rows * d.hidden * 4).unwrap();
    gb_cuda::rt::device_sync().unwrap();
    ex.run_prefill_softcap_bands(&xb, rows, &pb, &wb, ACT, &mut s.pf, &mut s.os, &mut o, st).unwrap();
    Run { out: dl::<f32>(&o, rows * d.hidden, st), pairs: dl::<f32>(&s.pf.y_pairs, rows * d.topk * d.hidden, st) }
}

/// bf16(fmaf chain over the slots in slot order, from 0) of each row, from the pairs' y: the combine's own arithmetic on the host.
fn combine_host(pairs: &[f32], wts: &[f32], rows: usize, d: &MoeDims) -> Vec<f32> {
    let mut out = vec![0f32; rows * d.hidden];
    for t in 0..rows {
        for j in 0..d.hidden {
            let mut acc = 0f32;
            for k in 0..d.topk {
                acc = wts[t * d.topk + k].mul_add(pairs[(t * d.topk + k) * d.hidden + j], acc);
            }
            out[t * d.hidden + j] = bf16_to_f32(f32_to_bf16(acc));
        }
    }
    out
}

fn row_eq(a: &[f32], b: &[f32], p: usize, h: usize) -> bool {
    a[p * h..(p + 1) * h].iter().zip(&b[p * h..(p + 1) * h]).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// The plan builders: the single-block one, the parallel one, and the parallel one with every group of an expert in one list (the engine's).
const MODES: [(bool, bool); 3] = [(false, false), (true, false), (true, true)];

fn set_mode(s: &mut Scratch, (parallel, fused): (bool, bool)) {
    s.pf.use_parallel_plan(parallel);
    s.pf.use_fused_groups(fused);
}

// ---------------------------------------------------------------------------------------------------------------------------------
// synthetic layers

/// Decode == prefill, byte for byte per row and per pair, over bands at mul1: a mixed layer of the Mini's three classes, and uniform layers
/// at K = 4 and K = 5 (one band: the Small's own chain). Routing is random, hot (the first experts: some bands get none), and confined to
/// bands 1 and 2 (band 0 gets none) or to band 0 alone.
fn decode_equals_prefill(d: MoeDims, tiny_bands: bool, rows_list: &[usize], seed: u64) {
    let st = Stream::new().unwrap();
    let gs: Vec<Groups> = CLASSES.iter().enumerate().map(|(i, &c)| groups(&d, c, Codebook::Mul1, seed + i as u64)).collect();
    let class_of = layout(d.experts, tiny_bands);
    let in_class = |f: &dyn Fn(usize) -> bool| -> Vec<usize> { (0..d.experts).filter(|&e| f(class_of[e])).collect() };
    let (band0, band12) = (in_class(&|c| c == 0), in_class(&|c| c != 0));
    let mut banks: Vec<(String, MoeExperts)> = vec![("mixed".into(), mixed_bank(&d, &gs, &class_of))];
    assert_eq!(banks[0].1.bands_desc().len(), 3, "three bands");
    banks.push(("uniform K4".into(), uniform_bank(&d, &gs[0])));
    banks.push(("uniform K5".into(), uniform_bank(&d, &gs[2])));
    let mut r = Rng(seed * 31 + 7);
    let max_rows = *rows_list.iter().max().unwrap();
    for (name, ex) in &banks {
        let mut s = Scratch::new(&d, max_rows);
        for mode in MODES {
            set_mode(&mut s, mode);
            for &rows in rows_list {
                let pools: Vec<(&str, Option<&[usize]>, bool)> = vec![
                    ("random", None, false),
                    ("hot", None, true),
                    ("bands 1+2 only", Some(&band12), false),
                    ("band 0 only", Some(&band0), false),
                ];
                for (route, pool, hot) in pools {
                    if pool.is_some_and(|p| p.len() < d.topk) || (name != "mixed" && pool.is_some()) {
                        continue;
                    }
                    let x = rand_bf16(&mut r, rows * d.hidden, 1.5);
                    let (pick, wts) = picks(&mut r, rows, &d, pool, hot);
                    let dec = decode(ex, &mut s, &x, &pick, &wts, rows, true, &st);
                    let pf = prefill(ex, &mut s, &x, &pick, &wts, rows, &st);
                    let what = format!("{name} rows={rows} {route} mode={mode:?}");
                    assert!(dec.out.iter().all(|v| v.is_finite()) && dec.out.iter().any(|&v| v != 0.0), "{what}: finite, not all zero");
                    same_bits(&format!("{what}: out"), &pf.out, &dec.out);
                    same_bits(&format!("{what}: pairs"), &pf.pairs, &dec.pairs);
                    // a row alone equals the row in a batch
                    let t = rows / 2;
                    let one = decode(
                        ex,
                        &mut s,
                        &x[t * d.hidden..(t + 1) * d.hidden],
                        &pick[t * d.topk..(t + 1) * d.topk],
                        &wts[t * d.topk..(t + 1) * d.topk],
                        1,
                        false,
                        &st,
                    );
                    same_bits(&format!("{what}: row alone"), &one.out, &dec.out[t * d.hidden..(t + 1) * d.hidden]);
                }
            }
        }
    }
}

#[test]
fn mul1_bands_decode_equals_prefill_small() {
    gpu!();
    decode_equals_prefill(small_dims(), false, &[1, 7, 16, 17, 128, 129, 300], 10);
    decode_equals_prefill(small_dims(), true, &[1, 9, 64, 200], 11);
}

#[test]
fn mul1_bands_decode_equals_prefill_mini_shape() {
    gpu!();
    decode_equals_prefill(mini_dims(), false, &[1, 4, 16, 129, 300], 12);
    decode_equals_prefill(mini_dims(), true, &[1, 8, 130], 13);
}

/// Band split == single band, per pair. The mixed layer's pair for expert e equals pair e of a UNIFORM layer of e's class holding the same
/// weights (one band: the Small's chain, bit for bit), at every position of the batch, decode and prefill; and the layer's output is the
/// fp32 `fmaf` chain of those uniform layers' pairs in slot order rounded once to bf16, computed here on the host.
fn band_split_equals_single_band(d: MoeDims, tiny_bands: bool, rows: usize, seed: u64) {
    let st = Stream::new().unwrap();
    let gs: Vec<Groups> = CLASSES.iter().enumerate().map(|(i, &c)| groups(&d, c, Codebook::Mul1, seed + i as u64)).collect();
    let class_of = layout(d.experts, tiny_bands);
    let mixed = mixed_bank(&d, &gs, &class_of);
    let uniform: Vec<MoeExperts> = gs.iter().map(|g| uniform_bank(&d, g)).collect();
    for u in &uniform {
        assert_eq!(u.bands_desc().len(), 1);
    }
    let desc = mixed.bands_desc();
    assert_eq!(desc.iter().map(|b| (b.0, b.1)).collect::<Vec<_>>(), vec![(4, 4), (4, 5), (5, 5)], "bands in order of first occurrence");
    let mut r = Rng(seed * 17 + 3);
    let mut s = Scratch::new(&d, rows);
    set_mode(&mut s, (true, true));
    for hot in [false, true] {
        let x = rand_bf16(&mut r, rows * d.hidden, 1.5);
        let (pick, wts) = picks(&mut r, rows, &d, None, hot);
        let dec = decode(&mixed, &mut s, &x, &pick, &wts, rows, true, &st);
        let pf = prefill(&mixed, &mut s, &x, &pick, &wts, rows, &st);
        // the per-class single-band pairs
        let mut want = vec![0f32; rows * d.topk * d.hidden];
        let mut seen = [0usize; 3];
        for (c, u) in uniform.iter().enumerate() {
            let ur = decode(u, &mut s, &x, &pick, &wts, rows, true, &st);
            // the prefill of the uniform layer: the same pairs
            let up_ = prefill(u, &mut s, &x, &pick, &wts, rows, &st);
            same_bits(&format!("class {c}: uniform prefill == decode pairs"), &up_.pairs, &ur.pairs);
            for p in 0..rows * d.topk {
                if class_of[pick[p] as usize] == c {
                    seen[c] += 1;
                    want[p * d.hidden..(p + 1) * d.hidden].copy_from_slice(&ur.pairs[p * d.hidden..(p + 1) * d.hidden]);
                    assert!(row_eq(&dec.pairs, &ur.pairs, p, d.hidden), "hot={hot}: decode pair {p} (class {c}) != the uniform layer's");
                    assert!(row_eq(&pf.pairs, &ur.pairs, p, d.hidden), "hot={hot}: prefill pair {p} (class {c}) != the uniform layer's");
                }
            }
        }
        assert_eq!(seen.iter().sum::<usize>(), rows * d.topk, "every pair belongs to one class");
        let chain = combine_host(&want, &wts, rows, &d);
        same_bits(&format!("hot={hot}: decode out == the host fmaf chain of the uniform pairs"), &dec.out, &chain);
        same_bits(&format!("hot={hot}: prefill out == the host fmaf chain of the uniform pairs"), &pf.out, &chain);
        eprintln!("rows={rows} hot={hot}: pairs per class {seen:?}");
    }
}

#[test]
fn band_split_equals_single_band_small() {
    gpu!();
    band_split_equals_single_band(small_dims(), false, 40, 20);
    band_split_equals_single_band(small_dims(), true, 40, 21);
}

#[test]
fn band_split_equals_single_band_mini_shape() {
    gpu!();
    band_split_equals_single_band(mini_dims(), false, 33, 22);
}

/// The uniform bank through the band entries equals the Small's single-band functions (`run_softcap_partial`,
/// `run_prefill_softcap_partial`), mul1 K = 4 and 5 and mcg K = 4 (the Small's own codebook): the bands entry adds no arithmetic.
#[test]
fn band_entries_on_a_uniform_layer_equal_the_single_band_functions() {
    gpu!();
    let st = Stream::new().unwrap();
    let d = small_dims();
    let mut r = Rng(40);
    for (cb, c) in [(Codebook::Mul1, CLASSES[0]), (Codebook::Mul1, CLASSES[2]), (Codebook::Mcg, CLASSES[0])] {
        let g = groups(&d, c, cb, 30 + c.gu as u64);
        let ex = uniform_bank(&d, &g);
        let mut s = Scratch::new(&d, 200);
        for rows in [3usize, 16, 129] {
            let x = rand_bf16(&mut r, rows * d.hidden, 1.0);
            let (pick, wts) = picks(&mut r, rows, &d, None, false);
            let (xb, pb, wb) = (up_bf16(&x), up(&pick), up(&wts));
            let mut small = DevBuf::zeroed(rows * d.hidden * 4).unwrap();
            if rows <= 128 {
                ex.run_softcap_partial(&xb, rows, &pb, &wb, ACT, &mut s.dec, &mut s.os, &mut small, &st).unwrap();
                same_bits(
                    &format!("{cb:?} K{} rows={rows}: decode bands == run_softcap_partial", c.gu),
                    &decode(&ex, &mut s, &x, &pick, &wts, rows, false, &st).out,
                    &dl::<f32>(&small, rows * d.hidden, &st),
                );
            }
            ex.run_prefill_softcap_partial(&xb, rows, &pb, &wb, ACT, &mut s.pf, &mut s.os, &mut small, &st).unwrap();
            same_bits(
                &format!("{cb:?} K{} rows={rows}: prefill bands == run_prefill_softcap_partial", c.gu),
                &prefill(&ex, &mut s, &x, &pick, &wts, rows, &st).out,
                &dl::<f32>(&small, rows * d.hidden, &st),
            );
        }
    }
}

/// A scratch poisoned before the call (0xFF: NaN in every float; 0x00: zero): every pick's `y_pairs` row is written, and by exactly one band
/// (the same row either poison, equal to the uniform layer's of the pick's class), decode and prefill, on both shapes. The call reads nothing
/// it did not write.
fn poisoned_pairs(d: MoeDims, rows: usize, seed: u64) {
    let st = Stream::new().unwrap();
    let gs: Vec<Groups> = CLASSES.iter().enumerate().map(|(i, &c)| groups(&d, c, Codebook::Mul1, seed + i as u64)).collect();
    let class_of = layout(d.experts, false);
    let mixed = mixed_bank(&d, &gs, &class_of);
    let mut r = Rng(seed + 99);
    let x = rand_bf16(&mut r, rows * d.hidden, 1.5);
    let (pick, wts) = picks(&mut r, rows, &d, None, false);
    let (xb, pb, wb) = (up_bf16(&x), up(&pick), up(&wts));
    let mut s = Scratch::new(&d, rows);
    set_mode(&mut s, (true, true));
    let mut results: Vec<(bool, u8, Run)> = Vec::new();
    for is_prefill in [false, true] {
        for byte in [0xFFu8, 0x00] {
            gb_cuda::rt::device_sync().unwrap();
            let mut o = DevBuf::zeroed(rows * d.hidden * 4).unwrap();
            if is_prefill {
                s.pf.poison(byte, &st).unwrap();
                mixed.run_prefill_softcap_bands(&xb, rows, &pb, &wb, ACT, &mut s.pf, &mut s.os, &mut o, &st).unwrap();
                results.push((
                    true,
                    byte,
                    Run { out: dl(&o, rows * d.hidden, &st), pairs: dl(&s.pf.y_pairs, rows * d.topk * d.hidden, &st) },
                ));
            } else {
                s.dec.poison(byte, &st).unwrap();
                mixed.run_softcap_bands(&xb, rows, &pb, &wb, ACT, true, &mut s.dec, &mut s.os, &mut o, &st).unwrap();
                results.push((
                    false,
                    byte,
                    Run { out: dl(&o, rows * d.hidden, &st), pairs: dl(&s.dec.y_pairs, rows * d.topk * d.hidden, &st) },
                ));
            }
        }
    }
    for (is_prefill, byte, run) in &results {
        let what = format!("{} poison {byte:#04x}", if *is_prefill { "prefill" } else { "decode" });
        assert!(run.pairs.iter().all(|v| v.is_finite()), "{what}: a pair row holds a poison value");
        assert!(run.out.iter().all(|v| v.is_finite()), "{what}: out holds a poison value");
    }
    for (a, b) in [(0, 1), (2, 3), (0, 2)] {
        same_bits(&format!("pairs of runs {a} and {b}"), &results[a].2.pairs, &results[b].2.pairs);
        same_bits(&format!("out of runs {a} and {b}"), &results[a].2.out, &results[b].2.out);
    }
}

#[test]
fn every_pair_row_is_written_once_small() {
    gpu!();
    poisoned_pairs(small_dims(), 100, 50);
}

#[test]
fn every_pair_row_is_written_once_mini_shape() {
    gpu!();
    poisoned_pairs(mini_dims(), 40, 51);
}

/// The 22-launch decode of a three-band layer and the prefill over bands replayed from a graph equal the eager calls.
#[test]
fn graph_replay_equals_eager_over_bands() {
    gpu!();
    let st = Stream::new().unwrap();
    let d = small_dims();
    let gs: Vec<Groups> = CLASSES.iter().enumerate().map(|(i, &c)| groups(&d, c, Codebook::Mul1, 60 + i as u64)).collect();
    let mixed = mixed_bank(&d, &gs, &layout(d.experts, false));
    let mut r = Rng(61);
    for rows in [1usize, 5, 200] {
        let xb = up_bf16(&rand_bf16(&mut r, rows * d.hidden, 1.0));
        let (pick, wts) = picks(&mut r, rows, &d, None, false);
        let (pb, wb) = (up(&pick), up(&wts));
        let mut s = Scratch::new(&d, rows);
        let mut eager = DevBuf::zeroed(rows * d.hidden * 4).unwrap();
        let mut o = DevBuf::zeroed(rows * d.hidden * 4).unwrap();
        gb_cuda::rt::device_sync().unwrap();
        if rows <= 128 {
            mixed.run_softcap_bands(&xb, rows, &pb, &wb, ACT, false, &mut s.dec, &mut s.os, &mut eager, &st).unwrap();
            let g = Graph::capture(&st, || {
                mixed.run_softcap_bands(&xb, rows, &pb, &wb, ACT, false, &mut s.dec, &mut s.os, &mut o, &st)
            })
            .map_err(|_| "capture")
            .unwrap();
            g.launch(&st).unwrap();
        } else {
            mixed.run_prefill_softcap_bands(&xb, rows, &pb, &wb, ACT, &mut s.pf, &mut s.os, &mut eager, &st).unwrap();
            let g = Graph::capture(&st, || {
                mixed.run_prefill_softcap_bands(&xb, rows, &pb, &wb, ACT, &mut s.pf, &mut s.os, &mut o, &st)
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

/// The entries refuse what they cannot do instead of computing something else: a mul1 prefill at a width without a softcap instantiation
/// (3 bits), a rank bank, a window above the decode scratch.
#[test]
fn bands_entries_refuse_what_they_do_not_run() {
    gpu!();
    let st = Stream::new().unwrap();
    let d = small_dims();
    let g3 = groups(&d, Class { gu: 3, down: 3 }, Codebook::Mul1, 70);
    let ex3 = uniform_bank(&d, &g3);
    let mut r = Rng(71);
    let rows = 4;
    let (xb, (pick, wts)) = (up_bf16(&rand_bf16(&mut r, rows * d.hidden, 1.0)), picks(&mut r, rows, &d, None, false));
    let (pb, wb) = (up(&pick), up(&wts));
    let mut s = Scratch::new(&d, rows);
    let mut o = DevBuf::zeroed(rows * d.hidden * 4).unwrap();
    assert!(ex3.run_prefill_softcap_bands(&xb, rows, &pb, &wb, ACT, &mut s.pf, &mut s.os, &mut o, &st).is_err(), "mul1 K3 prefill");
    assert!(ex3.run_prefill_softcap_partial(&xb, rows, &pb, &wb, ACT, &mut s.pf, &mut s.os, &mut o, &st).is_err(), "mul1 K3 prefill (single)");
    // the decode has every width
    ex3.run_softcap_bands(&xb, rows, &pb, &wb, ACT, false, &mut s.dec, &mut s.os, &mut o, &st).unwrap();
}

// ---------------------------------------------------------------------------------------------------------------------------------
// the real pack (REXL3_INKLING2_LOOP_DIR or REXL3_INKLING2_DIR = the Mini pack): layers 12, 22 and 23 against the oracle's expert FFN

/// A golden file of `testdata/inkling2_loop/gpu/` (safetensors written by a lab record).
struct Golden {
    rows: usize,
    x: Vec<f64>,
    pick: Vec<i32>,
    wts: Vec<f32>,
    ktab: Vec<i32>,
    out_exact: Vec<f32>,
    out_fp16in: Vec<f32>,
    y_rows: Vec<i32>,
    y_exact: Vec<f32>,
}

fn golden(layer: usize) -> Golden {
    let path = repo_root().join(format!("testdata/inkling2_loop/gpu/moe_layer{layer}.safetensors"));
    let (size, header) = gb_exl3::checkpoint::read_header(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let bytes = std::fs::read(&path).unwrap();
    let base = 8 + size as usize;
    let get = |name: &str, dtype: &str| -> (Vec<usize>, &[u8]) {
        let v = header.get(name).unwrap_or_else(|| panic!("{}: no tensor {name}", path.display()));
        assert_eq!(v["dtype"].as_str(), Some(dtype), "{name} dtype");
        let shape: Vec<usize> = v["shape"].as_array().unwrap().iter().map(|n| n.as_u64().unwrap() as usize).collect();
        let (a, b) = (v["data_offsets"][0].as_u64().unwrap() as usize, v["data_offsets"][1].as_u64().unwrap() as usize);
        (shape, &bytes[base + a..base + b])
    };
    let f32s = |b: &[u8]| -> Vec<f32> { b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() };
    let i32s = |b: &[u8]| -> Vec<i32> { b.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() };
    let (xs, xb) = get("x", "BF16");
    let rows = xs[0];
    assert_eq!(xs[1], 2304);
    Golden {
        rows,
        x: xb.chunks_exact(2).map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])) as f64).collect(),
        pick: i32s(get("pick", "I32").1),
        wts: f32s(get("wts", "F32").1),
        ktab: i32s(get("ktab", "I32").1),
        out_exact: f32s(get("out_exact", "F32").1),
        out_fp16in: f32s(get("out_fp16in", "F32").1),
        y_rows: i32s(get("y_rows", "I32").1),
        y_exact: f32s(get("y_exact", "F32").1),
    }
}

/// (cosine, max |got - want| / rms(want) over rows) of `got` against the oracle's `want`.
fn closeness(got: &[f32], want: &[f32], hidden: usize) -> (f64, f64) {
    let (cos, _) = cos_rel_rms(got, want);
    let mut worst = 0f64;
    for (gr, wr) in got.chunks(hidden).zip(want.chunks(hidden)) {
        let rms = (wr.iter().map(|&v| v as f64 * v as f64).sum::<f64>() / hidden as f64).sqrt();
        if rms == 0.0 {
            assert!(gr.iter().all(|&v| v == 0.0));
            continue;
        }
        worst = worst.max(gr.iter().zip(wr).map(|(&a, &b)| (a as f64 - b as f64).abs()).fold(0.0, f64::max) / rms);
    }
    (cos, worst)
}

/// The Mini's layer `layer` from the pack: every expert's three projections, as the engine's bank (one band a class of (gate/up, down) bits).
fn real_bank(layer: usize, ktab: Option<&[i32]>) -> MoeExperts {
    let ck = pk::pack().unwrap();
    let d = mini_dims();
    let load = |proj: &str| -> Vec<LoadedGroup> {
        (0..d.experts).map(|e| ck.load_group(&format!("model.llm.layers.{layer}.mlp.experts.{e}.{proj}")).unwrap()).collect()
    };
    let (g, u, dn) = (load("gate_proj"), load("up_proj"), load("down_proj"));
    for e in 0..d.experts {
        for (j, grp) in [&g[e], &u[e], &dn[e]].into_iter().enumerate() {
            assert_eq!(grp.group.codebook, Codebook::Mul1, "layer {layer} expert {e}: mul1 marker");
            if let Some(k) = ktab {
                assert_eq!(grp.group.bits.twice() as i32, 2 * k[e * 3 + j], "layer {layer} expert {e} proj {j}: K against the golden's ktab");
            }
        }
    }
    MoeExperts::from_groups(&g, &u, &dn, d).unwrap()
}

/// Layers 12 (three bands: 107, 17 and 4 experts), 22 (three: 125, 2 and a 1-expert all-5-bit band) and 23 (two: 127 and a 1-expert band with
/// a 5-bit down beside 4-bit gate and up) of the real pack, at the Mini's shape: decode and prefill over bands against the oracle's expert FFN
/// on the golden's inputs and route (cosine >= 0.9999 and max error <= 3% of the row RMS, the Small's gate), the unweighted pairs of three rows
/// too; decode == prefill bit for bit; and a row of the 300-row batch cycling the golden's rows equals the same row alone.
#[test]
fn real_mini_layers_equal_the_oracle() {
    gpu!();
    if pk::pack().is_none() {
        eprintln!("REXL3_INKLING2_LOOP_DIR and REXL3_INKLING2_DIR unset (or no pack there): not run");
        return;
    }
    let st = Stream::new().unwrap();
    let d = mini_dims();
    for layer in [12usize, 22, 23] {
        let g = golden(layer);
        assert_eq!(g.ktab.len(), d.experts * 3);
        let ex = real_bank(layer, Some(&g.ktab));
        let desc = ex.bands_desc();
        eprintln!("layer {layer}: bands (gate/up bits, down bits, experts) = {:?}", desc.iter().map(|b| (b.0, b.1, b.3.len())).collect::<Vec<_>>());
        let covered: std::collections::BTreeSet<usize> = (0..g.rows * d.topk)
            .map(|p| desc.iter().position(|b| b.3.contains(&(g.pick[p] as usize))).unwrap())
            .collect();
        assert_eq!(covered.len(), desc.len(), "layer {layer}: the golden's route touches every band");
        let mut s = Scratch::new(&d, 300);
        set_mode(&mut s, (true, true));
        let dec = decode(&ex, &mut s, &g.x, &g.pick, &g.wts, g.rows, true, &st);
        let pf = prefill(&ex, &mut s, &g.x, &g.pick, &g.wts, g.rows, &st);
        same_bits(&format!("layer {layer}: prefill == decode (out)"), &pf.out, &dec.out);
        same_bits(&format!("layer {layer}: prefill == decode (pairs)"), &pf.pairs, &dec.pairs);
        for (name, want) in [("exact", &g.out_exact), ("fp16in", &g.out_fp16in)] {
            let (cos, worst) = closeness(&dec.out, want, d.hidden);
            eprintln!("layer {layer} vs the oracle ({name}): cosine {cos:.7}, max error {worst:.4} of the row RMS");
            assert!(cos >= 0.9999 && worst <= 0.03, "layer {layer} ({name}): cosine {cos}, max error {worst}");
        }
        let n_y = g.y_rows.len();
        for (i, &t) in g.y_rows.iter().enumerate() {
            let t = t as usize;
            let got = &dec.pairs[t * d.topk * d.hidden..(t + 1) * d.topk * d.hidden];
            let want = &g.y_exact[i * d.topk * d.hidden..(i + 1) * d.topk * d.hidden];
            let (cos, worst) = closeness(got, want, d.hidden);
            eprintln!("layer {layer} row {t}: the {} pairs' y vs the oracle: cosine {cos:.7}, max error {worst:.4} of the pair RMS", d.topk);
            assert!(cos >= 0.9999 && worst <= 0.03, "layer {layer} row {t} pairs: cosine {cos}, max error {worst}");
        }
        assert!(n_y > 0);
        // 300 rows cycling the golden's: prefill tiles of many rows an expert; each row equals the golden row's decode output
        let big = 300;
        let cyc = |v: &[f64], w: usize| -> Vec<f64> { (0..big * w).map(|i| v[i % (g.rows * w)]).collect() };
        let xb = cyc(&g.x, d.hidden);
        let pick: Vec<i32> = (0..big * d.topk).map(|i| g.pick[i % (g.rows * d.topk)]).collect();
        let wts: Vec<f32> = (0..big * d.topk).map(|i| g.wts[i % (g.rows * d.topk)]).collect();
        let bd = decode(&ex, &mut s, &xb, &pick, &wts, big, false, &st);
        let bp = prefill(&ex, &mut s, &xb, &pick, &wts, big, &st);
        same_bits(&format!("layer {layer}: 300 rows prefill == decode"), &bp.out, &bd.out);
        for t in 0..big {
            let r = t % g.rows;
            assert!(
                bd.out[t * d.hidden..(t + 1) * d.hidden].iter().zip(&dec.out[r * d.hidden..(r + 1) * d.hidden]).all(|(a, b)| a.to_bits() == b.to_bits()),
                "layer {layer}: row {t} of the batch != golden row {r} alone"
            );
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------
// the cost of a decode token over bands (audit UNKNOWN 2)

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

/// `nvidia-smi`'s SM clock, the clock ceiling, the application graphics clock, the power draw and the GPU utilisation right now (the bench
/// samples it while it measures; whether a clock lock is in force is the node's setting, not this test's).
fn sm_clock() -> String {
    std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=clocks.sm,clocks.max.sm,clocks.applications.graphics,power.draw,utilization.gpu", "--format=csv,noheader"])
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_else(|e| format!("nvidia-smi: {e}"))
}

/// MoE time a decode token, a one-band layer against a layer of two and three bands, CUDA events, L2 flushed before each call, 200 calls of
/// different random routing, eager and as a graph replay. Layers: synthetic at the Mini's shape (one band: every expert (4, 4); three bands: the
/// Mini's classes in layer 12's mix) and, with the pack, the real layers 0 (one band), 23 (two) and 12 (three) with the real weights.
#[test]
fn bench_decode_cost_of_bands() {
    gpu!();
    if std::env::var_os("REXL3_MOE_BENCH").is_none() {
        eprintln!("REXL3_MOE_BENCH unset: not run");
        return;
    }
    let st = Stream::new().unwrap();
    let d = mini_dims();
    let flush = DevBuf::zeroed(256 << 20).unwrap();
    let mut flush_out = DevBuf::zeroed(16).unwrap();
    let t = EventTimer::new(2).unwrap();
    let mut banks: Vec<(String, MoeExperts)> = Vec::new();
    {
        let gs: Vec<Groups> = CLASSES.iter().enumerate().map(|(i, &c)| groups(&d, c, Codebook::Mul1, 80 + i as u64)).collect();
        banks.push(("synthetic 1 band (4,4,4)".into(), uniform_bank(&d, &gs[0])));
        banks.push(("synthetic 3 bands".into(), mixed_bank(&d, &gs, &layout(d.experts, false))));
    }
    if pk::pack().is_some() {
        for layer in [0usize, 23, 22, 12] {
            let ex = real_bank(layer, None);
            banks.push((format!("real layer {layer}"), ex));
        }
    }
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let sampler = {
        let stop = stop.clone();
        std::thread::spawn(move || {
            let mut v = Vec::new();
            while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                v.push(sm_clock());
                std::thread::sleep(std::time::Duration::from_millis(500));
            }
            v
        })
    };
    let mut r = Rng(90);
    for (name, ex) in &banks {
        let bands: Vec<(usize, usize, usize)> = ex.bands_desc().iter().map(|b| (b.0, b.1, b.3.len())).collect();
        for rows in [1usize, 4] {
            let mut s = Scratch::new(&d, rows);
            let x = up_bf16(&rand_bf16(&mut r, rows * d.hidden, 1.5));
            let (pick0, wts0) = picks(&mut r, rows, &d, None, false);
            let (mut pb, wb) = (up(&pick0), up(&wts0));
            let mut o = DevBuf::zeroed(rows * d.hidden * 4).unwrap();
            let g = Graph::capture(&st, || ex.run_softcap_bands(&x, rows, &pb, &wb, ACT, false, &mut s.dec, &mut s.os, &mut o, &st))
                .map_err(|_| "capture")
                .unwrap();
            let (mut eager, mut graph) = (Vec::new(), Vec::new());
            for it in 0..210 {
                let (pick, _) = picks(&mut r, rows, &d, None, false);
                st.sync().unwrap();
                pb.upload(&pick).unwrap();
                for replay in [false, true] {
                    gb_cuda::moe::read_probe(&flush, 256 << 20, &mut flush_out, &st).unwrap();
                    t.record(0, &st).unwrap();
                    if replay {
                        g.launch(&st).unwrap();
                    } else {
                        ex.run_softcap_bands(&x, rows, &pb, &wb, ACT, false, &mut s.dec, &mut s.os, &mut o, &st).unwrap();
                    }
                    t.record(1, &st).unwrap();
                    if it >= 10 {
                        let ms = t.ms(0, 1).unwrap() as f64;
                        if replay { graph.push(ms * 1000.0) } else { eager.push(ms * 1000.0) }
                    }
                }
            }
            let (e50, g50) = (median(&mut eager), median(&mut graph));
            let (e_min, g_min) = (eager[0], graph[0]);
            println!(
                "BENCH {name} bands {bands:?} rows {rows}: eager median {e50:.1} us (min {e_min:.1}), graph replay median {g50:.1} us (min {g_min:.1}), 200 calls"
            );
        }
    }
    stop.store(true, std::sync::atomic::Ordering::Relaxed);
    let samples = sampler.join().unwrap();
    println!("BENCH SM clock samples taken while measuring (clocks.sm, clocks.max.sm, clocks.applications.graphics, power.draw, utilization.gpu): {samples:?}");
}

// ---------------------------------------------------------------------------------------------------------------------------------
// the cost of a prefill chunk's MoE layer

/// Milliseconds of one 4,096-row chunk's routed experts (`run_prefill_softcap_bands`, the engine's plan modes) on the real layers of the pack
/// (`REXL3_PF_LAYERS`, default 0, 12, 17 and 22), CUDA events, L2 flushed before each call, the median of `REXL3_PF_ITERS` (default 9) calls of different
/// random routing (every expert about equally often: the least skewed case; a real prompt skews it) and the rate in useful TFLOP/s (3 matrices of
/// 2 x 2,304 x 1,152 flops a pick). Needs `REXL3_MOE_BENCH=1` and the pack. Lines start with `BENCH_PF`.
#[test]
fn bench_prefill_layers() {
    gpu!();
    if std::env::var_os("REXL3_MOE_BENCH").is_none() || pk::pack().is_none() {
        eprintln!("REXL3_MOE_BENCH or the pack unset: not run");
        return;
    }
    let st = Stream::new().unwrap();
    let d = mini_dims();
    let rows_list: Vec<usize> = std::env::var("REXL3_PF_ROWS")
        .ok()
        .map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect())
        .unwrap_or_else(|| vec![4096]);
    let max_rows = *rows_list.iter().max().unwrap();
    let iters = std::env::var("REXL3_PF_ITERS").ok().and_then(|v| v.parse().ok()).unwrap_or(9usize);
    let layers: Vec<usize> = std::env::var("REXL3_PF_LAYERS")
        .ok()
        .map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect())
        .unwrap_or_else(|| vec![0, 12, 17, 22]);
    let flush = DevBuf::zeroed(256 << 20).unwrap();
    let mut flush_out = DevBuf::zeroed(16).unwrap();
    let t = EventTimer::new(2).unwrap();
    let mut r = Rng(91);
    let x = up_bf16(&rand_bf16(&mut r, max_rows * d.hidden, 1.5));
    let mut s = Scratch::new(&d, max_rows);
    set_mode(&mut s, (true, true));
    let mut o = DevBuf::zeroed(max_rows * d.hidden * 4).unwrap();
    for layer in layers {
      let ex = real_bank(layer, None);
      let bands: Vec<(usize, usize, usize)> = ex.bands_desc().iter().map(|b| (b.0, b.1, b.3.len())).collect();
      for &rows in &rows_list {
        let flops = rows as f64 * d.topk as f64 * 3.0 * 2.0 * d.hidden as f64 * d.inter as f64;
        let (pick, wts) = picks(&mut r, rows, &d, None, false);
        let (pb, wb) = (up(&pick), up(&wts));
        let mut ms = Vec::new();
        for it in 0..iters + 2 {
            gb_cuda::moe::read_probe(&flush, 256 << 20, &mut flush_out, &st).unwrap();
            t.record(0, &st).unwrap();
            ex.run_prefill_softcap_bands(&x, rows, &pb, &wb, ACT, &mut s.pf, &mut s.os, &mut o, &st).unwrap();
            t.record(1, &st).unwrap();
            if it >= 2 {
                ms.push(t.ms(0, 1).unwrap() as f64);
            }
        }
        let med = median(&mut ms);
        let out = dl::<f32>(&o, rows * d.hidden, &st);
        let h = out.iter().fold(0xcbf29ce484222325u64, |h, v| (h ^ v.to_bits() as u64).wrapping_mul(0x100000001b3));
        println!(
            "BENCH_PF layer {layer} bands {bands:?} rows {rows}: median {med:.3} ms (min {:.3}), {:.1} useful TFLOP/s, out fnv {h:016x}",
            ms[0],
            flops / med / 1e9
        );
      }
    }
}

/// A bank built into an arena (the loader's `from_groups_arena`: one carve per tensor, 256-byte aligned, blocks shared by the layers) is the
/// bank `from_groups` builds: the same bands with the same members (so the same `local_of`), and the same bits from the decode chain, the
/// prefill chain and the pairs, on a mixed layer with a one-expert band and at the Mini's widths.
#[test]
fn an_arena_bank_equals_the_from_groups_bank() {
    gpu!();
    let st = Stream::new().unwrap();
    for (d, tiny, rows) in [(small_dims(), false, 5usize), (small_dims(), true, 3), (mini_dims(), false, 4)] {
        let gs: Vec<Groups> = CLASSES.iter().enumerate().map(|(i, &c)| groups(&d, c, Codebook::Mul1, 90 + i as u64)).collect();
        let class_of = layout(d.experts, tiny);
        let plain = mixed_bank(&d, &gs, &class_of);
        let pick = |f: fn(&Groups) -> &Vec<LoadedGroup>| -> Vec<LoadedGroup> { (0..d.experts).map(|e| f(&gs[class_of[e]])[e].clone()).collect() };
        // a small block size makes the carves spill over several blocks, like a layer after layer of the real pack
        let arena = gb_cuda::arena::Arena::new(8 << 20);
        let arena_bank = MoeExperts::from_groups_arena(&pick(|g| &g.0), &pick(|g| &g.1), &pick(|g| &g.2), d, &arena).unwrap();
        assert_eq!(plain.bands_desc(), arena_bank.bands_desc(), "the bands (widths, codebook, members) of the arena bank");
        let mut r = Rng(555);
        let mut s = Scratch::new(&d, rows);
        set_mode(&mut s, (true, true));
        for hot in [false, true] {
            let x = rand_bf16(&mut r, rows * d.hidden, 1.5);
            let (pk, wts) = picks(&mut r, rows, &d, None, hot);
            let a = decode(&plain, &mut s, &x, &pk, &wts, rows, true, &st);
            let b = decode(&arena_bank, &mut s, &x, &pk, &wts, rows, true, &st);
            same_bits("decode out", &a.out, &b.out);
            same_bits("decode pairs", &a.pairs, &b.pairs);
            let a = prefill(&plain, &mut s, &x, &pk, &wts, rows, &st);
            let b = prefill(&arena_bank, &mut s, &x, &pk, &wts, rows, &st);
            same_bits("prefill out", &a.out, &b.out);
            same_bits("prefill pairs", &a.pairs, &b.pairs);
        }
        eprintln!("arena bank == from_groups bank (hidden {}, {} experts, tiny bands {tiny}, {rows} rows)", d.hidden, d.experts);
    }
}
