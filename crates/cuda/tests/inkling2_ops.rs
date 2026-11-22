//! Inkling 2's non-attention op kernels (`gb_cuda::inkling2`): the bf16-input linear, the fp32 router, the AttnRes mix, the short conv
//! and the vocabulary-parallel unembed tail. Each is checked against its float64 CPU reference (`inkling2::reference`, the oracle's
//! formulas) by tolerance, for row invariance (a row's bits at every row count, kernel and batch), graph == eager, and against the
//! committed golden hashes (`testdata/gpu/golden_inkling2_ops.txt`; `REXL3_GOLDEN_OUT=FILE` rewrites them). With `REXL3_INKLING2_ORACLE`
//! (a directory written by `testdata/inkling2/oracle_ops_fixtures.py` over the real pack) the kernels are also checked on the real
//! weights against the oracle's own outputs.
//!
//!     cargo test --release -p gb-cuda --test inkling2_ops -- --test-threads=1
//!     cargo test --release -p gb-cuda --test inkling2_ops -- --ignored --nocapture bench_      # timings
#![cfg(not(gb_no_cuda))]
#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]
mod common;
mod inkling2_support;

use inkling2_support as pk;

use common::*;
use gb_cuda::graph::Graph;
use gb_cuda::inkling2::conv::{commit, commit_layers, layer_table, row_descs, CommitDesc, ConvIn, Residual, RowDesc, ShortConv};
use gb_cuda::inkling2::linear::{
    dequantize_into, linear, linear_fp8, linear_with, segments, DequantCache, Fp8Linear, LinKernel, LinOut, Weight,
};
use gb_cuda::inkling2::mix::{mix, prescale_query};
use gb_cuda::inkling2::mxfp8;
use gb_cuda::inkling2::reference as rf;
use gb_cuda::inkling2::router::Router;
use gb_cuda::inkling2::vocab::{exch_bytes, topk_local, topk_merge, unembed, Shard};
use gb_cuda::inkling2::{EXPERTS, HIDDEN, ROUTE_SCALE, TOPK, VOCAB_VALID};
use gb_cuda::moe::EventTimer;
use gb_cuda::num::{bf16_to_f32, f32_to_bf16};
use gb_cuda::{device_available, DevBuf, Stream};

macro_rules! gpu {
    () => {
        if !device_available() {
            eprintln!("no CUDA device: not run");
            return;
        }
    };
}

// ---------------------------------------------------------------------------------------------------------------------------------
// helpers

fn normal(r: &mut Rng) -> f64 {
    let (a, b) = ((r.next_u64() >> 11) as f64 / (1u64 << 53) as f64, (r.next_u64() >> 11) as f64 / (1u64 << 53) as f64);
    (-2.0 * a.max(1e-300).ln()).sqrt() * (2.0 * std::f64::consts::PI * b).cos()
}

fn rand_bf16(r: &mut Rng, n: usize, scale: f64) -> Vec<f64> {
    (0..n).map(|_| rf::bf16(scale * normal(r))).collect()
}

fn bits(v: &[f64]) -> Vec<u16> {
    v.iter().map(|&x| f32_to_bf16(x as f32)).collect()
}

fn up_bf16(v: &[f64]) -> DevBuf {
    DevBuf::from_slice(&bits(v)).unwrap()
}

fn up_f32(v: &[f64]) -> DevBuf {
    DevBuf::from_slice(&v.iter().map(|&x| x as f32).collect::<Vec<f32>>()).unwrap()
}

fn up<T: Copy>(v: &[T]) -> DevBuf {
    DevBuf::from_slice(v).unwrap()
}

fn dl_bf16(b: &DevBuf, n: usize, st: &Stream) -> Vec<f64> {
    st.sync().unwrap();
    let v: Vec<u16> = b.to_vec().unwrap();
    v[..n].iter().map(|&x| bf16_to_f32(x) as f64).collect()
}

fn dl_f32(b: &DevBuf, n: usize, st: &Stream) -> Vec<f64> {
    st.sync().unwrap();
    let v: Vec<f32> = b.to_vec().unwrap();
    v[..n].iter().map(|&x| x as f64).collect()
}

fn dl_raw<T: Copy + Default>(b: &DevBuf, n: usize, st: &Stream) -> Vec<T> {
    st.sync().unwrap();
    let v: Vec<T> = b.to_vec().unwrap();
    v[..n].to_vec()
}

/// The spacing of bf16 values at |x| (the smallest normal's below it).
fn ulp_bf16(x: f64) -> f64 {
    let a = x.abs().max(f32::MIN_POSITIVE as f64);
    2f64.powi(a.log2().floor() as i32 - 7)
}

/// (largest |got - want| beyond `floor(i)` in bf16 steps of want, fraction of elements that differ at all). The floor is the fp32
/// summation's own error scale (a value that cancels to near zero has bf16 steps far below it).
fn bf16_steps(got: &[f64], want: &[f64], floor: impl Fn(usize) -> f64) -> (f64, f64) {
    assert_eq!(got.len(), want.len());
    let (mut mx, mut ne) = (0f64, 0usize);
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        if g != w {
            ne += 1;
            mx = mx.max(((g - w).abs() - floor(i)).max(0.0) / ulp_bf16(w));
        }
    }
    (mx, ne as f64 / got.len().max(1) as f64)
}

fn no_floor(_: usize) -> f64 {
    0.0
}

fn hash_bytes<T: Copy>(v: &[T]) -> u64 {
    let b = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) };
    gb_exl3::fnv1a(b.iter().copied())
}

fn same_bits<T: Copy + PartialEq + std::fmt::Debug>(what: &str, a: &[T], b: &[T]) {
    assert_eq!(a.len(), b.len(), "{what}: length");
    if let Some(i) = a.iter().zip(b).position(|(x, y)| x != y) {
        panic!("{what}: element {i} differs: {:?} vs {:?}", a[i], b[i]);
    }
}

fn oracle_dir() -> Option<std::path::PathBuf> {
    std::env::var_os("REXL3_INKLING2_ORACLE").map(std::path::PathBuf::from).filter(|d| d.join("lin_y.npy").exists())
}

fn fx(dir: &std::path::Path, name: &str) -> (Vec<usize>, Vec<f64>) {
    let n = read_npy(&dir.join(format!("{name}.npy")));
    let v = match n.dtype.as_str() {
        "<i4" | "<i8" => n.to_i64().into_iter().map(|x| x as f64).collect(),
        _ => n.to_f32().into_iter().map(|x| x as f64).collect(),
    };
    (n.shape, v)
}

// ---------------------------------------------------------------------------------------------------------------------------------
// bf16-input linear

fn lin_ref(x: &[f64], w: &[f64], m: usize, k: usize, n: usize) -> (Vec<f64>, Vec<f64>) {
    let y = rf::linear(x, w, m, k, n);
    let abs: Vec<f64> =
        rf::linear(&x.iter().map(|v| v.abs()).collect::<Vec<_>>(), &w.iter().map(|v| v.abs()).collect::<Vec<_>>(), m, k, n);
    (y, abs)
}

/// fp32 output within 1e-6 of the sum of |x w| (the fp32 accumulation's error scale; measured ~1e-7) and bf16 output within one bf16
/// step of the rounded float64 sum, on the Inkling shapes (q / gate rows of a rank, sink, wo) at decode and prefill row counts.
#[test]
fn linear_equals_the_float64_reference() {
    gpu!();
    let st = Stream::new().unwrap();
    let mut r = Rng(11);
    for &(m, k, n) in
        &[(1usize, 4608usize, 1536usize), (8, 4608, 192), (13, 4608, 12), (70, 1536, 4608), (130, 4608, 384), (3, 96, 40)]
    {
        let x = rand_bf16(&mut r, m * k, 1.0);
        let w = rand_bf16(&mut r, n * k, 0.02);
        let (want, abs) = lin_ref(&x, &w, m, k, n);
        let (xd, wd) = (up_bf16(&x), up_bf16(&w));
        let mut y32 = DevBuf::zeroed(m * n * 4).unwrap();
        linear(&xd, k, &wd, &mut y32, n, m, k, n, LinOut::F32, &st).unwrap();
        let got = dl_f32(&y32, m * n, &st);
        let worst = got.iter().zip(&want).zip(&abs).map(|((g, w), a)| (g - w).abs() / a.max(1e-30)).fold(0f64, f64::max);
        assert!(worst < 1e-6, "m={m} k={k} n={n}: fp32 error {worst:e} of sum |x w|");
        let mut yb = DevBuf::zeroed(m * n * 2).unwrap();
        linear(&xd, k, &wd, &mut yb, n, m, k, n, LinOut::Bf16, &st).unwrap();
        let (steps, frac) =
            bf16_steps(&dl_bf16(&yb, m * n, &st), &want.iter().map(|&v| rf::bf16(v)).collect::<Vec<_>>(), |i| 1e-6 * abs[i]);
        assert!(steps <= 1.0 && frac < 0.01, "m={m} k={k} n={n}: bf16 {steps} steps, {frac} differ");
        let mut yr = DevBuf::zeroed(m * n * 4).unwrap();
        linear(&xd, k, &wd, &mut yr, n, m, k, n, LinOut::F32OfBf16, &st).unwrap();
        same_bits("F32OfBf16 == bf16(F32)", &dl_f32(&yr, m * n, &st), &got.iter().map(|&v| rf::bf16(v)).collect::<Vec<_>>());
        eprintln!(
            "m={m:4} k={k:5} n={n:5}: segments {}, fp32 err {worst:.2e} of sum|xw|, bf16 differs {:.4}%",
            segments(k),
            frac * 100.0
        );
    }
}

/// A row's bits do not depend on the row count, the kernel (narrow / wide), its neighbours or the output mode's other columns: every
/// row of a 200-row batch equals that row run alone, in both kernels, in every mode.
#[test]
fn linear_rows_are_invariant_across_row_counts_and_kernels() {
    gpu!();
    let st = Stream::new().unwrap();
    let mut r = Rng(12);
    // k: 4,608 (8 segments of 576), 1,536 (2 of 768), 2,304 (4 of 576): the staged wide kernel's shapes; 1,568 (one segment of 1,568, not a
    // multiple of 64): the first wide kernel's
    // m = 1,157 is 10 row blocks: a full group of 8 and a tail of 2 in the wide kernels' block order (`wide_block`), against the narrow kernels, which
    // have no such order; the others are a single partial group
    for (m, k, n) in [
        (200usize, 4608usize, 200usize),
        (150, 1536, 100),
        (140, 2304, 70),
        (130, 1568, 90),
        (1157, 4608, 200),
        (1157, 1536, 130),
    ] {
        let x = rand_bf16(&mut r, m * k, 2.0);
        let w = rand_bf16(&mut r, n * k, 0.03);
        let (xd, wd) = (up_bf16(&x), up_bf16(&w));
        for out in [
            LinOut::Bf16,
            LinOut::F32,
            LinOut::F32OfBf16,
            LinOut::F32Softcap { cap: 30.0, col_base: VOCAB_VALID - 150, valid: VOCAB_VALID },
        ] {
            let sz = if out == LinOut::Bf16 { 2 } else { 4 };
            let run = |rows: std::ops::Range<usize>, kern: LinKernel| -> Vec<u8> {
                let mm = rows.len();
                let xs = xd.subview(rows.start * k * 2, mm * k * 2);
                let mut y = DevBuf::zeroed(mm * n * sz).unwrap();
                linear_with(&xs, k, &wd, &mut y, n, mm, k, n, out, kern, &st).unwrap();
                dl_raw::<u8>(&y, mm * n * sz, &st)
            };
            let wide = run(0..m, LinKernel::Wide);
            let tag = format!("{out:?} m={m} k={k} n={n}");
            same_bits(&format!("{tag}: narrow == wide"), &run(0..m, LinKernel::Narrow), &wide);
            same_bits(&format!("{tag}: thin narrow == wide"), &run(0..m, LinKernel::NarrowThin), &wide);
            same_bits(&format!("{tag}: first wide kernel == wide"), &run(0..m, LinKernel::WideV1), &wide);
            for (a, b) in [(0usize, 1usize), (7, 8), (17, 30), (63, 128), (m - 71, m), (m - 1, m)] {
                for kern in [LinKernel::Narrow, LinKernel::NarrowThin, LinKernel::Wide, LinKernel::WideV1, LinKernel::Auto] {
                    same_bits(&format!("{tag}: rows {a}..{b} {kern:?}"), &run(a..b, kern), &wide[a * n * sz..b * n * sz]);
                }
            }
        }
    }
}

/// Stacking weights changes no output column: the fused `[q-side (3,276) | 4 zero rows | k (256) | v (256)]` projection of a local layer
/// (`REXL3_INKLING2_FUSE_KV`) equals its three separate launches, column for column, bit for bit, at decode and prefill row counts, in every
/// kernel choice (the narrow and thin kernels at decode, the wide kernels in prefill, and the automatic pick, which differs between the two
/// layouts because it depends on the column count).
#[test]
fn linear_columns_are_invariant_under_stacking() {
    gpu!();
    let st = Stream::new().unwrap();
    let mut r = Rng(31);
    let (k, nq, pad, nk) = (4608usize, 3276usize, 4usize, 256usize);
    let ld_q = nq + pad;
    let n_all = ld_q + 2 * nk;
    let wq = rand_bf16(&mut r, nq * k, 0.03);
    let wk = rand_bf16(&mut r, nk * k, 0.03);
    let wv = rand_bf16(&mut r, nk * k, 0.03);
    let mut all = wq.clone();
    all.extend(std::iter::repeat(0.0).take(pad * k));
    all.extend(wk.iter().copied());
    all.extend(wv.iter().copied());
    let (wq_d, wk_d, wv_d, all_d) = (up_bf16(&wq), up_bf16(&wk), up_bf16(&wv), up_bf16(&all));
    for m in [1usize, 5, 8, 16, 17, 130, 1157] {
        let xd = up_bf16(&rand_bf16(&mut r, m * k, 2.0));
        for kern in [LinKernel::Auto, LinKernel::Narrow, LinKernel::NarrowThin, LinKernel::Wide, LinKernel::WideV1] {
            let run = |w: &DevBuf, n: usize| -> Vec<u8> {
                let mut y = DevBuf::zeroed(m * n * 2).unwrap();
                linear_with(&xd, k, w, &mut y, n, m, k, n, LinOut::Bf16, kern, &st).unwrap();
                dl_raw::<u8>(&y, m * n * 2, &st)
            };
            let (fused, yq, yk, yv) = (run(&all_d, n_all), run(&wq_d, nq), run(&wk_d, nk), run(&wv_d, nk));
            for i in 0..m {
                let row = &fused[i * n_all * 2..(i + 1) * n_all * 2];
                assert!(row[..nq * 2] == yq[i * nq * 2..(i + 1) * nq * 2], "m={m} {kern:?} row {i}: q-side columns differ");
                assert!(
                    row[ld_q * 2..(ld_q + nk) * 2] == yk[i * nk * 2..(i + 1) * nk * 2],
                    "m={m} {kern:?} row {i}: k columns differ"
                );
                assert!(row[(ld_q + nk) * 2..] == yv[i * nk * 2..(i + 1) * nk * 2], "m={m} {kern:?} row {i}: v columns differ");
            }
        }
    }
}

/// Every e4m3 code at every stored scale: the dequantizing kernel returns the bf16 bits the host's `mxfp8::dequantize` computes (the kernel's bit trick
/// and its bf16 fma are exact: subnormal codes, the largest code and the -0 code included).
#[test]
fn mxfp8_dequantize_kernel_is_exact_for_every_code_at_every_scale() {
    gpu!();
    let st = Stream::new().unwrap();
    let (n, k) = ((mxfp8::E_MAX - mxfp8::E_MIN + 1) as usize, 256usize);
    let mut q = vec![0u8; n * k];
    let mut s = vec![0u8; n * k / 32];
    for row in 0..n {
        for kk in 0..k {
            let c = kk as u8;
            q[row * k + mxfp8::q_offset(kk)] = if c & 0x7F == 0x7F { c & 0xFE } else { c };
            // the NaN codes are never stored
        }
        s[row * k / 32..(row + 1) * k / 32].fill((mxfp8::E_MIN as usize + row) as u8);
    }
    let p = mxfp8::Packed { q, s, n, k, elem: mxfp8::Elem::E4m3 };
    let w = Fp8Linear::new(&p).unwrap();
    let mut out = DevBuf::zeroed(n * k * 2).unwrap();
    dequantize_into(&w, &mut out, &st).unwrap();
    same_bits("dequantize kernel", &dl_raw::<u16>(&out, n * k, &st), &mxfp8::dequantize(&p));
}

/// The FP8 linear is the bf16 linear on the dequantized weights, bit for bit, at decode and prefill row counts and in every output mode; the
/// dequantizing kernel (the prefill route: dequantize, then the wide kernels) writes those weights exactly.
#[test]
fn mxfp8_linear_equals_the_bf16_linear_on_the_dequantized_weights() {
    gpu!();
    let st = Stream::new().unwrap();
    let mut r = Rng(61);
    for (k, n) in [(4608usize, 200usize), (1536, 100), (2304, 70), (768, 30)] {
        let packed = mxfp8::quantize(&bits(&rand_bf16(&mut r, n * k, 0.03)), n, k);
        let deq = mxfp8::dequantize(&packed);
        let (fp8, wd) = (Fp8Linear::new(&packed).unwrap(), up(&deq));
        let mut scratch = DevBuf::zeroed(n * k * 2).unwrap();
        dequantize_into(&fp8, &mut scratch, &st).unwrap();
        same_bits(&format!("k={k} n={n}: dequantize kernel"), &dl_raw::<u16>(&scratch, n * k, &st), &deq);
        for m in [1usize, 3, 8, 16, 17, 64, 65, 130] {
            let xd = up_bf16(&rand_bf16(&mut r, m * k, 2.0));
            for out in [
                LinOut::Bf16,
                LinOut::F32,
                LinOut::F32OfBf16,
                LinOut::F32Softcap { cap: 30.0, col_base: VOCAB_VALID - 150, valid: VOCAB_VALID },
            ] {
                let sz = if out == LinOut::Bf16 { 2 } else { 4 };
                let mut y8 = DevBuf::zeroed(m * n * sz).unwrap();
                linear_fp8(&xd, k, &fp8, &mut y8, n, m, out, &st).unwrap();
                let got = dl_raw::<u8>(&y8, m * n * sz, &st);
                for kern in [LinKernel::Auto, LinKernel::NarrowThin, LinKernel::Wide] {
                    let mut yb = DevBuf::zeroed(m * n * sz).unwrap();
                    linear_with(&xd, k, &wd, &mut yb, n, m, k, n, out, kern, &st).unwrap();
                    same_bits(
                        &format!("{out:?} m={m} k={k} n={n}: fp8 narrow == bf16 {kern:?}"),
                        &got,
                        &dl_raw::<u8>(&yb, m * n * sz, &st),
                    );
                }
            }
        }
    }
}

/// The prefill's route through the cache: a slot is filled by the first weight asked for, reused for the next launches of it, refilled when another
/// weight takes its place and again when the first returns; at most 64 rows and bf16 weights bypass it. Every launch equals the bf16 linear on the
/// dequantized weights; the unembed-style narrow call equals it at any row count.
#[test]
fn dequant_cache_serves_prefill_rows_and_refills_between_weights() {
    gpu!();
    let st = Stream::new().unwrap();
    let mut r = Rng(62);
    let (k, n) = (4608usize, 150usize);
    let mk = |r: &mut Rng| {
        let p = mxfp8::quantize(&bits(&rand_bf16(r, n * k, 0.03)), n, k);
        let host = mxfp8::dequantize(&p);
        (Weight::Fp8(Fp8Linear::new(&p).unwrap()), up(&host), host)
    };
    let ((wa, da, _), (wb, db, host_b)) = (mk(&mut r), mk(&mut r));
    let wbf = Weight::Bf16(up(&host_b));
    let mut cache = DequantCache::new(&[n * k * 2, 64]).unwrap();
    assert_eq!(cache.bytes(), n * k * 2 + 64);
    for (m, w, deq, tag) in [
        (130usize, &wa, &da, "A"),
        (130, &wa, &da, "A again (the slot is reused)"),
        (257, &wa, &da, "A, other rows"),
        (130, &wb, &db, "B (refill)"),
        (130, &wa, &da, "A (refill)"),
        (8, &wb, &db, "B at 8 rows (narrow, the slot untouched)"),
        (130, &wa, &da, "A (still in the slot after the narrow call)"),
        (130, &wbf, &db, "bf16 weights (the slot untouched)"),
        (130, &wa, &da, "A (still in the slot after the bf16 call)"),
    ] {
        let xd = up_bf16(&rand_bf16(&mut r, m * k, 2.0));
        let mut got = DevBuf::zeroed(m * n * 4).unwrap();
        cache.linear(0, &xd, k, w, &mut got, n, m, k, n, LinOut::F32, &st).unwrap();
        let mut want = DevBuf::zeroed(m * n * 4).unwrap();
        linear_with(&xd, k, deq, &mut want, n, m, k, n, LinOut::F32, LinKernel::Wide, &st).unwrap();
        same_bits(tag, &dl_raw::<u8>(&got, m * n * 4, &st), &dl_raw::<u8>(&want, m * n * 4, &st));
        let mut narrow = DevBuf::zeroed(m * n * 4).unwrap();
        w.linear_narrow(&xd, k, &mut narrow, n, m, k, n, LinOut::F32, &st).unwrap();
        same_bits(
            &format!("{tag}: narrow at {m} rows"),
            &dl_raw::<u8>(&narrow, m * n * 4, &st),
            &dl_raw::<u8>(&want, m * n * 4, &st),
        );
    }
    assert!(
        cache
            .linear(1, &up_bf16(&[0.0; 4608]), k, &wa, &mut DevBuf::zeroed(n * 4).unwrap(), n, 65, k, n, LinOut::F32, &st)
            .is_err(),
        "a slot too small"
    );
}

#[test]
fn linear_graph_replay_equals_eager() {
    gpu!();
    let st = Stream::new().unwrap();
    let mut r = Rng(13);
    for &(m, k, n) in &[(4usize, 4608usize, 1536usize), (300, 1536, 512)] {
        let (xd, wd) = (up_bf16(&rand_bf16(&mut r, m * k, 1.0)), up_bf16(&rand_bf16(&mut r, n * k, 0.02)));
        let mut eager = DevBuf::zeroed(m * n * 2).unwrap();
        linear(&xd, k, &wd, &mut eager, n, m, k, n, LinOut::Bf16, &st).unwrap();
        let mut y = DevBuf::zeroed(m * n * 2).unwrap();
        let g =
            Graph::capture(&st, || linear(&xd, k, &wd, &mut y, n, m, k, n, LinOut::Bf16, &st)).map_err(|_| "capture").unwrap();
        g.launch(&st).unwrap();
        same_bits("graph == eager", &dl_raw::<u16>(&y, m * n, &st), &dl_raw::<u16>(&eager, m * n, &st));
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------
// router

struct Routed {
    logits: Vec<f64>,
    pick: Vec<i32>,
    wts: Vec<f32>,
}

fn route_gpu(rt: &Router, x: &DevBuf, rows: usize, st: &Stream) -> Routed {
    let mut logits = DevBuf::zeroed(rt.logits_bytes(rows)).unwrap();
    let mut pick = DevBuf::zeroed(rows * rt.topk * 4).unwrap();
    let mut wts = DevBuf::zeroed(rows * rt.topk * 4).unwrap();
    rt.route(x, rows, &mut logits, &mut pick, &mut wts, None, st).unwrap();
    Routed {
        logits: dl_f32(&logits, rows * rt.experts, st),
        pick: dl_raw(&pick, rows * rt.topk, st),
        wts: dl_raw(&wts, rows * rt.topk, st),
    }
}

/// Compare a GPU routing with the float64 reference on the GPU's own logits: the picks are equal on every row whose selection margin
/// (8th - 9th score) exceeds 1e-6 (fp32 vs float64 sigmoid + bias), the weights within 4 fp32 ulps.
fn check_route(what: &str, g: &Routed, bias: &[f64], rows: usize) -> usize {
    let (idx, w, margin) = rf::route(&g.logits, bias, rows, EXPERTS, TOPK, ROUTE_SCALE as f64);
    let mut near = 0;
    for r in 0..rows {
        if margin[r] <= 1e-6 {
            near += 1;
            continue;
        }
        for j in 0..TOPK {
            let p = r * TOPK + j;
            assert_eq!(g.pick[p] as usize, idx[p], "{what}: row {r} slot {j} (margin {:e})", margin[r]);
            assert!(
                ((g.wts[p] as f64) - w[p]).abs() <= 4.0 * f32::EPSILON as f64 * w[p].abs(),
                "{what}: row {r} slot {j}: {} vs {}",
                g.wts[p],
                w[p]
            );
        }
    }
    near
}

#[test]
fn router_equals_the_float64_reference_and_breaks_ties_to_the_lower_index() {
    gpu!();
    let st = Stream::new().unwrap();
    let mut r = Rng(21);
    let gate = rand_bf16(&mut r, EXPERTS * HIDDEN, 0.02);
    let bias: Vec<f64> = (0..EXPERTS).map(|_| (0.05 * normal(&mut r)) as f32 as f64).collect();
    let rt = Router::new(&bits(&gate), &bias.iter().map(|&b| b as f32).collect::<Vec<_>>(), HIDDEN, TOPK, ROUTE_SCALE).unwrap();
    let rows = 64;
    let x = up_bf16(&rand_bf16(&mut r, rows * HIDDEN, 1.0));
    let g = route_gpu(&rt, &x, rows, &st);
    let near = check_route("random", &g, &bias, rows);
    eprintln!("{} rows, {near} near-ties skipped", rows);
    // exact ties: every logit equal and a flat bias -> experts 0..7; NaN logits count as -inf
    let flat = Router::new(&vec![0u16; EXPERTS * HIDDEN], &vec![0.0f32; EXPERTS], HIDDEN, TOPK, ROUTE_SCALE).unwrap();
    let tie = route_gpu(&flat, &up_bf16(&vec![1.0; HIDDEN]), 1, &st);
    assert_eq!(tie.pick, (0..TOPK as i32).collect::<Vec<_>>());
    assert!(tie.wts.iter().all(|&w| w == 1.0), "{:?}", tie.wts);
    let mut lg = vec![0.0f32; EXPERTS];
    lg[5] = f32::NAN;
    lg[300] = 3.0;
    lg[301] = 3.0;
    let mut pick = DevBuf::zeroed(TOPK * 4).unwrap();
    let mut wts = DevBuf::zeroed(TOPK * 4).unwrap();
    flat.select(&up(&lg), 1, &mut pick, &mut wts, None, &st).unwrap();
    assert_eq!(dl_raw::<i32>(&pick, TOPK, &st), vec![300, 301, 0, 1, 2, 3, 4, 6]);
}

#[test]
fn router_rows_are_invariant() {
    gpu!();
    let st = Stream::new().unwrap();
    let mut r = Rng(22);
    let gate = rand_bf16(&mut r, EXPERTS * HIDDEN, 0.02);
    let bias: Vec<f32> = (0..EXPERTS).map(|_| (0.05 * normal(&mut r)) as f32).collect();
    let rt = Router::new(&bits(&gate), &bias, HIDDEN, TOPK, ROUTE_SCALE).unwrap();
    let rows = 150;
    let xs = rand_bf16(&mut r, rows * HIDDEN, 1.0);
    let x = up_bf16(&xs);
    let all = route_gpu(&rt, &x, rows, &st);
    for (a, b) in [(0usize, 1usize), (5, 13), (64, 65), (100, 150)] {
        let part = route_gpu(&rt, &x.subview(a * HIDDEN * 2, (b - a) * HIDDEN * 2), b - a, &st);
        same_bits("pick", &part.pick, &all.pick[a * TOPK..b * TOPK]);
        same_bits(
            "wts",
            &part.wts.iter().map(|w| w.to_bits()).collect::<Vec<_>>(),
            &all.wts[a * TOPK..b * TOPK].iter().map(|w| w.to_bits()).collect::<Vec<_>>(),
        );
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------
// AttnRes mix

struct MixCase {
    n: usize,
    nq: usize,
    addend: bool,
}

fn mix_ref(src: &[Vec<f64>], ad: Option<&[f64]>, q: &[f64], gam: &[Vec<f64>], rows: usize, h: usize) -> Vec<Vec<f64>> {
    let nq = gam.len();
    let mut out = vec![vec![0.0; rows * h]; nq];
    for t in 0..rows {
        let mut last: Vec<f64> = src[src.len() - 1][t * h..(t + 1) * h].to_vec();
        if let Some(a) = ad {
            last.iter_mut().zip(&a[t * h..(t + 1) * h]).for_each(|(p, a)| *p = rf::f32r(*p + a));
        }
        let mut s: Vec<&[f64]> = src[..src.len() - 1].iter().map(|v| &v[t * h..(t + 1) * h]).collect();
        s.push(&last);
        let qs: Vec<&[f64]> = (0..nq).map(|j| &q[j * h..(j + 1) * h]).collect();
        let gs: Vec<&[f64]> = gam.iter().map(|g| g.as_slice()).collect();
        for (j, o) in rf::mix_row(&s, &qs, &gs, 1e-6).into_iter().enumerate() {
            out[j][t * h..(t + 1) * h].copy_from_slice(&o);
        }
    }
    out
}

fn mix_gpu(src: &[DevBuf], ad: Option<&DevBuf>, q: &DevBuf, gam: &[DevBuf], rows: usize, h: usize, st: &Stream) -> Vec<Vec<u16>> {
    let mut outs: Vec<DevBuf> = gam.iter().map(|_| DevBuf::zeroed(rows * h * 2).unwrap()).collect();
    let sr: Vec<&DevBuf> = src.iter().collect();
    let gr: Vec<&DevBuf> = gam.iter().collect();
    let mut or: Vec<&mut DevBuf> = outs.iter_mut().collect();
    mix(&sr, ad, q, &gr, &mut or, rows, h, h, h, st).unwrap();
    outs.iter().map(|o| dl_raw::<u16>(o, rows * h, st)).collect()
}

/// Within one bf16 step of the float64 mix + norm (fp32 sums over 4,608 columns vs float64), at 1..9 sources, 1 or 3 queries, with
/// and without the fp32 addend; a row alone, in a batch and in another order give the same bits.
#[test]
fn mix_equals_the_float64_reference_and_rows_are_invariant() {
    gpu!();
    let st = Stream::new().unwrap();
    let mut r = Rng(31);
    let (rows, h) = (9usize, HIDDEN);
    for case in [
        MixCase { n: 1, nq: 1, addend: false },
        MixCase { n: 2, nq: 3, addend: true },
        MixCase { n: 5, nq: 1, addend: true },
        MixCase { n: 9, nq: 3, addend: false },
    ] {
        let src: Vec<Vec<f64>> = (0..case.n).map(|i| rand_bf16(&mut r, rows * h, 0.5 + i as f64)).collect();
        let ad = case.addend.then(|| rand_bf16(&mut r, rows * h, 0.7));
        let qraw: Vec<f32> = (0..case.nq * h).map(|_| normal(&mut r) as f32).collect();
        let q: Vec<f64> = prescale_query(&qraw, h).iter().map(|&v| v as f64).collect();
        let gam: Vec<Vec<f64>> = (0..case.nq).map(|_| (0..h).map(|_| rf::bf16(1.0 + 0.2 * normal(&mut r))).collect()).collect();
        let want = mix_ref(&src, ad.as_deref(), &q, &gam, rows, h);
        let sd: Vec<DevBuf> = src.iter().map(|s| up_bf16(s)).collect();
        let add = ad.as_ref().map(|a| up_bf16(a));
        let qd = up_f32(&q);
        let gd: Vec<DevBuf> = gam.iter().map(|g| up_bf16(g)).collect();
        let got = mix_gpu(&sd, add.as_ref(), &qd, &gd, rows, h, &st);
        for j in 0..case.nq {
            let g: Vec<f64> = got[j].iter().map(|&b| bf16_to_f32(b) as f64).collect();
            let (steps, frac) = bf16_steps(&g, &want[j], |i| 1e-5 * gam[j][i % h].abs());
            eprintln!("n={} nq={} addend={}: query {j} {steps} steps, {:.3}% differ", case.n, case.nq, case.addend, frac * 100.0);
            assert!(steps <= 1.0 && frac < 0.02, "query {j}: {steps} bf16 steps, {frac} differ");
        }
        // row invariance: each row alone, and the batch reversed
        for t in [0usize, 4, rows - 1] {
            let one: Vec<DevBuf> = src.iter().map(|s| up_bf16(&s[t * h..(t + 1) * h])).collect();
            let a1 = ad.as_ref().map(|a| up_bf16(&a[t * h..(t + 1) * h]));
            let g1 = mix_gpu(&one, a1.as_ref(), &qd, &gd, 1, h, &st);
            for j in 0..case.nq {
                same_bits("mix row alone", &g1[j], &got[j][t * h..(t + 1) * h]);
            }
        }
        let rev = |v: &[f64]| -> Vec<f64> { (0..rows).rev().flat_map(|t| v[t * h..(t + 1) * h].to_vec()).collect() };
        let sr: Vec<DevBuf> = src.iter().map(|s| up_bf16(&rev(s))).collect();
        let ar = ad.as_ref().map(|a| up_bf16(&rev(a)));
        let gr = mix_gpu(&sr, ar.as_ref(), &qd, &gd, rows, h, &st);
        for j in 0..case.nq {
            for t in 0..rows {
                same_bits("mix reversed batch", &gr[j][(rows - 1 - t) * h..(rows - t) * h], &got[j][t * h..(t + 1) * h]);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------
// short conv

struct ConvRig {
    c: usize,
    conv: ShortConv,
    w: Vec<f64>,
}

impl ConvRig {
    fn new(r: &mut Rng, c: usize) -> Self {
        let w = rand_bf16(r, c * 4, 0.5);
        Self { c, conv: ShortConv::new(&bits(&w), c).unwrap(), w }
    }

    /// y of windows `(slot, rows)` over x (rows in window order), states [slots, 3, c]; the window record when `rec_rows > 0`.
    fn run(
        &self,
        x: &DevBuf,
        x_in: ConvIn,
        windows: &[(usize, usize)],
        state: &DevBuf,
        rec: Option<(&mut DevBuf, usize)>,
        st: &Stream,
    ) -> Vec<u16> {
        let t: usize = windows.iter().map(|w| w.1).sum();
        let desc = up(&row_descs(windows));
        let mut y = DevBuf::zeroed(t * self.c * 2).unwrap();
        self.conv.forward(x, x_in, self.c, &desc, state, Some((&mut y, self.c)), None, rec, t, st).unwrap();
        dl_raw(&y, t * self.c, st)
    }
}

/// The conv equals the float64 reference within one bf16 step from a nonzero state, at both widths; an f32 input is its bf16 rounding.
#[test]
fn conv_equals_the_float64_reference() {
    gpu!();
    let st = Stream::new().unwrap();
    let mut r = Rng(41);
    for c in [HIDDEN, 256] {
        let rig = ConvRig::new(&mut r, c);
        let windows = [(2usize, 1usize), (0, 8), (1, 5)];
        let states: Vec<f64> = rand_bf16(&mut r, 3 * 3 * c, 1.0);
        let t: usize = windows.iter().map(|w| w.1).sum();
        let x = rand_bf16(&mut r, t * c, 2.0);
        let got = rig.run(&up_bf16(&x), ConvIn::Bf16, &windows, &up_bf16(&states), None, &st);
        let mut want = Vec::new();
        let mut at = 0;
        for &(slot, n) in &windows {
            let (y, _) = rf::static_conv(&x[at * c..(at + n) * c], &rig.w, &states[slot * 3 * c..(slot + 1) * 3 * c], n, c);
            want.extend(y);
            at += n;
        }
        let g: Vec<f64> = got.iter().map(|&b| bf16_to_f32(b) as f64).collect();
        let (steps, frac) = bf16_steps(&g, &want, no_floor);
        eprintln!("C={c}: {steps} bf16 steps, {:.3}% differ", frac * 100.0);
        assert!(steps <= 1.0 && frac < 0.01);
        // f32 input: rounded to bf16 as read
        let xf: Vec<f64> = x.iter().map(|&v| rf::f32r(v * (1.0 + 1e-3 * normal(&mut r)))).collect();
        let xr: Vec<f64> = xf.iter().map(|&v| rf::bf16(v)).collect();
        same_bits(
            "f32 input == its bf16 rounding",
            &rig.run(&up_f32(&xf), ConvIn::F32, &windows, &up_bf16(&states), None, &st),
            &rig.run(&up_bf16(&xr), ConvIn::Bf16, &windows, &up_bf16(&states), None, &st),
        );
    }
}

/// Streaming == batch: 13 rows of one sequence as one chunk, or as windows of 1, 1, 3, 8 rows with a commit after each, give the same y
/// and the same final state. Rollback: a window of 8 rows recorded and committed with 3 accepted leaves the state of 3 rows, and the
/// continuation equals the replay.
#[test]
fn conv_streams_like_a_batch_and_rolls_back_through_the_window_record() {
    gpu!();
    let st = Stream::new().unwrap();
    let mut r = Rng(42);
    let c = HIDDEN;
    let rig = ConvRig::new(&mut r, c);
    let x = rand_bf16(&mut r, 13 * c, 1.5);
    let xd = up_bf16(&x);
    // one chunk from a zero state
    let state0 = DevBuf::zeroed(3 * c * 2).unwrap();
    let whole = rig.run(&xd, ConvIn::Bf16, &[(0, 13)], &state0, None, &st);
    let mut s_whole = DevBuf::zeroed(3 * c * 2).unwrap();
    commit(&xd, ConvIn::Bf16, c, &up(&[CommitDesc { slot: 0, row0: 0, accepted: 13, _pad: 0 }]), &mut s_whole, 1, c, &st)
        .unwrap();
    // streamed
    let mut s = DevBuf::zeroed(3 * c * 2).unwrap();
    let mut ys = Vec::new();
    let mut at = 0;
    for n in [1usize, 1, 3, 8] {
        let xs = xd.subview(at * c * 2, n * c * 2);
        ys.extend(rig.run(&xs, ConvIn::Bf16, &[(0, n)], &s, None, &st));
        commit(&xs, ConvIn::Bf16, c, &up(&[CommitDesc { slot: 0, row0: 0, accepted: n as i32, _pad: 0 }]), &mut s, 1, c, &st)
            .unwrap();
        at += n;
    }
    same_bits("streamed y == batch y", &ys, &whole);
    same_bits("streamed state == batch state", &dl_raw::<u16>(&s, 3 * c, &st), &dl_raw::<u16>(&s_whole, 3 * c, &st));
    // rollback: slot 1 of a 2-slot state; rows 0..5 committed, then a verify window of 8 (rows 5..13) recorded, 3 accepted
    let mut state = DevBuf::zeroed(2 * 3 * c * 2).unwrap();
    let pre = xd.subview(0, 5 * c * 2);
    let _ = rig.run(&pre, ConvIn::Bf16, &[(1, 5)], &state, None, &st);
    commit(&pre, ConvIn::Bf16, c, &up(&[CommitDesc { slot: 1, row0: 0, accepted: 5, _pad: 0 }]), &mut state, 1, c, &st).unwrap();
    let win = xd.subview(5 * c * 2, 8 * c * 2);
    let rec_rows = 8;
    let mut rec = DevBuf::zeroed(2 * rec_rows * c * 2).unwrap();
    let yw = rig.run(&win, ConvIn::Bf16, &[(1, 8)], &state, Some((&mut rec, rec_rows)), &st);
    same_bits("verify window y == batch rows 5..13", &yw, &whole[5 * c..13 * c]);
    commit(
        &rec,
        ConvIn::Bf16,
        c,
        &up(&[CommitDesc { slot: 1, row0: rec_rows as i32, accepted: 3, _pad: 0 }]),
        &mut state,
        1,
        c,
        &st,
    )
    .unwrap();
    // the replay: rows 0..8 from zero
    let mut replay = DevBuf::zeroed(3 * c * 2).unwrap();
    commit(&xd, ConvIn::Bf16, c, &up(&[CommitDesc { slot: 0, row0: 0, accepted: 8, _pad: 0 }]), &mut replay, 1, c, &st).unwrap();
    same_bits(
        "rolled-back state == replayed state",
        &dl_raw::<u16>(&state, 6 * c, &st)[3 * c..],
        &dl_raw::<u16>(&replay, 3 * c, &st),
    );
    // continuing from the rolled-back state: rows 8..13 again
    let cont = rig.run(&xd.subview(8 * c * 2, 5 * c * 2), ConvIn::Bf16, &[(1, 5)], &state, None, &st);
    same_bits("continuation after rollback", &cont, &whole[8 * c..13 * c]);
}

/// The fused residual: p_out = bf16((fp32(P) + fp32(a)) + y) and bf16(fp32(a) + y), exactly (host fp32 arithmetic on the conv's own y),
/// in place over P.
#[test]
fn conv_residual_is_the_spec_order_exactly() {
    gpu!();
    let st = Stream::new().unwrap();
    let mut r = Rng(43);
    let c = HIDDEN;
    let rig = ConvRig::new(&mut r, c);
    let t = 6;
    let x = rand_bf16(&mut r, t * c, 1.0);
    let p = rand_bf16(&mut r, t * c, 8.0);
    let a = rand_bf16(&mut r, t * c, 1.0);
    let (xd, ad) = (up_bf16(&x), up_bf16(&a));
    let state = up_bf16(&rand_bf16(&mut r, 3 * c, 1.0));
    let y = rig.run(&xd, ConvIn::Bf16, &[(0, t)], &state, None, &st);
    let desc = up(&row_descs(&[(0, t)]));
    for with_p in [true, false] {
        let mut pd = up_bf16(&p);
        let pin = pd.subview(0, pd.bytes());
        let res = Residual { p: with_p.then_some(&pin), a: &ad, p_out: &mut pd, ld: c };
        rig.conv.forward(&xd, ConvIn::Bf16, c, &desc, &state, None, Some(res), None, t, &st).unwrap();
        let got = dl_raw::<u16>(&pd, t * c, &st);
        let want: Vec<u16> = (0..t * c)
            .map(|i| {
                let yv = bf16_to_f32(y[i]);
                let s = if with_p { (p[i] as f32 + a[i] as f32) + yv } else { a[i] as f32 + yv };
                f32_to_bf16(s)
            })
            .collect();
        same_bits(&format!("residual with P = {with_p}"), &got, &want);
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------
// unembed tail and the vocabulary-parallel top-k

/// Emulates the family's exchange: every rank's local top-k into its own buffer (filled with -0.0 elsewhere), the buffers summed in
/// rank order in fp32 on the host (the one-shot all-reduce), then the merge.
fn vocab_topk(shards: &[(DevBuf, Shard)], rows: usize, k: usize, st: &Stream) -> (Vec<f32>, Vec<i32>) {
    let ranks = shards.len();
    let mut sum = vec![0f32; ranks * rows * k * 2];
    for (rank, (lg, sh)) in shards.iter().enumerate() {
        let mut ex = DevBuf::zeroed(exch_bytes(ranks, rows, k)).unwrap();
        ex.upload(&vec![f32::NAN; ranks * rows * k * 2]).unwrap();
        topk_local(lg, sh.n, *sh, k, rank, ranks, rows, true, &mut ex, st).unwrap();
        let v: Vec<f32> = dl_raw(&ex, ranks * rows * k * 2, st);
        if rank == 0 {
            sum = v;
        } else {
            sum.iter_mut().zip(&v).for_each(|(a, b)| *a += b);
        }
    }
    let ex = up(&sum);
    let mut vals = DevBuf::zeroed(rows * k * 4).unwrap();
    let mut ids = DevBuf::zeroed(rows * k * 4).unwrap();
    topk_merge(&ex, ranks, rows, k, &mut vals, &mut ids, st).unwrap();
    (dl_raw(&vals, rows * k, st), dl_raw(&ids, rows * k, st))
}

/// The unembed tail on a shard straddling the end of the vocabulary: fp32 logits within 1e-6 of sum|h u| (+ the softcap's few ulps) of
/// the float64 softcap, -inf from row 200,058 on; the 4-shard top-k (k = 1, 7, 64) equals the reference order over the concatenation.
#[test]
fn unembed_softcap_masks_the_padding_and_the_sharded_topk_is_the_global_one() {
    gpu!();
    let st = Stream::new().unwrap();
    let mut r = Rng(51);
    let (rows, h, n) = (3usize, 512usize, 768usize);
    let base0 = VOCAB_VALID - 3 * n + 100; // the last shard holds the end of the vocabulary
    let hv = rand_bf16(&mut r, rows * h, 1.0);
    let hd = up_bf16(&hv);
    let mut shards = Vec::new();
    let mut all = vec![Vec::new(); rows];
    for rank in 0..4 {
        let sh = Shard { base: base0 + rank * n, n };
        let w = rand_bf16(&mut r, n * h, 0.3);
        let mut lg = DevBuf::zeroed(rows * n * 4).unwrap();
        unembed(&hd, &Weight::Bf16(up_bf16(&w)), &mut lg, n, rows, h, sh, &st).unwrap();
        let got = dl_f32(&lg, rows * n, &st);
        let (z, abs) = lin_ref(&hv, &w, rows, h, n);
        for t in 0..rows {
            for c in 0..n {
                let (g, i) = (got[t * n + c], t * n + c);
                if sh.base + c >= VOCAB_VALID {
                    assert_eq!(g, f64::NEG_INFINITY, "rank {rank} column {c}");
                } else {
                    let want = rf::logit_softcap(z[i], 30.0);
                    assert!(
                        (g - want).abs() <= 1e-6 * abs[i] + 4.0 * f32::EPSILON as f64 * want.abs(),
                        "rank {rank} ({t}, {c}): {g} vs {want}"
                    );
                }
                all[t].push(g);
            }
        }
        shards.push((lg, sh));
    }
    for k in [1usize, 7, 64] {
        let (vals, ids) = vocab_topk(&shards, rows, k, &st);
        for t in 0..rows {
            let want = rf::topk(&all[t], k);
            for j in 0..k {
                assert_eq!(ids[t * k + j] as usize, base0 + want[j].1, "k={k} row {t} rank {j}");
                assert_eq!(vals[t * k + j] as f64, want[j].0);
            }
        }
    }
}

/// U14 across shards: equal maxima on two ranks go to the lower global index, NaN never wins, and a row of only -inf/NaN still gives
/// the first index; fewer candidates than k end in (-1, -inf).
#[test]
fn sharded_argmax_takes_the_lowest_index_among_equal_maxima() {
    gpu!();
    let st = Stream::new().unwrap();
    let n = 300;
    let mut shards = Vec::new();
    let mut rowsv = vec![vec![0f32; 4 * n]; 3];
    rowsv[0][2 * n + 7] = 5.0; // rank 2
    rowsv[0][n + 299] = 5.0; // rank 1, lower global index: wins
    rowsv[0][3] = f32::NAN;
    rowsv[1].iter_mut().for_each(|v| *v = f32::NEG_INFINITY);
    rowsv[1][40] = f32::NAN;
    rowsv[2][3 * n + 1] = f32::NAN;
    rowsv[2][3 * n + 2] = 1.0;
    for rank in 0..4 {
        let lg: Vec<f32> = (0..3).flat_map(|t| rowsv[t][rank * n..(rank + 1) * n].to_vec()).collect();
        shards.push((up(&lg), Shard { base: rank * n, n }));
    }
    let (vals, ids) = vocab_topk(&shards, 3, 1, &st);
    assert_eq!(ids, vec![(n + 299) as i32, 0, (3 * n + 2) as i32]);
    assert_eq!(vals, vec![5.0, f32::NEG_INFINITY, 1.0]);
    // one shard, k = 2: row 1 is all -inf with a NaN at 40 (NaN counts as -inf): the two lowest indices
    let (_, ids2) = vocab_topk(&shards[..1].iter().map(|(b, s)| (b.subview(0, b.bytes()), *s)).collect::<Vec<_>>(), 3, 2, &st);
    assert_eq!(ids2[2..4], [0, 1]);
    // a 2-column shard asked for 4: two real entries then (-1, -inf)
    let tiny = vec![(up(&[1.0f32, 2.0]), Shard { base: 0, n: 2 })];
    let (v, i) = vocab_topk(&tiny, 1, 4, &st);
    assert_eq!(i, vec![1, 0, -1, -1]);
    assert_eq!(v[2], f32::NEG_INFINITY);
}

// ---------------------------------------------------------------------------------------------------------------------------------
// the real weights and the oracle (REXL3_INKLING2_ORACLE)

/// The oracle's own outputs on the real pack's tensors: the bf16 linear (layer 0's wq_du rows of the rank), the router of layers 0 and
/// 47 (its logits within 1e-6 of sum|x w|, the picks equal away from near-ties, weights within 4 ulps), the global layer's 3-query mix
/// with the fp32 P + a source and an MLP mix (within one bf16 step), layer 0's mlp_sconv and its fused residual (within one step;
/// exact for the residual on the oracle's y), and the unembed tail on the rank's vocabulary shard (fp32 within 1e-6 of sum|h u|,
/// the same argmax).
#[test]
fn ops_equal_the_oracle_on_the_real_weights() {
    gpu!();
    let Some(dir) = oracle_dir() else {
        eprintln!("REXL3_INKLING2_ORACLE unset: not run");
        return;
    };
    if pk::pack().is_none() {
        eprintln!("REXL3_INKLING2_DIR unset: not run");
        return;
    }
    let st = Stream::new().unwrap();
    let rank = 3usize;
    // linear
    let (_, x) = fx(&dir, "lin_x");
    let (_, want) = fx(&dir, "lin_y");
    let w = pk::rows("model.llm.layers.0.attn.wq_du.weight", 1536 * rank, 1536 * (rank + 1));
    let w = w.as_slice();
    let mut y = DevBuf::zeroed(3 * 1536 * 2).unwrap();
    linear(&up_bf16(&x), HIDDEN, &up_bf16(w), &mut y, 1536, 3, HIDDEN, 1536, LinOut::Bf16, &st).unwrap();
    let abs = lin_ref(&x, w, 3, HIDDEN, 1536).1;
    let (steps, frac) = bf16_steps(&dl_bf16(&y, 3 * 1536, &st), &want, |i| 1e-6 * abs[i]);
    eprintln!("linear wq_du rank {rank}: {steps} bf16 steps, {:.3}% differ", frac * 100.0);
    assert!(steps <= 1.0 && frac < 0.01);
    // router
    for layer in [0usize, 47] {
        let (_, x) = fx(&dir, &format!("moe_l{layer}_x"));
        let (_, logits) = fx(&dir, &format!("moe_l{layer}_logits"));
        let (_, idx) = fx(&dir, &format!("moe_l{layer}_idx"));
        let (_, wts) = fx(&dir, &format!("moe_l{layer}_w"));
        let (_, margin) = fx(&dir, &format!("moe_l{layer}_margin"));
        let gate = pk::tensor(&format!("model.llm.layers.{layer}.mlp.gate.weight"));
        let bias = pk::tensor(&format!("model.llm.layers.{layer}.mlp.gate.bias"));
        let rt =
            Router::new(&bits(&gate), &bias.iter().map(|&b| b as f32).collect::<Vec<_>>(), HIDDEN, TOPK, ROUTE_SCALE).unwrap();
        let rows = x.len() / HIDDEN;
        let g = route_gpu(&rt, &up_bf16(&x), rows, &st);
        let (_, abs) = lin_ref(&x, &gate, rows, HIDDEN, EXPERTS);
        let lerr = g.logits.iter().zip(&logits).zip(&abs).map(|((a, b), s)| (a - b).abs() / s).fold(0f64, f64::max);
        assert!(lerr < 1e-6, "layer {layer}: logits error {lerr:e}");
        // the Rust reference on the oracle's logits is the oracle (float64 noise)
        let (ri, rw, _) = rf::route(&logits, &bias, rows, EXPERTS, TOPK, ROUTE_SCALE as f64);
        assert_eq!(ri.iter().map(|&i| i as f64).collect::<Vec<_>>(), idx, "layer {layer}: Rust reference picks");
        same_bits(
            "Rust reference weights",
            &rw.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            &wts.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        );
        for t in 0..rows {
            if margin[t] <= 1e-6 {
                continue;
            }
            for j in 0..TOPK {
                assert_eq!(g.pick[t * TOPK + j] as f64, idx[t * TOPK + j], "layer {layer} row {t} slot {j}");
                let (a, b) = (g.wts[t * TOPK + j] as f64, wts[t * TOPK + j]);
                assert!((a - b).abs() <= 4.0 * f32::EPSILON as f64 * b, "layer {layer} row {t} slot {j}: {a} vs {b}");
            }
        }
        eprintln!(
            "router layer {layer}: logits error {lerr:.2e} of sum|xw|, picks equal (min margin {:.2e})",
            margin.iter().cloned().fold(f64::INFINITY, f64::min)
        );
    }
    // mix: the global layer's three queries over 2 blocks + (P + a), and an MLP mix over 4 blocks + P
    for (tag, addend) in [("mix", true), ("mixm", false)] {
        let (ss, src) = fx(&dir, &format!("{tag}_src"));
        let (qs, q) = fx(&dir, &format!("{tag}_q"));
        let (_, gam) = fx(&dir, &format!("{tag}_gamma"));
        let (_, want) = fx(&dir, &format!("{tag}_out"));
        let (n, rows, h, nq) = (ss[0], ss[1], ss[2], qs[0]);
        let sd: Vec<DevBuf> = (0..n).map(|i| up_bf16(&src[i * rows * h..(i + 1) * rows * h])).collect();
        let ad = addend.then(|| up_bf16(&fx(&dir, "mix_addend").1));
        let gd: Vec<DevBuf> = (0..nq).map(|j| up_bf16(&gam[j * h..(j + 1) * h])).collect();
        let got = mix_gpu(&sd, ad.as_ref(), &up_f32(&q), &gd, rows, h, &st);
        for j in 0..nq {
            let g: Vec<f64> = got[j].iter().map(|&b| bf16_to_f32(b) as f64).collect();
            let (steps, frac) = bf16_steps(&g, &want[j * rows * h..(j + 1) * rows * h], |i| 1e-5 * gam[j * h + i % h].abs());
            eprintln!("{tag} query {j}: {steps} bf16 steps, {:.3}% differ", frac * 100.0);
            assert!(steps <= 1.0 && frac < 0.02);
        }
        // the Rust reference equals the oracle
        let srcv: Vec<Vec<f64>> = (0..n).map(|i| src[i * rows * h..(i + 1) * rows * h].to_vec()).collect();
        let gv: Vec<Vec<f64>> = (0..nq).map(|j| gam[j * h..(j + 1) * h].to_vec()).collect();
        let adv = addend.then(|| fx(&dir, "mix_addend").1);
        let rr = mix_ref(&srcv, adv.as_deref(), &q, &gv, rows, h);
        let (steps, frac) = bf16_steps(&rr.concat(), &want, |i| 1e-9 * gam[(i / (rows * h)) * h + i % h].abs());
        assert!(steps <= 1.0 && frac < 1e-4, "{tag}: Rust reference vs oracle {steps} steps {frac}");
    }
    // conv + residual
    let c = HIDDEN;
    let (_, cw) = fx(&dir, "conv_w");
    let (_, state) = fx(&dir, "conv_state");
    let (xs, x) = fx(&dir, "conv_x");
    let (_, want) = fx(&dir, "conv_y");
    let (_, want_state) = fx(&dir, "conv_state_after");
    let t = xs[0];
    let conv = ShortConv::new(&bits(&cw), c).unwrap();
    let xd = up_bf16(&x);
    let sd = up_bf16(&state);
    let desc = up(&row_descs(&[(0, t)]));
    let mut y = DevBuf::zeroed(t * c * 2).unwrap();
    conv.forward(&xd, ConvIn::Bf16, c, &desc, &sd, Some((&mut y, c)), None, None, t, &st).unwrap();
    let yg = dl_bf16(&y, t * c, &st);
    let (steps, frac) = bf16_steps(&yg, &want, no_floor);
    eprintln!("mlp_sconv layer 0: {steps} bf16 steps, {:.3}% differ", frac * 100.0);
    assert!(steps <= 1.0 && frac < 0.01);
    let mut s2 = up_bf16(&state); // its own copy: the residual below reads the state from before the commit
    commit(&xd, ConvIn::Bf16, c, &up(&[CommitDesc { slot: 0, row0: 0, accepted: t as i32, _pad: 0 }]), &mut s2, 1, c, &st)
        .unwrap();
    same_bits("conv state after", &dl_bf16(&s2, 3 * c, &st), &want_state);
    let (_, p) = fx(&dir, "conv_p");
    let (_, a) = fx(&dir, "conv_a");
    let (_, want_p) = fx(&dir, "conv_p_out");
    let hostp: Vec<f64> =
        (0..t * c).map(|i| bf16_to_f32(f32_to_bf16((p[i] as f32 + a[i] as f32) + want[i] as f32)) as f64).collect();
    same_bits("the residual's order is the oracle's", &hostp, &want_p);
    let mut pd = up_bf16(&p);
    let pin = pd.subview(0, pd.bytes());
    let ad = up_bf16(&a);
    conv.forward(
        &xd,
        ConvIn::Bf16,
        c,
        &desc,
        &sd,
        None,
        Some(Residual { p: Some(&pin), a: &ad, p_out: &mut pd, ld: c }),
        None,
        t,
        &st,
    )
    .unwrap();
    let (steps, _) = bf16_steps(&dl_bf16(&pd, t * c, &st), &want_p, no_floor);
    assert!(steps <= 1.0, "residual: {steps} steps");
    // unembed tail on the rank's shard
    let (_, hv) = fx(&dir, "unembed_h");
    let (_, want) = fx(&dir, "unembed_logits");
    let (_, bn) = fx(&dir, "unembed_base");
    let (_, am) = fx(&dir, "unembed_argmax");
    let sh = Shard { base: bn[0] as usize, n: bn[1] as usize };
    let rows = hv.len() / HIDDEN;
    let w = pk::rows("model.llm.unembed.weight", sh.base, sh.base + sh.n);
    let w = w.as_slice();
    let mut lg = DevBuf::zeroed(rows * sh.n * 4).unwrap();
    unembed(&up_bf16(&hv), &Weight::Bf16(up_bf16(w)), &mut lg, sh.n, rows, HIDDEN, sh, &st).unwrap();
    let got = dl_f32(&lg, rows * sh.n, &st);
    let (_, abs) = lin_ref(&hv, w, rows, HIDDEN, sh.n);
    let mut worst = 0f64;
    for i in 0..rows * sh.n {
        if want[i] == f64::NEG_INFINITY {
            assert_eq!(got[i], f64::NEG_INFINITY, "column {}", i % sh.n);
        } else {
            worst = worst.max(((got[i] - want[i]).abs() - 4.0 * f32::EPSILON as f64 * want[i].abs()).max(0.0) / abs[i]);
        }
    }
    assert!(worst < 1e-6, "unembed: {worst:e} of sum|h u|");
    let (_, ids) = vocab_topk(&[(lg, sh)], rows, 1, &st);
    assert_eq!(ids.iter().map(|&i| i as f64).collect::<Vec<_>>(), am, "argmax");
    eprintln!("unembed shard {}..{}: fp32 error {worst:.2e} of sum|hu| beyond 4 ulps, argmax {:?}", sh.base, sh.base + sh.n, ids);
}

// ---------------------------------------------------------------------------------------------------------------------------------
// goldens

fn golden_lines() -> Vec<String> {
    let st = Stream::new().unwrap();
    let mut r = Rng(901);
    let mut lines = Vec::new();
    for &(m, k, n) in &[(1usize, 4608usize, 1536usize), (8, 4608, 200), (300, 1536, 4608)] {
        let (xd, wd) = (up_bf16(&rand_bf16(&mut r, m * k, 1.0)), up_bf16(&rand_bf16(&mut r, n * k, 0.02)));
        for out in [
            LinOut::Bf16,
            LinOut::F32,
            LinOut::F32OfBf16,
            LinOut::F32Softcap { cap: 30.0, col_base: VOCAB_VALID - n / 2, valid: VOCAB_VALID },
        ] {
            let sz = if out == LinOut::Bf16 { 2 } else { 4 };
            let mut y = DevBuf::zeroed(m * n * sz).unwrap();
            linear(&xd, k, &wd, &mut y, n, m, k, n, out, &st).unwrap();
            lines.push(format!("linear m={m} k={k} n={n} {out:?} {:016x}", hash_bytes(&dl_raw::<u8>(&y, m * n * sz, &st))));
        }
    }
    let gate = rand_bf16(&mut r, EXPERTS * HIDDEN, 0.02);
    let bias: Vec<f32> = (0..EXPERTS).map(|_| (0.05 * normal(&mut r)) as f32).collect();
    let rt = Router::new(&bits(&gate), &bias, HIDDEN, TOPK, ROUTE_SCALE).unwrap();
    for rows in [1usize, 8, 200] {
        let g = route_gpu(&rt, &up_bf16(&rand_bf16(&mut r, rows * HIDDEN, 1.0)), rows, &st);
        lines.push(format!("router rows={rows} pick {:016x} wts {:016x}", hash_bytes(&g.pick), hash_bytes(&g.wts)));
    }
    let (rows, h) = (5usize, HIDDEN);
    for (n, nq, addend) in [(1usize, 1usize, false), (3, 3, true), (9, 1, true)] {
        let sd: Vec<DevBuf> = (0..n).map(|i| up_bf16(&rand_bf16(&mut r, rows * h, 1.0 + i as f64))).collect();
        let ad = addend.then(|| up_bf16(&rand_bf16(&mut r, rows * h, 0.5)));
        let qraw: Vec<f32> = (0..nq * h).map(|_| normal(&mut r) as f32).collect();
        let q = up(&prescale_query(&qraw, h));
        let gd: Vec<DevBuf> = (0..nq).map(|_| up_bf16(&rand_bf16(&mut r, h, 1.0))).collect();
        let got = mix_gpu(&sd, ad.as_ref(), &q, &gd, rows, h, &st);
        lines.push(format!("mix n={n} nq={nq} addend={addend} {:016x}", hash_bytes(&got.concat())));
    }
    for c in [HIDDEN, 256] {
        let rig = ConvRig::new(&mut r, c);
        let windows = [(1usize, 1usize), (0, 8), (2, 3)];
        let state = up_bf16(&rand_bf16(&mut r, 3 * 3 * c, 1.0));
        let x = up_bf16(&rand_bf16(&mut r, 12 * c, 2.0));
        let mut rec = DevBuf::zeroed(3 * 8 * c * 2).unwrap();
        let y = rig.run(&x, ConvIn::Bf16, &windows, &state, Some((&mut rec, 8)), &st);
        let mut s = state.subview(0, state.bytes());
        let cd = [CommitDesc { slot: 1, row0: 8, accepted: 1, _pad: 0 }, CommitDesc { slot: 0, row0: 0, accepted: 5, _pad: 0 }];
        commit(&rec, ConvIn::Bf16, c, &up(&cd), &mut s, 2, c, &st).unwrap();
        lines.push(format!("conv C={c} y {:016x} state {:016x}", hash_bytes(&y), hash_bytes(&dl_raw::<u16>(&s, 9 * c, &st))));
    }
    let (rows, n) = (4usize, 2000usize);
    let shards: Vec<(DevBuf, Shard)> = (0..4)
        .map(|rank| {
            let v: Vec<f32> = (0..rows * n).map(|_| ((normal(&mut r) * 8.0) as f32 * 4.0).round() / 4.0).collect();
            (up(&v), Shard { base: rank * n, n })
        })
        .collect();
    for k in [1usize, 8] {
        let (v, i) = vocab_topk(&shards, rows, k, &st);
        lines.push(format!("vocab topk k={k} vals {:016x} ids {:016x}", hash_bytes(&v), hash_bytes(&i)));
    }
    lines
}

/// Golden hashes of every op on seeded synthetic inputs: a change that moves a bit of any of them shows up here.
#[test]
fn golden_inkling2_ops_hashes() {
    gpu!();
    let lines = golden_lines().join("\n") + "\n";
    if let Ok(path) = std::env::var("REXL3_GOLDEN_OUT") {
        std::fs::write(&path, &lines).unwrap();
        eprintln!("wrote {path}");
        return;
    }
    let committed = repo_root().join("testdata/gpu/golden_inkling2_ops.txt");
    let want = std::fs::read_to_string(&committed).unwrap_or_else(|e| panic!("{}: {e}", committed.display()));
    assert_eq!(lines, want, "golden hashes moved (REXL3_GOLDEN_OUT=FILE rewrites them)");
}

// ---------------------------------------------------------------------------------------------------------------------------------
// timings

fn time_us(st: &Stream, iters: usize, mut f: impl FnMut()) -> f64 {
    let t = EventTimer::new(2).unwrap();
    f();
    t.record(0, st).unwrap();
    for _ in 0..iters {
        f();
    }
    t.record(1, st).unwrap();
    t.ms(0, 1).unwrap() as f64 * 1000.0 / iters as f64
}

/// Per-launch microseconds (L2 warm across iterations) of every op at decode (1 / 4 / 8 rows) and prefill (2,048 and 4,096 rows).
#[test]
#[ignore]
fn bench_inkling2_ops() {
    gpu!();
    let st = Stream::new().unwrap();
    let mut r = Rng(77);
    let x = up_bf16(&rand_bf16(&mut r, 4096 * HIDDEN, 1.0));
    for (name, n, k) in [
        ("w_q cols (3328x4608)", 3328usize, 4608usize),
        ("q rank (1536x4608)", 1536, 4608),
        ("router (384x4608)", 384, 4608),
        ("wo rank (4608x1536)", 4608, 1536),
        ("unembed shard (50256x4608)", 50256, 4608),
    ] {
        let w = up_bf16(&rand_bf16(&mut r, n * k, 0.02));
        let mut y = DevBuf::zeroed(4096 * n * 4).unwrap();
        let mut line = format!("linear {name}:");
        for m in [1usize, 4, 8, 2048, 4096] {
            if m >= 2048 && n > 8192 {
                continue;
            }
            let us =
                time_us(&st, if m > 64 { 5 } else { 50 }, || linear(&x, k, &w, &mut y, n, m, k, n, LinOut::F32, &st).unwrap());
            line += &format!(" m={m} {us:.1} us ({:.0} GB/s)", (n * k * 2) as f64 / us / 1e3);
            if m >= 2048 {
                // the staged 128 x 64 kernel, the 128 x 128 kernel and the first one (same bits): microseconds and TFLOP/s
                let tf = |us: f64| 2.0 * (m * n * k) as f64 / us / 1e6;
                for (name, kern) in [("first", LinKernel::WideV1), ("128x64", LinKernel::Wide)] {
                    let v = time_us(&st, 5, || linear_with(&x, k, &w, &mut y, n, m, k, n, LinOut::F32, kern, &st).unwrap());
                    line += &format!(" | {name} {v:.1} us {:.1} TF", tf(v));
                }
            }
        }
        println!("{line}");
    }
    let gate = rand_bf16(&mut r, EXPERTS * HIDDEN, 0.02);
    let rt = Router::new(&bits(&gate), &vec![0.0f32; EXPERTS], HIDDEN, TOPK, ROUTE_SCALE).unwrap();
    let mut lg = DevBuf::zeroed(4096 * EXPERTS * 4).unwrap();
    let mut pick = DevBuf::zeroed(4096 * TOPK * 4).unwrap();
    let mut wts = DevBuf::zeroed(4096 * TOPK * 4).unwrap();
    let mut line = "router (logits + select):".to_string();
    for m in [1usize, 4, 8, 4096] {
        let us = time_us(&st, 20, || rt.route(&x, m, &mut lg, &mut pick, &mut wts, None, &st).unwrap());
        let sel = time_us(&st, 20, || rt.select(&lg, m, &mut pick, &mut wts, None, &st).unwrap());
        line += &format!(" m={m} {us:.1} us (select {sel:.1})");
    }
    println!("{line}");
    let srcs: Vec<DevBuf> = (0..9).map(|_| up_bf16(&rand_bf16(&mut r, 4096 * HIDDEN, 1.0))).collect();
    let q = up(&vec![0.01f32; 3 * HIDDEN]);
    let gam: Vec<DevBuf> = (0..3).map(|_| up_bf16(&vec![1.0; HIDDEN])).collect();
    let mut outs: Vec<DevBuf> = (0..3).map(|_| DevBuf::zeroed(4096 * HIDDEN * 2).unwrap()).collect();
    for (n, nq) in [(2usize, 1usize), (9, 1), (9, 3)] {
        let mut line = format!("mix n={n} nq={nq}:");
        for m in [1usize, 4, 8, 4096] {
            let sr: Vec<&DevBuf> = srcs[..n].iter().collect();
            let gr: Vec<&DevBuf> = gam[..nq].iter().collect();
            let us = time_us(&st, 20, || {
                let mut or: Vec<&mut DevBuf> = outs[..nq].iter_mut().collect();
                mix(&sr, Some(&srcs[0]), &q, &gr, &mut or, m, HIDDEN, HIDDEN, HIDDEN, &st).unwrap()
            });
            line += &format!(" m={m} {us:.1} us");
        }
        println!("{line}");
    }
    let rig = ConvRig::new(&mut r, HIDDEN);
    let state = DevBuf::zeroed(8 * 3 * HIDDEN * 2).unwrap();
    let mut y = DevBuf::zeroed(4096 * HIDDEN * 2).unwrap();
    let mut pd = DevBuf::zeroed(4096 * HIDDEN * 2).unwrap();
    let mut line = "conv 4608 (+ residual):".to_string();
    for m in [1usize, 4, 8, 4096] {
        let wins: Vec<(usize, usize)> = if m <= 8 { (0..m).map(|s| (s, 1)).collect() } else { vec![(0, m)] };
        let desc = up(&row_descs(&wins));
        let us = time_us(&st, 20, || {
            rig.conv.forward(&x, ConvIn::Bf16, HIDDEN, &desc, &state, Some((&mut y, HIDDEN)), None, None, m, &st).unwrap()
        });
        let ur = time_us(&st, 20, || {
            rig.conv
                .forward(
                    &x,
                    ConvIn::Bf16,
                    HIDDEN,
                    &desc,
                    &state,
                    None,
                    Some(Residual { p: Some(&srcs[1]), a: &srcs[2], p_out: &mut pd, ld: HIDDEN }),
                    None,
                    m,
                    &st,
                )
                .unwrap()
        });
        line += &format!(" m={m} {us:.1} us ({ur:.1})");
    }
    println!("{line}");
    let lgs = DevBuf::zeroed(8 * 50256 * 4).unwrap();
    let mut ex = DevBuf::zeroed(exch_bytes(4, 8, 8)).unwrap();
    for (m, k) in [(1usize, 1usize), (8, 1), (8, 8)] {
        let us = time_us(&st, 20, || topk_local(&lgs, 50256, Shard::of(3, 4), k, 3, 4, m, true, &mut ex, &st).unwrap());
        println!("vocab topk_local rows={m} k={k}: {us:.1} us");
    }
    let _ = RowDesc::default();
}

/// Does warming L2 before a collective-sized wait speed up the next narrow linear? L2 flushed, then [load X MB of the weights] [spin 150 us] [linear
/// 3328x4608 at 8 rows]; the loads are in the same stream (retention) or on a second stream running during the spin (the design the decode uses).
/// Measured on the GB10: 289 us without, 254 / 221 / 215 us with 8 / 16 / 24 MB on the second stream (the hint and the bulk prefetch instruction: no effect).
#[test]
#[ignore]
fn bench_l2_prefetch_before_a_wait() {
    gpu!();
    use gb_cuda::inkling2::linear::{l2_warm, lab_spin};
    let st = Stream::new().unwrap();
    let s2 = Stream::new_nonblocking().unwrap();
    let mut r = Rng(5);
    let (n, k, m) = (3328usize, 4608usize, 8usize);
    let x = up_bf16(&rand_bf16(&mut r, m * k, 1.0));
    let w = up_bf16(&rand_bf16(&mut r, n * k, 0.02));
    let mut y = DevBuf::zeroed(m * n * 4).unwrap();
    let flush = DevBuf::zeroed(256 << 20).unwrap();
    let mut flush_out = DevBuf::zeroed(16).unwrap();
    let t = EventTimer::new(2).unwrap();
    let ev = gb_cuda::rt::Event::new().unwrap();
    let wbytes = n * k * 2;
    for (mode, name) in [(0, "loads, same stream"), (1, "loads on a second stream during the spin")] {
        for mb in [0usize, 8, 16, 24] {
            let bytes = (mb << 20).min(wbytes);
            let (mut tot, mut best) = (0f64, f64::MAX);
            for it in 0..21 {
                gb_cuda::moe::read_probe(&flush, 256 << 20, &mut flush_out, &st).unwrap();
                t.record(0, &st).unwrap();
                match mode {
                    0 => l2_warm(&w, bytes, &st).unwrap(),
                    _ => {
                        ev.record(&st).unwrap();
                        gb_cuda::graph::wait(&s2, &ev).unwrap();
                        l2_warm(&w, bytes, &s2).unwrap();
                    }
                }
                lab_spin(330_000, &st).unwrap(); // 150 us at 2.2 GHz
                linear(&x, k, &w, &mut y, n, m, k, n, LinOut::F32, &st).unwrap();
                t.record(1, &st).unwrap();
                st.sync().unwrap();
                s2.sync().unwrap();
                if it > 0 {
                    let us = t.ms(0, 1).unwrap() as f64 * 1000.0;
                    tot += us / 20.0;
                    best = best.min(us);
                }
            }
            println!("{name}: prefetch {mb:2} MB, a 150 us spin, the linear: {tot:7.1} us (best {best:7.1})");
        }
    }
}

/// LAB: the pieces of the prefetch bench alone: the 3328x4608 narrow linear at 8 rows after an L2 flush (cold), the same linear right after a load of
/// the first X MB of its weights (X = 8 / 16 / 24 / 31), the load itself.
#[test]
#[ignore]
fn bench_l2_pieces() {
    gpu!();
    use gb_cuda::inkling2::linear::l2_warm;
    let st = Stream::new().unwrap();
    let mut r = Rng(5);
    let (n, k, m) = (3328usize, 4608usize, 8usize);
    let x = up_bf16(&rand_bf16(&mut r, m * k, 1.0));
    let w = up_bf16(&rand_bf16(&mut r, n * k, 0.02));
    let mut y = DevBuf::zeroed(m * n * 4).unwrap();
    let flush = DevBuf::zeroed(256 << 20).unwrap();
    let mut flush_out = DevBuf::zeroed(16).unwrap();
    let t = EventTimer::new(5).unwrap();
    let wbytes = n * k * 2;
    println!("weights {:.1} MB", wbytes as f64 / 1048576.0);
    for mb in [8usize, 16, 24, 31] {
        let bytes = (mb << 20).min(wbytes);
        let (mut cold, mut touch, mut warm) = (0f64, 0f64, 0f64);
        for it in 0..11 {
            gb_cuda::moe::read_probe(&flush, 256 << 20, &mut flush_out, &st).unwrap();
            t.record(0, &st).unwrap();
            linear(&x, k, &w, &mut y, n, m, k, n, LinOut::F32, &st).unwrap();
            t.record(1, &st).unwrap();
            gb_cuda::moe::read_probe(&flush, 256 << 20, &mut flush_out, &st).unwrap();
            t.record(2, &st).unwrap();
            l2_warm(&w, bytes, &st).unwrap();
            t.record(3, &st).unwrap();
            linear(&x, k, &w, &mut y, n, m, k, n, LinOut::F32, &st).unwrap();
            t.record(4, &st).unwrap();
            st.sync().unwrap();
            if it > 0 {
                cold += t.ms(0, 1).unwrap() as f64 * 100.0;
                touch += t.ms(2, 3).unwrap() as f64 * 100.0;
                warm += t.ms(3, 4).unwrap() as f64 * 100.0;
            }
        }
        println!("first {mb:2} MB loaded: the linear cold {cold:6.1} us, after the load {warm:6.1} us; the load {touch:6.1} us");
    }
}

use core::ffi::c_void;

extern "C" {
    fn gb_i2d_markov_step(
        step: i32,
        drafts: *const i32,
        reqs: i32,
        state: *mut c_void,
        w1: *const c_void,
        wlo: *const c_void,
        ctx_raw: *const f32,
        brnn: *const c_void,
        latent: *mut c_void,
        stream: *mut c_void,
    ) -> i32;
    fn gb_i2d_markov_logits(
        step: i32,
        latent: *const c_void,
        reqs: i32,
        fold_w: *const c_void,
        fold_b: *const c_void,
        base: *const c_void,
        n: i32,
        col_base: i32,
        valid: i32,
        logits: *mut f32,
        stream: *mut c_void,
    ) -> i32;
}

/// The DSpark drafter's Markov walk kernels on synthetic data (the shapes of one rank: 50,256 vocabulary columns, rank 256, 768 recurrence outputs),
/// 7 steps for `reqs` requests: microseconds of each kernel (L2 as the walk leaves it) and the FNV hashes of the state, latent and logits after the
/// walk, which any rewrite of the kernels must reproduce.
#[test]
#[ignore]
fn bench_markov_walk() {
    gpu!();
    let st = Stream::new().unwrap();
    let (n, rank, vocab, out) = (50_256usize, 256usize, 200_058usize, 768usize);
    let mut r = Rng(31);
    let bits16 = |v: &[f64]| -> Vec<u16> { bits(v) };
    let t = EventTimer::new(2).unwrap();
    for reqs in [1usize, 4] {
        let w1 = up_bf16(&rand_bf16(&mut r, vocab * rank, 0.5));
        let wlo = up_bf16(&rand_bf16(&mut r, out * 2 * rank, 0.05));
        let brnn = up_bf16(&rand_bf16(&mut r, out, 0.1));
        let fold_w = up_bf16(&rand_bf16(&mut r, n * rank, 0.1));
        let fold_b = up_bf16(&rand_bf16(&mut r, n, 0.1));
        let base = up_bf16(&rand_bf16(&mut r, reqs * 8 * n, 2.0));
        let ctx: Vec<f32> = (0..reqs * 7 * out).map(|i| ((i * 2654435761usize) % 1000) as f32 / 500.0 - 1.0).collect();
        let ctx = up(&ctx);
        let drafts_h: Vec<i32> = (0..reqs * 8).map(|i| ((i * 40503 + 17) % vocab) as i32).collect();
        let drafts = up(&drafts_h);
        let _ = bits16;
        let mut state = DevBuf::zeroed(reqs * rank * 2).unwrap();
        let mut latent = DevBuf::zeroed(reqs * rank * 2).unwrap();
        let mut logits = DevBuf::zeroed(reqs * n * 4).unwrap();
        let (mut us_step, mut us_logits) = (0f64, 0f64);
        let iters = 20;
        for it in 0..iters + 1 {
            state.memset_range_async(0, reqs * rank * 2, 0, &st).unwrap();
            let (mut a, mut b) = (0f64, 0f64);
            for step in 1..8 {
                t.record(0, &st).unwrap();
                unsafe {
                    assert_eq!(
                        gb_i2d_markov_step(
                            step,
                            drafts.ptr() as *const i32,
                            reqs as i32,
                            state.ptr(),
                            w1.ptr(),
                            wlo.ptr(),
                            ctx.ptr() as *const f32,
                            brnn.ptr(),
                            latent.ptr(),
                            st.raw()
                        ),
                        0
                    );
                }
                t.record(1, &st).unwrap();
                a += t.ms(0, 1).unwrap() as f64 * 1000.0;
                t.record(0, &st).unwrap();
                unsafe {
                    assert_eq!(
                        gb_i2d_markov_logits(
                            step,
                            latent.ptr(),
                            reqs as i32,
                            fold_w.ptr(),
                            fold_b.ptr(),
                            base.ptr(),
                            n as i32,
                            150_000,
                            200_000,
                            logits.ptr() as *mut f32,
                            st.raw()
                        ),
                        0
                    );
                }
                t.record(1, &st).unwrap();
                b += t.ms(0, 1).unwrap() as f64 * 1000.0;
            }
            if it > 0 {
                us_step += a / 7.0 / iters as f64;
                us_logits += b / 7.0 / iters as f64;
            }
        }
        st.sync().unwrap();
        let h = |buf: &DevBuf, bytes: usize| -> u64 {
            let v: Vec<u8> = dl_raw::<u8>(buf, bytes, &st);
            v.iter().fold(0xcbf29ce484222325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x100000001b3))
        };
        println!(
            "markov walk reqs={reqs}: step {us_step:.1} us, logits {us_logits:.1} us (a step each, mean of 7) | state {:016x} latent {:016x} logits {:016x}",
            h(&state, reqs * rank * 2),
            h(&latent, reqs * rank * 2),
            h(&logits, reqs * n * 4)
        );
    }
}

/// The wide linear kernels on the shapes of the model (per rank), at the row counts of a prefill lane and chunk: the first kernel and the staged 128 x 64
/// one interleaved, five rounds of ten launches each, the best round's mean in microseconds and TFLOP/s. The dense bf16 peak measured on this part is
/// 93 with cuBLAS and about 107 for register-only `mma.sync` bf16 with fp32 accumulate; the staged kernel reaches 47-60 on these shapes.
#[test]
#[ignore]
fn bench_wide_kernels() {
    gpu!();
    let st = Stream::new().unwrap();
    let mut r = Rng(6);
    let t = EventTimer::new(2).unwrap();
    let x = up_bf16(&rand_bf16(&mut r, 4096 * HIDDEN, 1.0));
    let mut out = DevBuf::zeroed(4096 * 4608 * 4).unwrap();
    for (name, n, k) in [
        ("w_q 3328x4608", 3328usize, 4608usize),
        ("q 1536x4608", 1536, 4608),
        ("w_o 4608x1536", 4608, 1536),
        ("router 384x4608", 384, 4608),
        ("256x4608", 256, 4608),
    ] {
        let w = up_bf16(&rand_bf16(&mut r, n * k, 0.02));
        for m in [1024usize, 2048, 4096] {
            let kernels = [("first", LinKernel::WideV1), ("128x64", LinKernel::Wide)];
            let mut best = [f64::MAX; 2];
            for round in 0..6 {
                for (ki, (_, kern)) in kernels.iter().enumerate() {
                    linear_with(&x, k, &w, &mut out, n, m, k, n, LinOut::F32, *kern, &st).unwrap();
                    t.record(0, &st).unwrap();
                    for _ in 0..10 {
                        linear_with(&x, k, &w, &mut out, n, m, k, n, LinOut::F32, *kern, &st).unwrap();
                    }
                    t.record(1, &st).unwrap();
                    st.sync().unwrap();
                    if round > 0 {
                        best[ki] = best[ki].min(t.ms(0, 1).unwrap() as f64 * 100.0);
                    }
                }
            }
            let tf = |us: f64| 2.0 * (m * n * k) as f64 / us / 1e6;
            println!(
                "wide {name:16} m={m:4}: first {:7.1} us {:4.1} TF | 128x64 {:7.1} us {:4.1} TF",
                best[0],
                tf(best[0]),
                best[1],
                tf(best[1])
            );
        }
    }
}

/// The narrow linear kernels on the shapes decode runs (one rank), 8 rows. Each launch reads weights that are in DRAM, as in the engine (where a layer's
/// matrices are evicted by the other 47): a shape is allocated in enough copies to make about 400 MB and the launches cycle through them. The best of
/// 24 launches of each kernel (the 16-column kernel, the 8-column one and the default) as microseconds and GB/s of weights read. A streaming read
/// of DRAM on this part reaches 247-258 GB/s (the MoE gemv 95% of 273).
#[test]
#[ignore]
fn bench_narrow_kernels() {
    gpu!();
    let st = Stream::new().unwrap();
    let mut r = Rng(8);
    let t = EventTimer::new(2).unwrap();
    let x = up_bf16(&rand_bf16(&mut r, 8 * HIDDEN, 1.0));
    let mut out = DevBuf::zeroed(8 * 50_256 * 4).unwrap();
    for (name, n, k) in [
        ("unembed 50256x4608", 50_256usize, 4608usize),
        ("w_q 3328x4608", 3328, 4608),
        ("w_o 4608x1536", 4608, 1536),
        ("q 1536x4608", 1536, 4608),
        ("router 384x4608", 384, 4608),
    ] {
        let bytes = n * k * 2;
        let copies = (400usize << 20).div_ceil(bytes).max(2);
        let w0 = up_bf16(&rand_bf16(&mut r, n * k, 0.02));
        let mut ws = vec![w0];
        for _ in 1..copies {
            let mut c = DevBuf::zeroed(bytes).unwrap();
            c.copy_from(&ws[0], bytes, &st).unwrap();
            ws.push(c);
        }
        st.sync().unwrap();
        let mut line = format!("narrow {name:20}:");
        for (kname, kern) in [("NT2", LinKernel::Narrow), ("NT1", LinKernel::NarrowThin), ("auto", LinKernel::Auto)] {
            let mut best = f64::MAX;
            for it in 0..25 {
                let w = &ws[it % copies];
                t.record(0, &st).unwrap();
                linear_with(&x, k, w, &mut out, n, 8, k, n, LinOut::F32, kern, &st).unwrap();
                t.record(1, &st).unwrap();
                st.sync().unwrap();
                if it > 0 {
                    best = best.min(t.ms(0, 1).unwrap() as f64 * 1000.0);
                }
            }
            line += &format!(" | {kname} {best:7.1} us {:5.0} GB/s", bytes as f64 / best / 1e3);
        }
        println!("{line}");
    }
}

/// [`bench_narrow_kernels`] with MXFP8 weights, rows 1 / 4 / 8: the FP8 narrow kernel against the bf16 thin kernel on the same weights (the dequantized
/// ones), microseconds and GB/s of weight bytes each kernel reads (an FP8 weight is half the bytes plus 3% of scales).
#[test]
#[ignore]
fn bench_narrow_fp8_kernels() {
    gpu!();
    let st = Stream::new().unwrap();
    let mut r = Rng(8);
    let t = EventTimer::new(2).unwrap();
    let mut out = DevBuf::zeroed(8 * 50_256 * 4).unwrap();
    for (name, n, k) in [
        ("unembed 50256x4608", 50_256usize, 4608usize),
        ("w_q 3792x4608", 3792, 4608),
        ("w_o 4608x1536", 4608, 1536),
        ("q 1536x4608", 1536, 4608),
    ] {
        let packed = mxfp8::quantize(&bits(&rand_bf16(&mut r, n * k, 0.02)), n, k);
        let (bf_bytes, q_bytes) = (n * k * 2, n * k + n * k / 32);
        let copies = (400usize << 20).div_ceil(bf_bytes).max(2);
        let bfs: Vec<DevBuf> = (0..copies).map(|_| up(&mxfp8::dequantize(&packed))).collect();
        let qs: Vec<Fp8Linear> = (0..copies).map(|_| Fp8Linear::new(&packed).unwrap()).collect();
        st.sync().unwrap();
        for m in [1usize, 4, 8] {
            let x = up_bf16(&rand_bf16(&mut r, m * k, 1.0));
            let (mut best_bf, mut best_q) = (f64::MAX, f64::MAX);
            for it in 0..25 {
                t.record(0, &st).unwrap();
                linear_with(&x, k, &bfs[it % copies], &mut out, n, m, k, n, LinOut::F32, LinKernel::NarrowThin, &st).unwrap();
                t.record(1, &st).unwrap();
                st.sync().unwrap();
                if it > 0 {
                    best_bf = best_bf.min(t.ms(0, 1).unwrap() as f64 * 1000.0);
                }
                t.record(0, &st).unwrap();
                linear_fp8(&x, k, &qs[it % copies], &mut out, n, m, LinOut::F32, &st).unwrap();
                t.record(1, &st).unwrap();
                st.sync().unwrap();
                if it > 0 {
                    best_q = best_q.min(t.ms(0, 1).unwrap() as f64 * 1000.0);
                }
            }
            println!(
                "narrow {name:20} m={m}: bf16 {best_bf:7.1} us {:5.0} GB/s | fp8 {best_q:7.1} us {:5.0} GB/s | x{:.2}",
                bf_bytes as f64 / best_bf / 1e3,
                q_bytes as f64 / best_q / 1e3,
                best_bf / best_q
            );
        }
    }
}

/// One launch over many convs commits each exactly as its own launch does: the same descriptors (slots with 8, 3, 1 and 0 rows accepted),
/// different window records and states per conv.
#[test]
fn conv_commit_layers_equals_per_conv_commits() {
    gpu!();
    let st = Stream::new().unwrap();
    let mut r = Rng(43);
    let (c, slots, rec_rows, convs) = (HIDDEN, 4usize, 8usize, 6usize);
    let desc: Vec<CommitDesc> = [(0usize, 8i32), (1, 3), (2, 1), (3, 0)]
        .iter()
        .map(|&(s, k)| CommitDesc { slot: s as i32, row0: (s * rec_rows) as i32, accepted: k, _pad: 0 })
        .collect();
    let dd = up(&desc);
    let recs: Vec<DevBuf> = (0..convs).map(|_| up_bf16(&rand_bf16(&mut r, slots * rec_rows * c, 1.5))).collect();
    let init: Vec<Vec<f64>> = (0..convs).map(|_| rand_bf16(&mut r, slots * 3 * c, 1.5)).collect();
    let mut solo: Vec<DevBuf> = init.iter().map(|v| up_bf16(v)).collect();
    let batched: Vec<DevBuf> = init.iter().map(|v| up_bf16(v)).collect();
    for i in 0..convs {
        commit(&recs[i], ConvIn::Bf16, c, &dd, &mut solo[i], desc.len(), c, &st).unwrap();
    }
    let pairs: Vec<(&DevBuf, &DevBuf)> = recs.iter().zip(batched.iter()).collect();
    let tab = layer_table(&pairs).unwrap();
    commit_layers(&tab, convs, ConvIn::Bf16, c, &dd, desc.len(), c, &st).unwrap();
    let n = slots * 3 * c * 2;
    for i in 0..convs {
        assert!(dl_raw::<u8>(&solo[i], n, &st) == dl_raw::<u8>(&batched[i], n, &st), "conv {i}: the batched commit differs");
        // and it moved something (the state is not the initial one) for the slots that accepted rows
        assert!(dl_raw::<u8>(&batched[i], n, &st) != dl_raw::<u8>(&up_bf16(&init[i]), n, &st), "conv {i}: nothing committed");
    }
}
