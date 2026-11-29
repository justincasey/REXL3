//! The Mini's pipelined dense EXL3 projections of a prefill chunk (`gb_cuda::inkling2::dense_pipe`, `csrc/inkling2_dense_pipe.cu`) against the
//! shipped large-row path (`exl3_project` -> `gb_exl3_linear_big`): the rotation pass, the GEMM and the shared-input groups of a visit give every
//! output element the shipped path's bits, at 4,096 rows and at row counts that leave a partial 64-row group, on random 6-bit `mul1` tensors of the
//! Mini's six shapes (no pack needed) and on the pack's real tensors of some attention layers (`REXL3_INKLING2_LOOP_DIR`; the lab test script sets it).
//! `DP_BENCH=1` times a visit's six projections, shipped against pipelined.
//!
//!     NODE=<node> LAB_SRC=<engine worktree> the lab test script test inkling2_dense_pipe equals
//!     NODE=<node> TEST_ENV='DP_BENCH=1' LAB_SRC=<engine worktree> the lab test script run inkling2_dense_pipe bench_
#![cfg(not(gb_no_cuda))]
#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]
mod common;
mod inkling2_support;

use inkling2_support as pk;

use common::Rng;
use gb_cuda::exl3_linear::Exl3Weights;
use gb_cuda::inkling2::dense_pipe as dp;
use gb_cuda::inkling2::linear::{exl3_project, exl3_workspace_bytes, Exl3Out};
use gb_cuda::moe::EventTimer;
use gb_cuda::{device_available, DevBuf, Stream};
use gb_exl3::checkpoint::{Group, LoadedGroup};
use gb_exl3::f16::{f16_to_f64, f64_to_f16};
use gb_exl3::{Bits, Codebook};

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

fn env_usize(name: &str, d: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

/// The six dense tensors of one attention layer: (tag, tensor name, k, n).
const TENSORS: &[(&str, &str, usize, usize)] = &[
    ("q", "wq_du", 2304, 3072),
    ("gate", "gate_attn", 2304, 3072),
    ("r", "wr_du", 2304, 384),
    ("k", "wk_dv", 2304, 1024),
    ("v", "wv_dv", 2304, 1024),
    ("o", "wo_ud", 3072, 2304),
];

fn scale_vec(r: &mut Rng, n: usize, mag: f64) -> Vec<f64> {
    (0..n)
        .map(|_| f16_to_f64(f64_to_f16((if r.next_u64() & 1 == 1 { -1.0 } else { 1.0 }) * mag * (0.5 + (r.next_u64() >> 40) as f64 / 16777216.0))))
        .collect()
}

/// A random 6-bit `mul1` EXL3 tensor of the given shape (random trellis words, random fp16 scales).
fn synth(k: usize, n: usize, bias: bool, seed: u64) -> Exl3Weights {
    let bits = 6usize;
    let mut r = Rng(seed);
    let trellis: Vec<i16> = (0..(k / 16) * (n / 16) * 16 * bits).map(|_| r.next_u64() as i16).collect();
    let group = Group {
        prefix: "synthetic".into(),
        bits: Bits::from_twice(2 * bits as u8).unwrap(),
        codebook: Codebook::Mul1,
        k,
        n,
        in_scales: "suh",
        out_scales: "svh",
        bias,
        files: vec![],
        bytes: 0,
    };
    let svh = scale_vec(&mut r, n, 1.0 / (k as f64).sqrt());
    let b = bias.then(|| scale_vec(&mut r, n, 0.5));
    let g = LoadedGroup { group, trellis, kt: k / 16, nt: n / 16, suh: scale_vec(&mut r, k, 1.0), svh, bias: b };
    Exl3Weights::from_loaded(&g).unwrap()
}

fn load_layer(layer: usize) -> Option<Vec<Exl3Weights>> {
    let ck = pk::mini_pack()?;
    Some(
        TENSORS
            .iter()
            .map(|&(tag, name, k, n)| {
                let lg = ck.load_group(&format!("model.llm.layers.{layer}.attn.{name}")).unwrap_or_else(|e| panic!("{tag}: {e}"));
                assert_eq!((lg.group.k, lg.group.n), (k, n), "{tag}");
                Exl3Weights::from_loaded(&lg).unwrap()
            })
            .collect(),
    )
}

/// Activations of a layer's input width: the pack's seeded recipe (uniform, amplitude 2), with a few rows scaled up, scaled down and zeroed.
fn x_for(tag: &str, rows: usize, k: usize) -> DevBuf {
    let mut v = pk::recipe_bf16(&format!("dp_x_{tag}_{k}"), rows * k, 2.0);
    for r in (0..rows).step_by(97) {
        for c in 0..k {
            let b = v[r * k + c];
            // x 64 (exponent +6) on every 97th row, zero on every 389th: bf16 bits, exact
            v[r * k + c] = if r % 389 == 0 { 0 } else { b.wrapping_add(6 << 7) };
        }
    }
    DevBuf::from_slice(&v).unwrap()
}

fn download(b: &DevBuf, bytes: usize, st: &Stream) -> Vec<u8> {
    st.sync().unwrap();
    let mut v = vec![0u8; bytes];
    b.download_range(0, &mut v).unwrap();
    v
}

fn fnv(b: &[u8]) -> u64 {
    b.iter().fold(0xcbf29ce484222325u64, |h, &v| (h ^ v as u64).wrapping_mul(0x100000001b3))
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

/// The shipped path's output of tensor `w` on `x`, and its rotated input in fragment order (the shipped workspace after the call).
fn shipped(w: &Exl3Weights, x: &DevBuf, rows: usize, st: &Stream) -> (Vec<u8>, Vec<u8>) {
    let mut ws = DevBuf::zeroed(exl3_workspace_bytes(w, rows)).unwrap();
    let mut y = DevBuf::zeroed(rows * w.n * 2).unwrap();
    exl3_project(w, x, &mut y, rows, Exl3Out::Bf16, &mut ws, st).unwrap();
    (download(&y, rows * w.n * 2, st), download(&ws, dp::xf_bytes(rows, w.k), st))
}

/// The groups of a visit: [q, gate, r] on xq; [k, v] on xq when a visit's k and v inputs are q's, else k on xk and v on xv; o on the attention output.
/// Every tensor's pipelined output equals the shipped path's, bit for bit, and so does its rotated input.
fn check_visit(layer: &[Exl3Weights], what: &str, rows: usize, st: &Stream) {
    let xq = x_for("xq", rows, 2304);
    let xk = x_for("xk", rows, 2304);
    let xv = x_for("xv", rows, 2304);
    let ao = x_for("ao", rows, 3072);
    let slots = |w: &Exl3Weights, n: usize| dp::workspace_bytes(w, rows, n);
    // [(tensor indices, input)]
    let groups: Vec<(Vec<usize>, &DevBuf)> = vec![
        (vec![0, 1, 2], &xq),
        (vec![3, 4], &xq),
        (vec![3], &xk),
        (vec![4], &xv),
        (vec![0, 3], &xq),
        (vec![2, 1], &xq),
        (vec![5], &ao),
    ];
    for (idx, x) in groups {
        let ws: Vec<&Exl3Weights> = idx.iter().map(|&i| &layer[i]).collect();
        assert!(ws.iter().all(|w| dp::takes(w, rows)), "{what}: the pipe must take the Mini's shapes at {rows} rows");
        let mut scratch = DevBuf::zeroed(ws.iter().map(|w| slots(w, ws.len())).max().unwrap()).unwrap();
        let mut ys: Vec<DevBuf> = ws.iter().map(|w| DevBuf::zeroed(rows * w.n * 2).unwrap()).collect();
        let mut refs: Vec<&mut DevBuf> = ys.iter_mut().collect();
        dp::project_shared(&ws, x, &mut refs, rows, &mut scratch, st).unwrap();
        let slot = dp::xf_bytes(rows, ws[0].k);
        let rot = download(&scratch, ws.len() * slot, st);
        for (j, w) in ws.iter().enumerate() {
            let (want_y, want_xf) = shipped(w, x, rows, st);
            assert!(rot[j * slot..j * slot + want_xf.len()] == want_xf[..], "{what}: group {idx:?}: rotated input {j} differs at {rows} rows");
            assert!(download(&ys[j], rows * w.n * 2, st) == want_y, "{what}: group {idx:?}: output {j} differs at {rows} rows");
        }
    }
    eprintln!("{what}: all groups of a visit equal the shipped path at {rows} rows");
}

/// Random 6-bit mul1 tensors of the Mini's six shapes (the o tensor with a bias too, to exercise the epilogue's bias add), at 4,096 rows and at row
/// counts with a partial 64-row group, a partial 16-row tile, just above the decode kernel's 128 and at the 8,192-row chunk cap.
#[test]
fn synthetic_visit_equals_the_shipped_path() {
    gpu!();
    let st = Stream::new().unwrap();
    let layer: Vec<Exl3Weights> = TENSORS.iter().enumerate().map(|(i, &(_, _, k, n))| synth(k, n, i == 5, 0xD100 + i as u64)).collect();
    for rows in [4096usize, 1000, 129, 257, 4097 - 17, 8192] {
        check_visit(&layer, "synthetic", rows, &st);
    }
}

/// The same on the pack's real tensors of layers `DP_LAYERS` (default 11, 0 and 23), 4,096 and 1,001 rows.
#[test]
fn real_visit_equals_the_shipped_path() {
    gpu!();
    if pk::mini_pack().is_none() {
        not_run("REXL3_INKLING2_LOOP_DIR is not set");
        return;
    }
    let st = Stream::new().unwrap();
    let layers: Vec<usize> = std::env::var("DP_LAYERS")
        .ok()
        .map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect())
        .unwrap_or_else(|| vec![11, 0, 23]);
    for l in layers {
        let layer = load_layer(l).unwrap();
        for rows in [4096usize, 1001] {
            check_visit(&layer, &format!("layer {l}"), rows, &st);
        }
    }
}

/// Rows the decode kernel takes (up to 128) and the switch's off state fall back to the shipped path and still equal it.
#[test]
fn small_row_counts_and_foreign_shapes_run_the_shipped_path() {
    gpu!();
    let st = Stream::new().unwrap();
    let w = synth(2304, 3072, false, 77);
    let other = synth(1024, 1024, true, 78);
    assert!(!dp::takes(&w, 128) && dp::takes(&w, 129));
    assert!(!dp::takes(&other, 4096), "a 1,024 x 1,024 tensor is not a Mini attention shape");
    for (w, rows) in [(&w, 100usize), (&other, 300)] {
        let x = x_for("fb", rows, w.k);
        let mut scratch = DevBuf::zeroed(dp::workspace_bytes(w, rows, 1)).unwrap();
        let mut y = DevBuf::zeroed(rows * w.n * 2).unwrap();
        dp::project_shared(&[w], &x, &mut [&mut y], rows, &mut scratch, &st).unwrap();
        let (want, _) = shipped(w, &x, rows, &st);
        assert!(download(&y, rows * w.n * 2, &st) == want, "fallback differs at {rows} rows");
    }
}

/// Per-visit time (L2 flushed before each launch group) at `DP_ROWS` rows: the six shipped launches against the pipe's groups, for a visit whose k and v
/// inputs are q's (q, gate, r | k, v | o) and for one with three inputs (q, gate, r | k | v | o); the layer is the pack's (`DP_LAYER`, default 11) or
/// random tensors of the same shapes.
#[test]
fn bench_visit() {
    gpu!();
    if std::env::var_os("DP_BENCH").is_none() {
        not_run("DP_BENCH is unset");
        return;
    }
    let st = Stream::new().unwrap();
    let layer = load_layer(env_usize("DP_LAYER", 11))
        .unwrap_or_else(|| TENSORS.iter().enumerate().map(|(i, &(_, _, k, n))| synth(k, n, false, 0xD100 + i as u64)).collect());
    let rows = env_usize("DP_ROWS", 4096);
    let iters = env_usize("DP_ITERS", 9);
    let xq = x_for("xq", rows, 2304);
    let xk = x_for("xk", rows, 2304);
    let xv = x_for("xv", rows, 2304);
    let ao = x_for("ao", rows, 3072);
    let ins: Vec<&DevBuf> = vec![&xq, &xq, &xq, &xk, &xv, &ao];
    let ws_bytes = layer.iter().enumerate().map(|(i, w)| dp::workspace_bytes(w, rows, if i < 3 { 3 } else { 2 })).max().unwrap();
    let mut scratch = DevBuf::zeroed(ws_bytes).unwrap();
    let mut ys: Vec<DevBuf> = layer.iter().map(|w| DevBuf::zeroed(rows * w.n * 2).unwrap()).collect();
    let flush = DevBuf::zeroed(256 << 20).unwrap();
    let mut flush_out = DevBuf::zeroed(16).unwrap();
    let t = EventTimer::new(2).unwrap();
    let mut time = |f: &mut dyn FnMut()| -> f64 {
        let mut ms = Vec::new();
        for it in 0..iters + 2 {
            gb_cuda::moe::read_probe(&flush, 256 << 20, &mut flush_out, &st).unwrap();
            t.record(0, &st).unwrap();
            f();
            t.record(1, &st).unwrap();
            if it >= 2 {
                ms.push(t.ms(0, 1).unwrap() as f64);
            }
        }
        median(&mut ms)
    };
    let ship = time(&mut || {
        for (i, w) in layer.iter().enumerate() {
            exl3_project(w, ins[i], &mut ys[i], rows, Exl3Out::Bf16, &mut scratch, &st).unwrap();
        }
    });
    let mut run = |shared_kv: bool| -> f64 {
        time(&mut || {
            let ys_ptr = ys.as_mut_ptr();
            // SAFETY: the six outputs are distinct elements of `ys`
            let y = |i: usize| unsafe { &mut *ys_ptr.add(i) };
            dp::project_shared(&[&layer[0], &layer[1], &layer[2]], ins[0], &mut [y(0), y(1), y(2)], rows, &mut scratch, &st).unwrap();
            if shared_kv {
                dp::project_shared(&[&layer[3], &layer[4]], ins[0], &mut [y(3), y(4)], rows, &mut scratch, &st).unwrap();
            } else {
                dp::project_shared(&[&layer[3]], ins[3], &mut [y(3)], rows, &mut scratch, &st).unwrap();
                dp::project_shared(&[&layer[4]], ins[4], &mut [y(4)], rows, &mut scratch, &st).unwrap();
            }
            dp::project_shared(&[&layer[5]], ins[5], &mut [y(5)], rows, &mut scratch, &st).unwrap();
        })
    };
    let (shared, distinct) = (run(true), run(false));
    println!(
        "BENCH_VISIT rows {rows}: shipped six launches {ship:.3} ms; pipelined, k and v on q's input {shared:.3} ms ({:+.1}%); pipelined, three inputs {distinct:.3} ms ({:+.1}%); pipe {}",
        (shared / ship - 1.0) * 100.0,
        (distinct / ship - 1.0) * 100.0,
        if dp::enabled() { "on" } else { "off" }
    );
    for (i, (tag, ..)) in TENSORS.iter().enumerate() {
        let (a, b) = (
            time(&mut || exl3_project(&layer[i], ins[i], &mut ys[i], rows, Exl3Out::Bf16, &mut scratch, &st).unwrap()),
            time(&mut || {
                let y: *mut DevBuf = &mut ys[i];
                // SAFETY: the only live borrow of this output
                dp::project_shared(&[&layer[i]], ins[i], &mut [unsafe { &mut *y }], rows, &mut scratch, &st).unwrap()
            }),
        );
        println!("BENCH_VISIT {tag} alone: shipped {a:.3} ms, pipelined {b:.3} ms ({:+.1}%)", (b / a - 1.0) * 100.0);
    }
    let _ = fnv(&[]);
}
