//! The Mini's dense EXL3 prefill pipe (`gb_cuda::inkling2::dense_pipe`, `csrc/inkling2_dense_pipe.cu`) against the shipped large-row path
//! (`exl3_project` -> `gb_exl3_linear_big`): the replicas and variants are compared bit for bit on a real visit's six tensors at 4,096
//! rows, and timed (`DP_BENCH=1`) with the L2 flushed between launches. Needs the Mini pack (`REXL3_INKLING2_LOOP_DIR`; the lab test script sets it).
//!
//!     NODE=<node> LAB_SRC=<engine worktree> the lab test script test inkling2_dense_pipe replica
//!     NODE=<node> TEST_ENV='DP_BENCH=1' LAB_SRC=<engine worktree> the lab test script run inkling2_dense_pipe bench_
#![cfg(not(gb_no_cuda))]
#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]
mod common;
mod inkling2_support;

use inkling2_support as pk;

use gb_cuda::exl3_linear::Exl3Weights;
use gb_cuda::inkling2::dense_pipe as dp;
use gb_cuda::inkling2::linear::{exl3_project, exl3_workspace_bytes, Exl3Out};
use gb_cuda::graph::{fork, join, wait};
use gb_cuda::moe::EventTimer;
use gb_cuda::rt::Event;
use gb_cuda::{device_available, DevBuf, Stream};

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

fn load_layer(layer: usize) -> Option<Vec<(&'static str, Exl3Weights)>> {
    let ck = pk::mini_pack()?;
    Some(
        TENSORS
            .iter()
            .map(|&(tag, name, k, n)| {
                let lg = ck.load_group(&format!("model.llm.layers.{layer}.attn.{name}")).unwrap_or_else(|e| panic!("{tag}: {e}"));
                assert_eq!((lg.group.k, lg.group.n), (k, n), "{tag}");
                (tag, Exl3Weights::from_loaded(&lg).unwrap())
            })
            .collect(),
    )
}

fn x_for(tag: &str, rows: usize, k: usize) -> DevBuf {
    DevBuf::from_slice(&pk::recipe_bf16(&format!("dp_x_{tag}_{k}"), rows * k, 2.0)).unwrap()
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

/// The replica of the shipped path (the rotation kernel, then variant 0 of the GEMM) equals `exl3_project` bit for bit on the real tensors.
#[test]
fn replica_equals_forward_big() {
    gpu!();
    let Some(layer) = load_layer(env_usize("DP_LAYER", 11)) else {
        not_run("REXL3_INKLING2_LOOP_DIR is not set");
        return;
    };
    let st = Stream::new().unwrap();
    let rows = env_usize("DP_ROWS", 4096);
    for (tag, w) in &layer {
        let x = x_for(tag, rows, w.k);
        let mut ws = DevBuf::zeroed(exl3_workspace_bytes(w, rows)).unwrap();
        let mut y0 = DevBuf::zeroed(rows * w.n * 2).unwrap();
        exl3_project(w, &x, &mut y0, rows, Exl3Out::Bf16, &mut ws, &st).unwrap();
        let want = download(&y0, rows * w.n * 2, &st);
        let want_xf = download(&ws, w.big_workspace_bytes(rows), &st);
        let mut xf = DevBuf::zeroed(w.big_workspace_bytes(rows)).unwrap();
        dp::lab_rot(w, &x, &mut xf, rows, &st).unwrap();
        assert!(download(&xf, w.big_workspace_bytes(rows), &st) == want_xf, "{tag}: the replica rotation differs from rot_in_frag");
        let mut y = DevBuf::zeroed(rows * w.n * 2).unwrap();
        dp::lab_gemm(0, w, &xf, &mut y, rows, &st).unwrap();
        assert!(download(&y, rows * w.n * 2, &st) == want, "{tag}: the replica GEMM differs from the shipped one");
        // the load-schedule variants change when words are read, never which
        for v in [1, 2, 3, 20, 21, 22, 23, 24, 25, 26, 27, 40, 41, 42, 43, 44, 45, 46, 47, 70, 71, 72, 73, 74, 75, 110, 111, 112, 113, 114] {
            let mut yv = DevBuf::zeroed(rows * w.n * 2).unwrap();
            dp::lab_gemm(v, w, &xf, &mut yv, rows, &st).unwrap();
            assert!(download(&yv, rows * w.n * 2, &st) == want, "{tag}: variant {v} differs");
        }
        for v in [0, 1, 5] {
            let mut yv = DevBuf::zeroed(rows * w.n * 2).unwrap();
            dp::lab_dp(v, w, &xf, &mut yv, rows, None, &st).unwrap();
            assert!(download(&yv, rows * w.n * 2, &st) == want, "{tag}: production variant {v} differs");
        }
        eprintln!("{tag} {}x{}: replica rotation, GEMM and the schedule variants equal the shipped path (fnv {:016x})", w.k, w.n, fnv(&want));
    }
}

/// Stage split of one visit's six tensors at `DP_ROWS` rows: the shipped path, the rotation and the GEMM variants, L2 flushed before each launch.
#[test]
fn bench_dense_stage_split() {
    gpu!();
    if std::env::var_os("DP_BENCH").is_none() {
        not_run("DP_BENCH is unset");
        return;
    }
    let Some(layer) = load_layer(env_usize("DP_LAYER", 11)) else {
        not_run("REXL3_INKLING2_LOOP_DIR is not set");
        return;
    };
    let st = Stream::new().unwrap();
    let rows = env_usize("DP_ROWS", 4096);
    let iters = env_usize("DP_ITERS", 7);
    let variants: Vec<i32> = std::env::var("DP_VARIANTS")
        .ok()
        .map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect())
        .unwrap_or_else(|| vec![0, 40, 100, 110, 111, 112, 113, 114]);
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
    let (mut tot_ship, mut tot_rot, mut tot_gemm) = (0.0, 0.0, 0.0);
    for (tag, w) in &layer {
        let x = x_for(tag, rows, w.k);
        let mut ws = DevBuf::zeroed(exl3_workspace_bytes(w, rows)).unwrap();
        let mut y = DevBuf::zeroed(rows * w.n * 2).unwrap();
        let flops = 2.0 * rows as f64 * w.k as f64 * w.n as f64;
        let ship = time(&mut || exl3_project(w, &x, &mut y, rows, Exl3Out::Bf16, &mut ws, &st).unwrap());
        let mut xf = DevBuf::zeroed(w.big_workspace_bytes(rows)).unwrap();
        let rot = time(&mut || dp::lab_rot(w, &x, &mut xf, rows, &st).unwrap());
        print!("BENCH_DENSE {tag} {}x{} rows {rows}: shipped {ship:.3} ms ({:.1} TFLOP/s), rot {rot:.3}", w.k, w.n, flops / ship / 1e9);
        let mut line = String::new();
        let mut g0 = 0.0;
        for &v in &variants {
            let g = time(&mut || dp::lab_gemm(v, w, &xf, &mut y, rows, &st).unwrap());
            if v == 0 {
                g0 = g;
            }
            line += &format!(" v{v} {g:.3}");
        }
        println!(", gemm{line}");
        tot_ship += ship;
        tot_rot += rot;
        tot_gemm += g0;
    }
    println!("BENCH_DENSE visit total: shipped {tot_ship:.3} ms, rot {tot_rot:.3}, replica gemm {tot_gemm:.3}");
}

/// L2 read bandwidth: blocks stream a buffer that fits L2 (the A fragments of 64 rows, the trellis of a layer, 4 MB and 16 MB).
#[test]
fn bench_l2_read_bandwidth() {
    gpu!();
    if std::env::var_os("DP_BENCH").is_none() {
        not_run("DP_BENCH is unset");
        return;
    }
    let st = Stream::new().unwrap();
    let buf = DevBuf::zeroed(32 << 20).unwrap();
    let mut out = DevBuf::zeroed(1 << 16).unwrap();
    let t = EventTimer::new(2).unwrap();
    for &(mb, blocks, reps) in &[(1usize, 96usize, 64usize), (4, 96, 16), (4, 192, 16), (8, 192, 8), (16, 192, 4), (16, 384, 4)] {
        let bytes = mb << 20;
        let mut ms = Vec::new();
        for it in 0..5 {
            t.record(0, &st).unwrap();
            dp::lab_l2read(&buf, bytes, reps, blocks, &mut out, &st).unwrap();
            t.record(1, &st).unwrap();
            if it >= 1 {
                ms.push(t.ms(0, 1).unwrap() as f64);
            }
        }
        let m = median(&mut ms);
        println!("BENCH_L2 buf {mb} MiB, {blocks} blocks x {reps} reps: {m:.3} ms = {:.0} GB/s", (blocks * reps) as f64 * bytes as f64 / m / 1e6);
    }
}

/// The hosted rotation: a GEMM kernel that also rotates another tensor's input leaves that rotation's fragments bit for bit as the rotation kernel does,
/// and its own output unchanged; the chained visit (rotation of q, then each GEMM hosting the next tensor's rotation) gives the six outputs of
/// the shipped path.
#[test]
fn hosted_rotation_and_chained_visit_equal_the_shipped_path() {
    gpu!();
    let Some(layer) = load_layer(env_usize("DP_LAYER", 11)) else {
        not_run("REXL3_INKLING2_LOOP_DIR is not set");
        return;
    };
    let st = Stream::new().unwrap();
    for rows in [env_usize("DP_ROWS", 4096), 1000, 77_usize.max(129)] {
        // the six tensors on three inputs: xq for q, gate, r; xk; xv; ao for o
        let xq = x_for("xq", rows, 2304);
        let xk = x_for("xk", rows, 2304);
        let xv = x_for("xv", rows, 2304);
        let ao = x_for("ao", rows, 3072);
        let ins: Vec<&DevBuf> = vec![&xq, &xq, &xq, &xk, &xv, &ao];
        // shipped
        let mut want = Vec::new();
        for (i, (tag, w)) in layer.iter().enumerate() {
            let mut ws = DevBuf::zeroed(exl3_workspace_bytes(w, rows)).unwrap();
            let mut y = DevBuf::zeroed(rows * w.n * 2).unwrap();
            exl3_project(w, ins[i], &mut y, rows, Exl3Out::Bf16, &mut ws, &st).unwrap();
            want.push((tag, download(&y, rows * w.n * 2, &st)));
        }
        // chained: order q, gate, r, k, v (each hosts the next one's rotation), then o
        let big = layer.iter().map(|(_, w)| w.big_workspace_bytes(rows)).max().unwrap();
        let mut bufs = [DevBuf::zeroed(big).unwrap(), DevBuf::zeroed(big).unwrap()];
        dp::lab_rot(&layer[0].1, ins[0], &mut bufs[0], rows, &st).unwrap();
        let mut got: Vec<Vec<u8>> = Vec::new();
        for i in 0..5 {
            let w = &layer[i].1;
            let mut y = DevBuf::zeroed(rows * w.n * 2).unwrap();
            let (cur, nxt) = if i % 2 == 0 { (0, 1) } else { (1, 0) };
            let (a, b) = bufs.split_at_mut(1);
            let (cur_b, nxt_b) = if cur == 0 { (&a[0], &mut b[0]) } else { (&b[0], &mut a[0]) };
            let hw = &layer[i + 1].1;
            let _ = nxt;
            if i + 1 < 5 {
                dp::lab_dp(0, w, cur_b, &mut y, rows, Some((hw, ins[i + 1], nxt_b)), &st).unwrap();
            } else {
                dp::lab_dp(0, w, cur_b, &mut y, rows, None, &st).unwrap();
            }
            got.push(download(&y, rows * w.n * 2, &st));
        }
        // o: its own rotation, then the kernel
        let wo = &layer[5].1;
        let mut xo = DevBuf::zeroed(wo.big_workspace_bytes(rows)).unwrap();
        dp::lab_rot(wo, &ao, &mut xo, rows, &st).unwrap();
        let mut yo = DevBuf::zeroed(rows * wo.n * 2).unwrap();
        dp::lab_dp(0, wo, &xo, &mut yo, rows, None, &st).unwrap();
        got.push(download(&yo, rows * wo.n * 2, &st));
        for (i, (tag, y)) in want.iter().enumerate() {
            assert!(&got[i] == y, "{tag}: chained output differs at {rows} rows");
        }
        eprintln!("chained visit at {rows} rows equals the shipped path on all six tensors");
    }
}

/// Per-visit time at `DP_ROWS` rows (L2 flushed before the visit): the shipped six launches against the chained sequence.
#[test]
fn bench_chained_visit() {
    gpu!();
    if std::env::var_os("DP_BENCH").is_none() {
        not_run("DP_BENCH is unset");
        return;
    }
    let Some(layer) = load_layer(env_usize("DP_LAYER", 11)) else {
        not_run("REXL3_INKLING2_LOOP_DIR is not set");
        return;
    };
    let st = Stream::new().unwrap();
    let rows = env_usize("DP_ROWS", 4096);
    let iters = env_usize("DP_ITERS", 9);
    let xq = x_for("xq", rows, 2304);
    let xk = x_for("xk", rows, 2304);
    let xv = x_for("xv", rows, 2304);
    let ao = x_for("ao", rows, 3072);
    let ins: Vec<&DevBuf> = vec![&xq, &xq, &xq, &xk, &xv, &ao];
    let big = layer.iter().map(|(_, w)| w.big_workspace_bytes(rows)).max().unwrap();
    let mut ws = DevBuf::zeroed(big).unwrap();
    let mut bufs = [DevBuf::zeroed(big).unwrap(), DevBuf::zeroed(big).unwrap()];
    let mut ys: Vec<DevBuf> = layer.iter().map(|(_, w)| DevBuf::zeroed(rows * w.n * 2).unwrap()).collect();
    let flush = DevBuf::zeroed(256 << 20).unwrap();
    let mut flush_out = DevBuf::zeroed(16).unwrap();
    let t = EventTimer::new(2).unwrap();
    let variants: Vec<i32> = std::env::var("DP_VARIANTS").ok().map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect()).unwrap_or_else(|| vec![5, 0, 1, 2, 3, 4]);
    let mut shipped = Vec::new();
    let mut chained: Vec<Vec<f64>> = variants.iter().map(|_| Vec::new()).collect();
    let mut plain: Vec<Vec<f64>> = variants.iter().map(|_| Vec::new()).collect();
    for it in 0..iters + 2 {
        gb_cuda::moe::read_probe(&flush, 256 << 20, &mut flush_out, &st).unwrap();
        t.record(0, &st).unwrap();
        for (i, (_, w)) in layer.iter().enumerate() {
            exl3_project(w, ins[i], &mut ys[i], rows, Exl3Out::Bf16, &mut ws, &st).unwrap();
        }
        t.record(1, &st).unwrap();
        if it >= 2 {
            shipped.push(t.ms(0, 1).unwrap() as f64);
        }
        for (vi, &v) in variants.iter().enumerate() {
            gb_cuda::moe::read_probe(&flush, 256 << 20, &mut flush_out, &st).unwrap();
            t.record(0, &st).unwrap();
            for (i, (_, w)) in layer.iter().enumerate() {
                dp::lab_rot(w, ins[i], &mut ws, rows, &st).unwrap();
                dp::lab_dp(v, w, &ws, &mut ys[i], rows, None, &st).unwrap();
            }
            t.record(1, &st).unwrap();
            if it >= 2 {
                plain[vi].push(t.ms(0, 1).unwrap() as f64);
            }
            gb_cuda::moe::read_probe(&flush, 256 << 20, &mut flush_out, &st).unwrap();
            t.record(0, &st).unwrap();
            dp::lab_rot(&layer[0].1, ins[0], &mut bufs[0], rows, &st).unwrap();
            for i in 0..5 {
                let w = &layer[i].1;
                let (a, b) = bufs.split_at_mut(1);
                let (cur_b, nxt_b) = if i % 2 == 0 { (&a[0], &mut b[0]) } else { (&b[0], &mut a[0]) };
                let hw = &layer[i + 1].1;
                if i + 1 < 5 {
                    dp::lab_dp(v, w, cur_b, &mut ys[i], rows, Some((hw, ins[i + 1], nxt_b)), &st).unwrap();
                } else {
                    dp::lab_dp(v, w, cur_b, &mut ys[i], rows, None, &st).unwrap();
                }
            }
            let wo = &layer[5].1;
            dp::lab_rot(wo, &ao, &mut ws, rows, &st).unwrap();
            dp::lab_dp(v, wo, &ws, &mut ys[5], rows, None, &st).unwrap();
            t.record(1, &st).unwrap();
            if it >= 2 {
                chained[vi].push(t.ms(0, 1).unwrap() as f64);
            }
        }
    }
    let s = median(&mut shipped);
    print!("BENCH_VISIT rows {rows}: shipped six launches {s:.3} ms");
    for (vi, &v) in variants.iter().enumerate() {
        let c = median(&mut chained[vi]);
        let pl = median(&mut plain[vi]);
        print!(", v{v}: rot+kernel x6 {pl:.3} ms ({:+.1}%), chained {c:.3} ms ({:+.1}%)", (pl / s - 1.0) * 100.0, (c / s - 1.0) * 100.0);
    }
    println!();
}

/// The rotations of a visit on a second, lower-priority stream while the GEMMs run on the first: the per-visit time against the serial chain.
#[test]
fn bench_overlapped_visit() {
    gpu!();
    if std::env::var_os("DP_BENCH").is_none() {
        not_run("DP_BENCH is unset");
        return;
    }
    let Some(layer) = load_layer(env_usize("DP_LAYER", 11)) else {
        not_run("REXL3_INKLING2_LOOP_DIR is not set");
        return;
    };
    let rows = env_usize("DP_ROWS", 4096);
    let iters = env_usize("DP_ITERS", 9);
    let st = Stream::new_high_priority(true).unwrap();
    let side = Stream::new_nonblocking().unwrap();
    let xq = x_for("xq", rows, 2304);
    let xk = x_for("xk", rows, 2304);
    let xv = x_for("xv", rows, 2304);
    let ao = x_for("ao", rows, 3072);
    let ins: Vec<&DevBuf> = vec![&xq, &xq, &xq, &xk, &xv, &ao];
    let big = layer.iter().map(|(_, w)| w.big_workspace_bytes(rows)).max().unwrap();
    let mut xfs: Vec<DevBuf> = (0..6).map(|_| DevBuf::zeroed(big).unwrap()).collect();
    let mut ys: Vec<DevBuf> = layer.iter().map(|(_, w)| DevBuf::zeroed(rows * w.n * 2).unwrap()).collect();
    let flush = DevBuf::zeroed(256 << 20).unwrap();
    let mut flush_out = DevBuf::zeroed(16).unwrap();
    let t = EventTimer::new(2).unwrap();
    let evs: Vec<Event> = (0..8).map(|_| Event::new().unwrap()).collect();
    let (mut serial, mut overl) = (Vec::new(), Vec::new());
    let mut check: Option<Vec<u8>> = None;
    for it in 0..iters + 2 {
        // serial: every rotation then its kernel on one stream
        gb_cuda::moe::read_probe(&flush, 256 << 20, &mut flush_out, &st).unwrap();
        t.record(0, &st).unwrap();
        for (i, (_, w)) in layer.iter().enumerate() {
            dp::lab_rot(w, ins[i], &mut xfs[i], rows, &st).unwrap();
            dp::lab_dp(5, w, &xfs[i], &mut ys[i], rows, None, &st).unwrap();
        }
        t.record(1, &st).unwrap();
        if it >= 2 {
            serial.push(t.ms(0, 1).unwrap() as f64);
        }
        if it == 0 {
            check = Some(download(&ys[1], rows * layer[1].1.n * 2, &st));
        }
        // overlapped: gate, r, k, v rotated on the side stream while q's kernel and the others run
        gb_cuda::moe::read_probe(&flush, 256 << 20, &mut flush_out, &st).unwrap();
        t.record(0, &st).unwrap();
        fork(&st, &side, &evs[0]).unwrap();
        for i in 1..5 {
            dp::lab_rot(&layer[i].1, ins[i], &mut xfs[i], rows, &side).unwrap();
            evs[i].record(&side).unwrap();
        }
        dp::lab_rot(&layer[0].1, ins[0], &mut xfs[0], rows, &st).unwrap();
        for i in 0..5 {
            if i > 0 {
                wait(&st, &evs[i]).unwrap();
            }
            dp::lab_dp(5, &layer[i].1, &xfs[i], &mut ys[i], rows, None, &st).unwrap();
        }
        dp::lab_rot(&layer[5].1, ins[5], &mut xfs[5], rows, &st).unwrap();
        dp::lab_dp(5, &layer[5].1, &xfs[5], &mut ys[5], rows, None, &st).unwrap();
        join(&st, &side, &evs[7]).unwrap();
        t.record(1, &st).unwrap();
        if it >= 2 {
            overl.push(t.ms(0, 1).unwrap() as f64);
        }
        if it == 0 {
            assert!(check.as_ref().unwrap() == &download(&ys[1], rows * layer[1].1.n * 2, &st), "overlapped gate output differs");
        }
    }
    let (s, o) = (median(&mut serial), median(&mut overl));
    println!("BENCH_OVERLAP rows {rows}: serial rot+kernel x6 {s:.3} ms, rotations of gate/r/k/v on a side stream {o:.3} ms ({:+.1}%)", (o / s - 1.0) * 100.0);
}
