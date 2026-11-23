//! The Inkling 2 Mini's vision tower (`gb_cuda::inkling2::vision`, `Inkling2VisionTower::load_exl3`): 23 blocks of width 1,024 whose
//! q, k, v, out, c_fc and c_proj linears and the two projector linears are 6-bit dense EXL3 groups with BF16 biases, ending in the
//! text width 2,304 (the port spec section 5). Checked on synthetic weights of the real shapes: an image encodes to the same bits alone, in any batch and across the decode and the
//! large-row EXL3 paths, in both bias modes; the staged launches replay from a CUDA graph to the eager bits; `qkv_post3` equals the
//! Small's fused `qkv_post` bit for bit.
//!
//! The real-pack gate (the tower through the host loader against HF's reference on the fixture images) is `gb-model`'s
//! `tests/inkling2_loop_vision.rs`: it needs the image preprocessor, which this crate does not depend on.
//!
//!     NODE=<node> LAB_SRC=<engine worktree> the lab test script test inkling2_loop_vision mini_vision
#![cfg(not(gb_no_cuda))]
#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]
mod common;
mod inkling2_support;

use inkling2_support as pk;

use common::Rng;
use gb_cuda::graph::Graph;
use gb_cuda::inkling2::vision::{
    inv_freq, qkv_post, qkv_post3, BatchPlan, BiasMode, Inkling2VisionTower, TowerImage, MERGE, MERGED, MLP, PATCH_K, PROJ_HIDDEN, WIDTH,
};
use gb_cuda::num::{bf16_to_f32, f32_to_bf16};
use gb_cuda::{device_available, DevBuf, Stream};
use gb_exl3::checkpoint::{Group, LoadedGroup};
use gb_exl3::{Bits, Codebook};

const OUT: usize = 2304;

macro_rules! gpu {
    () => {
        if !device_available() {
            eprintln!("no CUDA device: not run");
            return;
        }
    };
}

fn same_bits<T: Copy + PartialEq + std::fmt::Debug>(what: &str, a: &[T], b: &[T]) {
    assert_eq!(a.len(), b.len(), "{what}: length");
    if let Some(i) = a.iter().zip(b).position(|(x, y)| x != y) {
        panic!("{what}: element {i} differs: {:?} vs {:?}", a[i], b[i]);
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------
// synthetic towers of the real shapes

/// A random 6-bit `mul1` group `[k -> n]` with an exact-bf16 bias when asked (random trellis words, random fp16 scales).
fn synth_group(name: &str, k: usize, n: usize, bias: bool) -> LoadedGroup {
    let bits = 6usize;
    let mut r = Rng(pk::recipe_u(name, 1)[0].to_bits() as u64 ^ 0x5eed);
    let words = (k / 16) * (n / 16) * 16 * bits;
    let trellis: Vec<i16> = (0..words).map(|_| r.next_u64() as i16).collect();
    let group = Group {
        prefix: name.into(),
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
    let scale = |r: &mut Rng, len: usize, amp: f64| -> Vec<f64> {
        (0..len).map(|_| ((r.uniform(-1.0, 1.0) as f64 * amp) as f32 as f64) * if r.next_u64() & 1 == 0 { 1.0 } else { -1.0 }).collect()
    };
    let svh = scale(&mut r, n, 1.0 / (k as f64).sqrt());
    let suh = scale(&mut r, k, 1.0);
    let b = bias.then(|| (0..n).map(|_| bf16_to_f32(f32_to_bf16(r.uniform(-0.5, 0.5))) as f64).collect());
    LoadedGroup { group, trellis, kt: k / 16, nt: n / 16, suh, svh, bias: b }
}

fn synth_plain(name: &str, shape: &[usize]) -> Vec<u16> {
    let n: usize = shape.iter().product();
    if name.ends_with(".gamma") {
        pk::recipe_bf16(name, n, 0.2)
    } else if name.ends_with("ln_pre.weight") || name.ends_with("ln_1.weight") || name.ends_with("ln_2.weight") {
        pk::recipe_gamma(name, n)
    } else if name.ends_with("patch_embedding.weight") {
        pk::recipe_bf16(name, n, 0.05)
    } else if name.ends_with(".bias") {
        pk::recipe_bf16(name, n, 0.1)
    } else {
        pk::recipe_bf16(name, n, 0.3)
    }
}

fn synth_tower(layers: usize, max_rows: usize, mode: BiasMode) -> Inkling2VisionTower {
    let mut plain = |name: &str, shape: &[usize]| -> Result<Vec<u16>, String> { Ok(synth_plain(name, shape)) };
    let mut group = |name: &str| -> Result<LoadedGroup, String> {
        let (k, n, bias) = match name.rsplit('.').next().unwrap() {
            "q_proj" | "k_proj" | "v_proj" | "out_proj" => (WIDTH, WIDTH, true),
            "c_fc" => (WIDTH, MLP, true),
            "c_proj" => (MLP, WIDTH, true),
            "proj_in" => (MERGED, PROJ_HIDDEN, false),
            "proj_out" => (PROJ_HIDDEN, OUT, false),
            other => return Err(format!("no group {other}")),
        };
        Ok(synth_group(name, k, n, bias))
    };
    Inkling2VisionTower::load_exl3(&mut plain, &mut group, layers, max_rows, OUT, mode).unwrap()
}

/// Patches of an image of `rows x cols` tokens: bf16 values in the tower's input range.
fn patches(rows: usize, cols: usize, seed: &str) -> Vec<u16> {
    pk::recipe_bf16(seed, MERGE * MERGE * rows * cols * PATCH_K, 1.1)
}

fn feats(t: &mut Inkling2VisionTower, imgs: &[(Vec<u16>, usize, usize)], st: &Stream) -> Vec<u16> {
    let ims: Vec<TowerImage> = imgs.iter().map(|(p, r, c)| TowerImage { patches: p, rows: *r, cols: *c }).collect();
    t.encode_host(&ims, st).unwrap()
}

/// Every image of a batch encodes to the bits it has alone, in any order, whichever EXL3 path its row count takes (a 25-row image is the
/// decode kernel, a batch of 170 rows the large-row kernel).
#[test]
fn mini_vision_batches_are_row_invariant_across_the_exl3_paths() {
    gpu!();
    let st = Stream::new().unwrap();
    let a = (patches(2, 3, "a"), 2, 3); // 25 tower rows
    let b = (patches(6, 6, "b"), 6, 6); // 145 tower rows
    let c = (patches(1, 5, "c"), 1, 5); // 21 tower rows
    for mode in [BiasMode::Exact, BiasMode::Epilogue] {
        let mut t = synth_tower(2, 25 + 145 + 21, mode);
        assert_eq!(t.out_hidden(), OUT);
        let (fa, fb, fc) =
            (feats(&mut t, &[a.clone()], &st), feats(&mut t, &[b.clone()], &st), feats(&mut t, &[c.clone()], &st));
        assert!(fa.iter().any(|&v| v != 0) && fa.len() == 6 * OUT && fb.len() == 36 * OUT);
        assert!(fa.iter().chain(&fb).all(|&v| bf16_to_f32(v).is_finite()), "{mode:?}: non-finite feature");
        let abc = feats(&mut t, &[a.clone(), b.clone(), c.clone()], &st);
        same_bits("a in [a, b, c]", &abc[..6 * OUT], &fa);
        same_bits("b in [a, b, c]", &abc[6 * OUT..42 * OUT], &fb);
        same_bits("c in [a, b, c]", &abc[42 * OUT..], &fc);
        let cba = feats(&mut t, &[c.clone(), b.clone(), a.clone()], &st);
        same_bits("c in [c, b, a]", &cba[..5 * OUT], &fc);
        same_bits("b in [c, b, a]", &cba[5 * OUT..41 * OUT], &fb);
        same_bits("a in [c, b, a]", &cba[41 * OUT..], &fa);
        eprintln!("{mode:?}: images alone == in any batch, over the decode (<= 128 rows) and large-row EXL3 paths");
    }
}

/// The staged launches under CUDA graph capture, replayed over the same staged inputs, give the eager launches' bits (a decode-path batch
/// and a large-row-path batch).
#[test]
fn mini_vision_graph_replay_equals_eager() {
    gpu!();
    let st = Stream::new().unwrap();
    let small = (patches(2, 3, "g_small"), 2, 3);
    let big = (patches(6, 6, "g_big"), 6, 6);
    let other = (patches(6, 6, "g_other"), 6, 6);
    for (what, img) in [("decode path (25 rows)", &small), ("large-row path (145 rows)", &big)] {
        let mut t = synth_tower(2, 150, BiasMode::Exact);
        let ims = [TowerImage { patches: &img.0, rows: img.1, cols: img.2 }];
        let staged = t.stage(&ims, &st).unwrap();
        t.run(&staged, &st).unwrap();
        st.sync().unwrap();
        let n = staged.tokens() * OUT;
        let eager: Vec<u16> = t.features().to_vec::<u16>().unwrap()[..n].to_vec();
        // another image's features take the buffer, then the same inputs are staged again and the captured launches replayed
        let oims = [TowerImage { patches: &other.0, rows: other.1, cols: other.2 }];
        let ostaged = t.stage(&oims, &st).unwrap();
        t.run(&ostaged, &st).unwrap();
        st.sync().unwrap();
        let foreign: Vec<u16> = t.features().to_vec::<u16>().unwrap()[..n].to_vec();
        assert_ne!(foreign, eager, "the other image must leave different features behind");
        let staged = t.stage(&ims, &st).unwrap();
        let g = Graph::capture(&st, || t.run(&staged, &st)).map_err(|_| "capture").unwrap();
        g.launch(&st).unwrap();
        st.sync().unwrap();
        let replay: Vec<u16> = t.features().to_vec::<u16>().unwrap()[..n].to_vec();
        same_bits(what, &replay, &eager);
        eprintln!("graph replay == eager: {what}");
    }
}

/// `qkv_post3` over three `[rows, 1024]` fp32 matrices is the fused `qkv_post` over the same numbers side by side; with the bias already in
/// the matrices (and none given) it is the same again (the sum is one fp32 add either way).
#[test]
fn mini_vision_qkv_post3_equals_the_fused_post() {
    gpu!();
    let st = Stream::new().unwrap();
    let (rows, row0) = (70usize, 11usize);
    let plan = BatchPlan::new(&[(3, 4), (2, 3)]);
    let total = plan.meta.len();
    assert!(row0 + rows <= total, "{total}");
    let meta = DevBuf::from_slice(&plan.meta).unwrap();
    let freq = DevBuf::from_slice(&inv_freq()).unwrap();
    let acc = pk::recipe_f32("qkv_acc", rows * 3 * WIDTH, 6.0);
    let bias: Vec<u16> = pk::recipe_bf16("qkv_bias", 3 * WIDTH, 0.7);
    let bias_f: Vec<f32> = bias.iter().map(|&b| bf16_to_f32(b)).collect();
    let run_fused = |acc: &[f32], bias: Option<&DevBuf>| -> Vec<u16> {
        let a = DevBuf::from_slice(acc).unwrap();
        let mut out = DevBuf::zeroed(total * 3 * WIDTH * 2).unwrap();
        qkv_post(&a, bias, &meta, &freq, &mut out, row0, rows, &st).unwrap();
        st.sync().unwrap();
        out.to_vec::<u16>().unwrap()
    };
    let split = |acc: &[f32]| -> [DevBuf; 3] {
        let col = |c0: usize| -> Vec<f32> { (0..rows).flat_map(|r| acc[r * 3 * WIDTH + c0..r * 3 * WIDTH + c0 + WIDTH].to_vec()).collect() };
        [DevBuf::from_slice(&col(0)).unwrap(), DevBuf::from_slice(&col(WIDTH)).unwrap(), DevBuf::from_slice(&col(2 * WIDTH)).unwrap()]
    };
    let run_split = |acc: &[f32], bias: Option<&DevBuf>| -> Vec<u16> {
        let [q, k, v] = split(acc);
        let mut out = DevBuf::zeroed(total * 3 * WIDTH * 2).unwrap();
        qkv_post3(&q, &k, &v, WIDTH, bias, &meta, &freq, &mut out, row0, rows, &st).unwrap();
        st.sync().unwrap();
        out.to_vec::<u16>().unwrap()
    };
    let bias_dev = DevBuf::from_slice(&bias).unwrap();
    let fused = run_fused(&acc, Some(&bias_dev));
    let three = run_split(&acc, Some(&bias_dev));
    same_bits("qkv_post3 vs qkv_post", &three, &fused);
    // a row stride wider than the row
    let lda = WIDTH + 64;
    let wide = |c0: usize| -> DevBuf {
        let v: Vec<f32> = (0..rows)
            .flat_map(|r| (0..lda).map(move |c| (r, c)))
            .map(|(r, c)| if c < WIDTH { acc[r * 3 * WIDTH + c0 + c] } else { 9.0 })
            .collect();
        DevBuf::from_slice(&v).unwrap()
    };
    let (q, k, v) = (wide(0), wide(WIDTH), wide(2 * WIDTH));
    let mut out = DevBuf::zeroed(total * 3 * WIDTH * 2).unwrap();
    qkv_post3(&q, &k, &v, lda, Some(&bias_dev), &meta, &freq, &mut out, row0, rows, &st).unwrap();
    st.sync().unwrap();
    same_bits("qkv_post3 at lda 1088", &out.to_vec::<u16>().unwrap(), &fused);
    // the bias folded into the matrices in fp32 and none given
    let folded: Vec<f32> = acc.iter().enumerate().map(|(i, &v)| v + bias_f[i % (3 * WIDTH)]).collect();
    let fused_nb = run_fused(&folded, None);
    same_bits("bias in the matrix (fused)", &fused_nb, &fused);
    same_bits("bias in the matrix (three)", &run_split(&folded, None), &fused);
    // the rows outside [row0, row0 + rows) are untouched
    assert!(fused[..row0 * 3 * WIDTH].iter().all(|&v| v == 0));
    eprintln!("qkv_post3 == qkv_post (bias given, bias folded, lda 1088); rows outside the range untouched");
}
