//! The Inkling 2 Mini's vision path on a GPU, on the real pack (`REXL3_INKLING2_LOOP_DIR`): the tower with its 6-bit EXL3 linears
//! (`gb_cuda::inkling2::vision`) through the family's loader and encoder (`families::inkling2_loop::vision`), the four fixture images of
//! `testdata/inkling2/vision` end to end (decode, preprocess, encode) against `testdata/inkling2_loop/vision/*.ref.f32` (HF transformers'
//! tower in fp32 on the pack's effective weights, at the pinned revision; `gen_vision_ref.py` there), per token:
//!
//! * cosine and the largest element error over the reference row's rms, held to the scale of HF's own bf16 tower against the same
//!   reference (`expected.tsv`);
//! * the batch of all four images equals each image alone, bit for bit;
//! * the two ways to add the BF16 biases (exact in the post kernels, fp16 in the EXL3 epilogue) against each other and the reference
//!   (the decision recorded in `families::inkling2_loop::vision::BIAS_MODE`).
//!
//! The synthetic-weight tests (row invariance, graph replay, `qkv_post3`) are `gb-cuda`'s `tests/inkling2_loop_vision.rs`.
//!
//!     NODE=<node> LAB_SRC=<engine worktree> PKG=gb-model the lab test script test inkling2_loop_vision mini_vision

use gb_cuda::graph::Graph;
use gb_cuda::inkling2::vision::{BiasMode, Inkling2VisionTower, TowerImage};
use gb_cuda::num::bf16_to_f32;
use gb_cuda::{device_available, Stream};
use gb_exl3::f16::{f16_to_f64, f64_to_f16};
use gb_model::families::inkling2_loop::config::Inkling2LoopConfig;
use gb_model::families::inkling2_loop::vision::{load_tower, LoopEncoder, LoopImageFeatures, BIAS_MODE};
use gb_model::pack::Pack;
use gb_model::serve::{FeatureBudget, ImageEncoder};
use gb_vision::inkling2::Inkling2Preprocessing;
use gb_vision::preprocessor::ImagePreprocessor;
use serde_json::Value;
use std::path::{Path, PathBuf};

/// `REXL3_REQUIRE_GPU=1`: a missing device, pack or ids file fails the test instead of letting it pass by not running (set by every gate run).
fn not_run(why: &str) {
    if std::env::var("REXL3_REQUIRE_GPU").as_deref() == Ok("1") {
        panic!("REXL3_REQUIRE_GPU=1 and {why}");
    }
    eprintln!("{why}: not run");
}

const OUT: usize = 2304;

macro_rules! gpu {
    () => {
        if !device_available() {
            not_run("no CUDA device");
            return;
        }
    };
}

fn repo() -> PathBuf {
    std::env::var_os("REXL3_REPO_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../.."))
}

fn pack_dir() -> Option<PathBuf> {
    let d = std::env::var_os("REXL3_INKLING2_LOOP_DIR").map(PathBuf::from).filter(|d| d.is_dir());
    if d.is_none() {
        not_run("REXL3_INKLING2_LOOP_DIR is not a directory");
    }
    d
}

fn cfg_of(dir: &Path) -> Inkling2LoopConfig {
    Inkling2LoopConfig::from_json(
        &serde_json::from_str::<Value>(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap(),
    )
    .unwrap()
}

struct Case {
    file: String,
    rows: usize,
    cols: usize,
    tokens: usize,
    hf_cos_min: f64,
    hf_cos_mean: f64,
    hf_err_over_rms: f64,
}

fn cases() -> Vec<Case> {
    let tsv = std::fs::read_to_string(repo().join("testdata/inkling2_loop/vision/expected.tsv")).expect("expected.tsv");
    tsv.lines()
        .map(|l| {
            let f: Vec<&str> = l.split('\t').collect();
            Case {
                file: f[0].into(),
                rows: f[1].parse().unwrap(),
                cols: f[2].parse().unwrap(),
                tokens: f[3].parse().unwrap(),
                hf_cos_min: f[4].parse().unwrap(),
                hf_cos_mean: f[5].parse().unwrap(),
                hf_err_over_rms: f[6].parse().unwrap(),
            }
        })
        .collect()
}

fn reference(c: &Case) -> Vec<f32> {
    let path = repo().join(format!("testdata/inkling2_loop/vision/{}.ref.f32", c.file.trim_end_matches(".png")));
    let v: Vec<f32> =
        std::fs::read(path).unwrap().chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    assert_eq!(v.len(), c.tokens * OUT, "{}: reference size", c.file);
    v
}

/// Per token: the cosine against the reference and the largest element error over the reference row's rms.
struct Metrics {
    cos_min: f64,
    cos_mean: f64,
    worst_over_rms: f64,
    worst_token: usize,
    /// Tokens at or above cosine 0.999.
    share_999: f64,
}

fn compare(got: &[u16], want: &[f32]) -> Metrics {
    let tokens = want.len() / OUT;
    assert_eq!(got.len(), want.len());
    let (mut cos_min, mut cos_sum, mut worst, mut worst_token, mut good) = (f64::MAX, 0.0, 0.0f64, 0, 0usize);
    for t in 0..tokens {
        let (g, w) = (&got[t * OUT..(t + 1) * OUT], &want[t * OUT..(t + 1) * OUT]);
        let (mut dot, mut gg, mut ww, mut maxd) = (0f64, 0f64, 0f64, 0f64);
        for (a, b) in g.iter().zip(w) {
            let (a, b) = (bf16_to_f32(*a) as f64, *b as f64);
            dot += a * b;
            gg += a * a;
            ww += b * b;
            maxd = maxd.max((a - b).abs());
        }
        let cos = dot / (gg.sqrt() * ww.sqrt());
        cos_min = cos_min.min(cos);
        cos_sum += cos;
        good += (cos >= 0.999) as usize;
        let rel = maxd / (ww / OUT as f64).sqrt();
        if rel > worst {
            (worst, worst_token) = (rel, t);
        }
    }
    Metrics {
        cos_min,
        cos_mean: cos_sum / tokens as f64,
        worst_over_rms: worst,
        worst_token,
        share_999: good as f64 / tokens as f64,
    }
}

fn preprocessed(cs: &[Case]) -> Vec<gb_vision::Preprocessed> {
    let pre = Inkling2Preprocessing::new(4096);
    let dir = repo().join("testdata/inkling2/vision");
    cs.iter()
        .map(|c| {
            let img = pre.decode(&std::fs::read(dir.join(&c.file)).unwrap()).unwrap();
            pre.preprocess(&img).unwrap()
        })
        .collect()
}

fn same_bits(what: &str, a: &[u16], b: &[u16]) {
    assert_eq!(a.len(), b.len(), "{what}: length");
    if let Some(i) = a.iter().zip(b).position(|(x, y)| x != y) {
        panic!("{what}: element {i} differs: {:#06x} vs {:#06x}", a[i], b[i]);
    }
}

/// The gate: the family's encoder (loader, preprocessing, tower, projector) on the pack's real weights against HF's fp32 tower.
#[test]
fn mini_vision_encoder_matches_the_reference_on_the_real_pack() {
    gpu!();
    let Some(dir) = pack_dir() else { return };
    let cs = cases();
    assert_eq!(cs.len(), 4);
    let cfg = cfg_of(&dir);
    let pack = Pack::open(&dir).unwrap();
    let tower = load_tower(&pack, &cfg, 512, BIAS_MODE).unwrap();
    assert_eq!(tower.out_hidden(), OUT);
    eprintln!("tower scratch {:.1} MiB for {} rows", tower.scratch_allocated() as f64 / 1048576.0, tower.max_rows());
    let pre = Inkling2Preprocessing::new(512);
    let mut enc = LoopEncoder::new(tower, FeatureBudget::new(1 << 32), &pre.id(), 512).unwrap();
    for (c, p) in cs.iter().zip(preprocessed(&cs)) {
        let t0 = std::time::Instant::now();
        let out = enc.encode(&p).unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        let f = out.features.downcast::<LoopImageFeatures>().unwrap();
        assert_eq!((out.tokens, f.merged, f.hidden), (c.tokens, (c.rows, c.cols), OUT), "{}", c.file);
        let m = compare(&f.rows, &reference(c));
        eprintln!(
            "{}: {} tokens, {ms:.0} ms; cos min {:.6} mean {:.6} ({:.1}% of tokens >= 0.999), largest error {:.4} of its row rms (token {}); HF bf16 tower: cos min {:.6} mean {:.6}, largest error {:.4}",
            c.file, c.tokens, m.cos_min, m.cos_mean, 100.0 * m.share_999, m.worst_over_rms, m.worst_token, c.hf_cos_min, c.hf_cos_mean, c.hf_err_over_rms
        );
        assert!(f.rows.iter().all(|&v| bf16_to_f32(v).is_finite()), "{}: non-finite feature", c.file);
        // held to HF's own bf16 tower's scale against the same reference
        assert!(m.cos_min >= c.hf_cos_min - 0.003, "{}: cos min {} (HF bf16 {})", c.file, m.cos_min, c.hf_cos_min);
        assert!(m.cos_mean >= c.hf_cos_mean - 3e-4, "{}: cos mean {} (HF bf16 {})", c.file, m.cos_mean, c.hf_cos_mean);
        assert!(
            m.worst_over_rms <= 2.0 * c.hf_err_over_rms,
            "{}: largest error {} of the row rms (HF bf16 {})",
            c.file,
            m.worst_over_rms,
            c.hf_err_over_rms
        );
    }
}

/// Row invariance on the real tower (the batch of the four images is each image alone, bit for bit) and the bias decision: exact bf16
/// biases against the fp16 epilogue, both against the reference.
#[test]
fn mini_vision_batches_and_bias_modes_on_the_real_pack() {
    gpu!();
    let Some(dir) = pack_dir() else { return };
    let cs = cases();
    let cfg = cfg_of(&dir);
    let pack = Pack::open(&dir).unwrap();
    let pre = preprocessed(&cs);
    let imgs: Vec<TowerImage<'_>> =
        cs.iter().zip(&pre).map(|(c, p)| TowerImage { patches: &p.patches, rows: c.rows, cols: c.cols }).collect();
    // scratch for the four images at once: their tokens plus the three CLS rows' worth that `rows_for(tokens, 1)` leaves out
    let tokens: usize = cs.iter().map(|c| c.tokens).sum::<usize>() + 1;
    let st = Stream::new().unwrap();
    let mut exact = load_tower(&pack, &cfg, tokens, BiasMode::Exact).unwrap();
    let alone: Vec<Vec<u16>> = imgs.iter().map(|im| exact.encode_host(std::slice::from_ref(im), &st).unwrap()).collect();
    let all = exact.encode_host(&imgs, &st).unwrap();
    let mut at = 0;
    for (c, a) in cs.iter().zip(&alone) {
        same_bits(&format!("{} in the batch of four", c.file), &all[at..at + a.len()], a);
        at += a.len();
    }
    eprintln!("the batch of four images == each image alone, bit for bit ({} feature rows of {OUT})", at / OUT);
    // CUDA graph replay of the staged launches equals the eager launches on the real tower, image by image (another image's features take
    // the buffer in between, so the replay has to write them)
    for (i, (c, im)) in cs.iter().zip(&imgs).enumerate() {
        let other = &imgs[(i + 1) % imgs.len()];
        let staged = exact.stage(std::slice::from_ref(other), &st).unwrap();
        exact.run(&staged, &st).unwrap();
        let staged = exact.stage(std::slice::from_ref(im), &st).unwrap();
        let graph = Graph::capture(&st, || exact.run(&staged, &st)).map_err(|_| "capture").unwrap();
        graph.launch(&st).unwrap();
        st.sync().unwrap();
        let replay: Vec<u16> = exact.features().to_vec::<u16>().unwrap()[..c.tokens * OUT].to_vec();
        same_bits(&format!("{} graph replay", c.file), &replay, &alone[i]);
    }
    eprintln!("graph replay == eager on the real tower for all four images, bit for bit");
    // the biases: exact bf16 (post kernels) against fp16 (EXL3 epilogue)
    let mut epi = load_tower(&pack, &cfg, tokens, BiasMode::Epilogue).unwrap();
    let (mut total, mut differ, mut worst_diff, mut worst_rel) = (0usize, 0usize, 0f64, 0f64);
    for ((c, im), a) in cs.iter().zip(&imgs).zip(&alone) {
        let got = epi.encode_host(std::slice::from_ref(im), &st).unwrap();
        let want = reference(c);
        let (me, mx) = (compare(&got, &want), compare(a, &want));
        let d = got.iter().zip(a).filter(|(x, y)| x != y).count();
        let diff = got.iter().zip(a).map(|(x, y)| (bf16_to_f32(*x) as f64 - bf16_to_f32(*y) as f64).abs()).fold(0f64, f64::max);
        let row_rms = (want.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / want.len() as f64).sqrt();
        eprintln!(
            "{}: epilogue-fp16 biases: {d} of {} values differ from the exact-bias bits (largest {diff:.3e}); against the reference cos min {:.6} (exact {:.6}), mean {:.6} (exact {:.6}), largest error {:.4} (exact {:.4}) of the row rms",
            c.file, got.len(), me.cos_min, mx.cos_min, me.cos_mean, mx.cos_mean, me.worst_over_rms, mx.worst_over_rms
        );
        total += got.len();
        differ += d;
        worst_diff = worst_diff.max(diff);
        worst_rel = worst_rel.max(diff / row_rms);
    }
    // what the 3 fp16-inexact bias values alone do: the exact path with the biases pre-rounded through fp16 (a bf16 value rounded to fp16
    // is a bf16 value again, so the post kernels take them unchanged; every other operation is identical)
    let inexact = std::cell::Cell::new(0usize);
    let mut via16 = {
        let mut plain = |name: &str, shape: &[usize]| pack.bf16(name, shape).map_err(|e| e.to_string());
        let mut group = |name: &str| {
            let mut g = pack.group(name).map_err(|e| e.to_string())?;
            if let Some(b) = g.bias.as_mut() {
                for v in b.iter_mut() {
                    let r = f16_to_f64(f64_to_f16(*v));
                    inexact.set(inexact.get() + (r != *v) as usize);
                    *v = r;
                }
            }
            Ok(g)
        };
        Inkling2VisionTower::load_exl3(
            &mut plain,
            &mut group,
            cfg.vision.layers,
            Inkling2VisionTower::rows_for(tokens, 1),
            OUT,
            BiasMode::Exact,
        )
        .unwrap()
    };
    assert_eq!(inexact.get(), 3, "the pack's bias values that fp16 cannot hold");
    let (mut total16, mut differ16) = (0usize, 0usize);
    for ((c, im), a) in cs.iter().zip(&imgs).zip(&alone) {
        let got = via16.encode_host(std::slice::from_ref(im), &st).unwrap();
        let d = got.iter().zip(a).filter(|(x, y)| x != y).count();
        eprintln!(
            "{}: the 3 fp16-inexact biases rounded through fp16 (everything else exact): {d} of {} feature values differ",
            c.file,
            got.len()
        );
        total16 += got.len();
        differ16 += d;
    }
    eprintln!("fp16-rounded biases (3 values, worst error 2.98e-8): {differ16} of {total16} feature values differ from the exact-bias bits");
    eprintln!("bias modes: {differ} of {total} feature values differ (largest difference {worst_diff:.3e}, {worst_rel:.3e} of the images' rms)");
}
