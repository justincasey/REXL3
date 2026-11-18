//! Inkling 2's vision path on a GPU (`vision_inkling2`): the tower (`gb_cuda::inkling2::vision`) through the family's encoder
//! (`families::inkling2::vision`), checked
//!
//! * for batch invariance: a batch of images encodes to the same bits as each image alone (synthetic weights, and the real pack);
//! * against committed golden hashes (`testdata/gpu/golden_inkling2_vision.txt`, synthetic weights; `REXL3_GOLDEN_OUT=FILE` rewrites);
//! * against HF transformers' Inkling2 tower (CPU, @fc00b5b3) on the real pack (`REXL3_INKLING2_DIR`): every fixture image of
//!   `testdata/inkling2/vision` end to end (decode, preprocess, encode) against the reduced digests in `expected.json`, and, with
//!   `REXL3_INKLING2_VISION_REF` (the directory `gen_vision_ref.py --out` wrote), per token against HF's full features.
//!
//! The tower runs eagerly (no CUDA graph: every image has its own shape).
//!
//!     cargo test --release -p gb-model --test inkling2_vision -- --test-threads=1 --nocapture
//!     cargo test --release -p gb-model --test inkling2_vision -- --ignored --nocapture bench_      # timings

use gb_cuda::inkling2::vision::{Inkling2VisionTower, TowerImage, OUT_HIDDEN, PATCH_K};
use gb_cuda::num::bf16_to_f32;
use gb_cuda::{device_available, Stream};
use gb_model::families::inkling2::config::Inkling2Config;
use gb_model::families::inkling2::vision::{load_tower, Inkling2Encoder, Inkling2ImageFeatures};
use gb_model::pack::Pack;
use gb_model::serve::{FeatureBudget, ImageEncoder};
use gb_vision::inkling2::Inkling2Preprocessing;
use gb_vision::preprocessor::ImagePreprocessor;
use serde_json::Value;
use std::path::{Path, PathBuf};

macro_rules! gpu {
    () => {
        if !device_available() {
            eprintln!("no CUDA device: not run");
            return;
        }
    };
}

fn repo() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn splitmix(i: u64) -> u64 {
    let mut z = i.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Uniform in [-1, 1) from a counter.
fn unit(i: u64) -> f64 {
    (splitmix(i) >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
}

fn bf16(x: f64) -> u16 {
    gb_cuda::num::f32_to_bf16(x as f32)
}

/// A synthetic tower weight: LayerNorm gains near 1, layer scales near 0.1, the rest small, seeded by the name.
fn synth(name: &str, shape: &[usize]) -> Result<Vec<u16>, String> {
    let seed = name.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ b as u64).wrapping_mul(0x0100_0000_01b3));
    let n: usize = shape.iter().product();
    let (base, scale) = if name.contains("ln_") && name.ends_with("weight") {
        (1.0, 0.1)
    } else if name.ends_with("gamma") {
        (0.1, 0.05)
    } else if shape.len() == 2 {
        (0.0, (3.0 / shape[shape.len() - 1] as f64).sqrt())
    } else {
        (0.0, 0.05)
    };
    Ok((0..n).map(|i| bf16(base + scale * unit(seed.wrapping_add(i as u64)))).collect())
}

/// Random patches in the normalised range, `[4 * rows * cols, PATCH_K]` bf16.
fn patches(rows: usize, cols: usize, seed: u64) -> Vec<u16> {
    (0..4 * rows * cols * PATCH_K).map(|i| bf16(unit(seed * 1_000_003 + i as u64))).collect()
}

fn synth_tower(layers: usize, max_rows: usize) -> Inkling2VisionTower {
    Inkling2VisionTower::load(&mut synth, layers, max_rows).unwrap()
}

fn hash(v: &[u16]) -> u64 {
    v.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &x| {
        let h = (h ^ (x & 0xff) as u64).wrapping_mul(0x0100_0000_01b3);
        (h ^ (x >> 8) as u64).wrapping_mul(0x0100_0000_01b3)
    })
}

/// Encode `grids` as one batch and each alone; the rows must be the same bits.
fn assert_batch_invariant(tower: &mut Inkling2VisionTower, imgs: &[(Vec<u16>, usize, usize)], st: &Stream) {
    let batch: Vec<TowerImage<'_>> = imgs.iter().map(|(p, r, c)| TowerImage { patches: p, rows: *r, cols: *c }).collect();
    let together = tower.encode_host(&batch, st).unwrap();
    let mut alone = Vec::new();
    for im in &batch {
        alone.extend(tower.encode_host(std::slice::from_ref(im), st).unwrap());
    }
    assert_eq!(together.len(), alone.len());
    let first_diff = together.iter().zip(&alone).position(|(a, b)| a != b);
    assert!(first_diff.is_none(), "batched rows differ from solo rows at value {first_diff:?}");
    // and a different order of the same images gives each its same rows
    let rev: Vec<TowerImage<'_>> = batch.iter().rev().copied().collect();
    let reversed = tower.encode_host(&rev, st).unwrap();
    let mut at = 0;
    for im in batch.iter().rev() {
        let n = im.tokens() * OUT_HIDDEN;
        let start: usize =
            batch.iter().take_while(|b| !std::ptr::eq(b.patches, im.patches)).map(|b| b.tokens() * OUT_HIDDEN).sum();
        assert_eq!(&reversed[at..at + n], &together[start..start + n], "an image's rows moved with its batch position");
        at += n;
    }
}

#[test]
fn a_batch_encodes_to_the_bits_of_each_image_alone() {
    gpu!();
    let st = Stream::new().unwrap();
    let imgs = vec![(patches(3, 5, 1), 3, 5), (patches(1, 1, 2), 1, 1), (patches(7, 2, 3), 7, 2)];
    let rows = imgs.iter().map(|(_, r, c)| Inkling2VisionTower::rows_for(r * c, 1)).sum();
    let mut t = synth_tower(3, rows);
    assert_batch_invariant(&mut t, &imgs, &st);
    // a scratch far larger than the batch (another chunking of the fp32 projections) gives the same bits
    let mut big = synth_tower(3, 4 * rows + 300);
    let small = t.encode_host(&[TowerImage { patches: &imgs[0].0, rows: 3, cols: 5 }], &st).unwrap();
    let large = big.encode_host(&[TowerImage { patches: &imgs[0].0, rows: 3, cols: 5 }], &st).unwrap();
    assert_eq!(small, large, "the projection chunking changed bits");
    // and a batch over the scratch is refused, not truncated
    assert!(t.encode(&[TowerImage { patches: &patches(9, 9, 4), rows: 9, cols: 9 }], &st).is_err());
}

fn golden_lines() -> Vec<String> {
    let st = Stream::new().unwrap();
    let mut t = synth_tower(2, 2048);
    let mut lines = Vec::new();
    for (rows, cols, seed) in [(1usize, 1usize, 11u64), (2, 3, 12), (6, 4, 13)] {
        let p = patches(rows, cols, seed);
        let f = t.encode_host(&[TowerImage { patches: &p, rows, cols }], &st).unwrap();
        lines.push(format!("vision layers=2 grid={rows}x{cols} {:016x}", hash(&f)));
    }
    lines
}

/// Golden hashes of the tower on seeded synthetic weights and patches: a change that moves a bit shows up here.
#[test]
fn golden_inkling2_vision_hashes() {
    gpu!();
    let lines = golden_lines().join("\n") + "\n";
    if let Ok(path) = std::env::var("REXL3_GOLDEN_OUT") {
        std::fs::write(&path, &lines).unwrap();
        eprintln!("wrote {path}");
        return;
    }
    let committed = repo().join("testdata/gpu/golden_inkling2_vision.txt");
    let want = std::fs::read_to_string(&committed).unwrap_or_else(|e| panic!("{}: {e}", committed.display()));
    assert_eq!(lines, want, "golden hashes moved (REXL3_GOLDEN_OUT=FILE rewrites them)");
}

// ---------------------------------------------------------------------------------------------------------------------------------
// the real pack

fn pack_dir() -> Option<PathBuf> {
    let d = std::env::var_os("REXL3_INKLING2_DIR").map(PathBuf::from);
    if d.is_none() {
        eprintln!("REXL3_INKLING2_DIR unset: not run");
    }
    d
}

fn real_encoder(dir: &Path, max_tokens: usize) -> Inkling2Encoder {
    let root: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
    let cfg = Inkling2Config::from_json(&root).unwrap();
    let pack = Pack::open(dir).unwrap();
    let tower = load_tower(&pack, &cfg, max_tokens).unwrap();
    let pre = Inkling2Preprocessing::new(max_tokens);
    Inkling2Encoder::new(tower, FeatureBudget::new(1 << 32), &pre.id(), max_tokens).unwrap()
}

fn fixtures() -> (PathBuf, Value) {
    let d = repo().join("testdata/inkling2/vision");
    let v = serde_json::from_str(&std::fs::read_to_string(d.join("expected.json")).unwrap()).unwrap();
    (d, v)
}

fn rows_f32(f: &Inkling2ImageFeatures) -> Vec<f32> {
    f.rows.iter().map(|&b| bf16_to_f32(b)).collect()
}

/// Per-token cosine (min, mean, share of tokens at or above 0.999) and the max abs difference of `got` against `want`, both
/// `[tokens, OUT_HIDDEN]`.
fn compare(got: &[f32], want: &[f32]) -> (f64, f64, f64, f64) {
    let (mut min, mut sum, mut max_abs, mut good) = (f64::INFINITY, 0.0, 0f64, 0usize);
    let tokens = got.len() / OUT_HIDDEN;
    for (a, b) in got.chunks_exact(OUT_HIDDEN).zip(want.chunks_exact(OUT_HIDDEN)) {
        let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
        for (&x, &y) in a.iter().zip(b) {
            let (x, y) = (x as f64, y as f64);
            ab += x * y;
            aa += x * x;
            bb += y * y;
            max_abs = max_abs.max((x - y).abs());
        }
        let c = ab / (aa.sqrt() * bb.sqrt());
        min = min.min(c);
        sum += c;
        good += (c >= 0.999) as usize;
    }
    (min, sum / tokens as f64, good as f64 / tokens as f64, max_abs)
}

/// The fixtures end to end on the real pack against HF: the reduced digests always, the full features when the reference directory is
/// given. Also: the four images as one batch give each image's bits.
#[test]
fn the_tower_matches_hf_transformers_on_the_real_pack() {
    gpu!();
    let Some(dir) = pack_dir() else { return };
    let mut enc = real_encoder(&dir, 4096);
    let pre = Inkling2Preprocessing::new(4096);
    let (fx, exp) = fixtures();
    let refdir = std::env::var_os("REXL3_INKLING2_VISION_REF").map(PathBuf::from);
    let dirs: Vec<Vec<f64>> =
        (0..8u64).map(|k| (0..OUT_HIDDEN as u64).map(|j| unit(k * OUT_HIDDEN as u64 + j)).collect()).collect();
    let mut all = Vec::new();
    for e in exp["images"].as_array().unwrap() {
        let file = e["file"].as_str().unwrap();
        let img = pre.decode(&std::fs::read(fx.join(file)).unwrap()).unwrap();
        let p = pre.preprocess(&img).unwrap();
        let out = enc.encode(&p).unwrap();
        let f = out.features.downcast::<Inkling2ImageFeatures>().unwrap();
        assert_eq!(
            (out.tokens, f.merged.0, f.merged.1),
            (e["tokens"].as_u64().unwrap() as usize, e["rows"].as_u64().unwrap() as usize, e["cols"].as_u64().unwrap() as usize)
        );
        let got = rows_f32(&f);
        // reduced digest: per token, the norm and the 8 projections, relative to the token's norm
        let (norms, projs) = (e["norm"].as_array().unwrap(), e["proj"].as_array().unwrap());
        let mut worst = 0f64;
        for (t, row) in got.chunks_exact(OUT_HIDDEN).enumerate() {
            let n_ref = norms[t].as_f64().unwrap();
            let n: f64 = row.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
            worst = worst.max((n - n_ref).abs() / n_ref);
            for (k, d) in dirs.iter().enumerate() {
                let pj: f64 = row.iter().zip(d).map(|(&x, &w)| x as f64 * w).sum();
                // a projection on a direction of norm ~sqrt(4608 / 3) moves by at most |diff| * |dir|
                worst = worst.max((pj - projs[t][k].as_f64().unwrap()).abs() / (n_ref * (OUT_HIDDEN as f64 / 3.0).sqrt()));
            }
        }
        eprintln!("{file}: {} tokens, reduced-digest worst relative deviation {worst:.4}", out.tokens);
        assert!(worst < 0.15, "{file}: features far from HF's reduced digest ({worst})");
        if let Some(rd) = &refdir {
            let stem = file.rsplit_once('.').unwrap().0;
            for tag in ["hf_f32_vpix", "hf_vpix", "hf_f32", "hf_bf16"] {
                let bytes = std::fs::read(rd.join(format!("{stem}.{tag}.f32"))).unwrap();
                let want: Vec<f32> = bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
                assert_eq!(want.len(), got.len(), "{file} {tag}");
                let (min, mean, share, max_abs) = compare(&got, &want);
                eprintln!(
                    "  vs {tag:12}: per-token cos min {min:.6} mean {mean:.6}, {:.1}% of tokens >= 0.999, max |diff| {max_abs:.4}",
                    100.0 * share
                );
                if tag == "hf_f32_vpix" {
                    // HF's own bf16 tower sits at per-token min 0.991..0.999 / mean ~0.9997 from its fp32 tower (expected.json); REXL3's
                    // measured against the fp32 tower on the same pixels: min 0.9954..0.9994, mean >= 0.99966, 94..100% of tokens >= 0.999
                    assert!(
                        min >= 0.994 && mean >= 0.9995 && share >= 0.9,
                        "{file}: per-token cos min {min} mean {mean}, {share} of tokens >= 0.999, against HF fp32"
                    );
                }
            }
        }
        all.push((p, f));
    }
    // the four fixtures as one batch: each image's bits
    let st = Stream::new().unwrap();
    let mut tower = load_tower(&Pack::open(&dir).unwrap(), &cfg_of(&dir), 1024).unwrap();
    let batch: Vec<TowerImage<'_>> =
        all.iter().map(|(p, f)| TowerImage { patches: &p.patches, rows: f.merged.0, cols: f.merged.1 }).collect();
    let together = tower.encode_host(&batch, &st).unwrap();
    let alone: Vec<u16> = all.iter().flat_map(|(_, f)| f.rows.iter().copied()).collect();
    assert!(together == alone, "the real tower's batched rows differ from the encoder's solo rows");
}

fn cfg_of(dir: &Path) -> Inkling2Config {
    let root: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
    Inkling2Config::from_json(&root).unwrap()
}

/// Encode time of a 1024 x 1024 (26 x 26 = 676 tokens) and a 2048 x 1536 (39 x 52 = 2028 tokens) image on the real pack (synthetic
/// weights without `REXL3_INKLING2_DIR`): preprocessing on the host, then the tower to host rows.
#[test]
#[ignore]
fn bench_encode_timings() {
    gpu!();
    let pre = Inkling2Preprocessing::new(4096);
    let real = pack_dir();
    let mut enc = match &real {
        Some(d) => real_encoder(d, 4096),
        None => {
            let t = synth_tower(23, Inkling2VisionTower::rows_for(4096, 1));
            Inkling2Encoder::new(t, FeatureBudget::new(1 << 32), &pre.id(), 4096).unwrap()
        }
    };
    for (w, h) in [(1024usize, 1024usize), (2048, 1536)] {
        let img =
            gb_vision::Rgb { width: w, height: h, data: (0..w * h * 3).map(|i| (splitmix(i as u64) >> 56) as u8).collect() };
        let t0 = std::time::Instant::now();
        let p = pre.preprocess(&img).unwrap();
        let t_pre = t0.elapsed();
        enc.encode(&p).unwrap(); // warm-up
        let mut best = f64::INFINITY;
        for _ in 0..3 {
            let t1 = std::time::Instant::now();
            let out = enc.encode(&p).unwrap();
            best = best.min(t1.elapsed().as_secs_f64());
            assert_eq!(out.tokens, gb_vision::inkling2::grid(w, h).0 * gb_vision::inkling2::grid(w, h).1);
        }
        eprintln!(
            "encode {w}x{h} ({} tokens, {} tower rows, {} weights): preprocess {:.1} ms, tower + download {:.1} ms (best of 3)",
            gb_vision::inkling2::grid(w, h).0 * gb_vision::inkling2::grid(w, h).1,
            Inkling2VisionTower::rows_for(p.grid.1 * p.grid.2 / 4, 1),
            if real.is_some() { "real" } else { "synthetic" },
            t_pre.as_secs_f64() * 1e3,
            best * 1e3
        );
    }
}
