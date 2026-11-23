//! The Inkling 2 Mini rank on a GPU (`families::inkling2_loop::model`): the 48-visit forward on the real pack (`REXL3_INKLING2_LOOP_DIR`).
//!
//! `forward_oracle_gate` loads the pack once and runs, on one prompt:
//!
//! * (the sky prompt: its dump and logits hashes are asserted against the committed record's)
//! * a prefill from position 0 with the oracle dump on (`REXL3_INKLING2_LOOP_DUMP_OPS` planes) into `<out>/a/`: the file the lab's
//!   the oracle's scripts compares against the oracle, pass by pass;
//! * the same prefill again into `<out>/b/`: the two dump files are byte-identical;
//! * the prompt as chunks of two different widths: the logits planes concatenated equal the one-chunk logits byte for byte;
//! * a prefill of the prompt less its last rows, then one-row decode windows: every row's logits equal that position's logits inside
//!   the longer prefill bit for bit;
//! * a window of 3 rows committed at 2 and then continued: the same equality (conv state commit and rollback).
//!
//! `long_context_gate` (needs `LOOP_LONG_IDS_FILE`: a JSON list of 1,100 to 2,000 ids) runs a prompt past the 1,024-token window: one chunk,
//! chunks of 129 and of 300 rows (the prefill kernels' row-count paths) and a prefill plus one-row decode windows give the same top-64
//! candidates of the last row, bit for bit.
//!
//! `<out>` is `LOOP_TEST_OUT` (default: a temp directory); the prompt's token ids are the JSON list in `LOOP_IDS_FILE` (default: a fixed
//! 26-token chat prompt). Lines starting `LOOP_` are the measured values.

use gb_cuda::device_available;
use gb_model::families::inkling2_loop::config::Inkling2LoopConfig;
use gb_model::families::inkling2_loop::model::{load_pack, Inkling2LoopRank, ModelOptions};
use gb_model::rows::RowBatch;
use gb_engine::RowRequest;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

/// `REXL3_REQUIRE_GPU=1`: a missing device, pack or ids file fails the test instead of letting it pass by not running (set by every gate run).
fn not_run(why: &str) {
    if std::env::var("REXL3_REQUIRE_GPU").as_deref() == Ok("1") {
        panic!("REXL3_REQUIRE_GPU=1 and {why}");
    }
    eprintln!("{why}: not run");
}

/// The chat-template prompt "Explain in one sentence why the sky is usually blue." at effort 0.9, tokenized with the pack's tokenizer.
const SKY: [u32; 26] = [
    200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 13, 24, 200010, 200000, 200004, 100887, 149881, 150011, 156021, 151661,
    149876, 158808, 149884, 152978, 152778, 13, 200010,
];

const VALID: usize = 200_058;

/// The sky prompt's dump (11 planes, 90,056,120 bytes) and logits plane (20,806,032 bytes): recorded in `2026-11-23-forward-oracle` on the
/// engine before the graph work and unchanged since (`2026-11-23-graph-exact`). A change that moves a byte of the forward fails here.
const SKY_DUMP_SHA256: &str = "c25f987627a65408965a272922706185032d796bfdfcdd4da8163353e27c45c0";
const SKY_LOGITS_SHA256: &str = "a105f245c9792da01102b4eaf820ef783117cf027476bb20ead59dc48d97f41a";

fn pack_dir() -> Option<PathBuf> {
    let dir = std::env::var_os("REXL3_INKLING2_LOOP_DIR")?;
    let dir = PathBuf::from(dir);
    dir.join("config.json").exists().then_some(dir)
}

fn ids() -> Vec<u32> {
    match std::env::var_os("LOOP_IDS_FILE") {
        Some(f) => serde_json::from_str(&std::fs::read_to_string(f).expect("LOOP_IDS_FILE")).expect("a JSON list of ids"),
        None => SKY.to_vec(),
    }
}

fn batch(tokens: &[u32], first: usize) -> RowBatch {
    RowBatch::from_requests(&[RowRequest { slot: 0, tokens: tokens.to_vec(), first_position: first as u64 }])
}

fn sha(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}

/// One plane of a safetensors file, as bytes.
fn plane(file: &Path, name: &str) -> Vec<u8> {
    let b = std::fs::read(file).unwrap_or_else(|e| panic!("{}: {e}", file.display()));
    let n = u64::from_le_bytes(b[..8].try_into().unwrap()) as usize;
    let h: serde_json::Value = serde_json::from_slice(&b[8..8 + n]).unwrap();
    let off = &h[name]["data_offsets"];
    let (s, e) = (off[0].as_u64().unwrap() as usize, off[1].as_u64().unwrap() as usize);
    b[8 + n + s..8 + n + e].to_vec()
}

fn f32_rows(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn first_max(row: &[f32]) -> usize {
    let mut best = 0;
    for (i, &v) in row.iter().enumerate() {
        if v > row[best] || (row[best].is_nan() && !v.is_nan()) {
            best = i;
        }
    }
    best
}

/// A prefill of `tokens` in chunks of `width` from position 0 on slot 0, the dump (when on) one file a chunk.
fn prefill(rank: &mut Inkling2LoopRank, tokens: &[u32], width: usize, want_last: bool) -> Option<gb_model::forward::Candidates> {
    rank.begin_slot(0).unwrap();
    let mut at = 0;
    let mut cand = None;
    while at < tokens.len() {
        let n = width.min(tokens.len() - at);
        let last = at + n == tokens.len();
        cand = rank.prefill_chunk(&batch(&tokens[at..at + n], at), (last && want_last).then_some(n - 1)).unwrap();
        at += n;
    }
    rank.flush().unwrap();
    cand
}

fn chunk_files(dir: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
        .collect();
    v.sort();
    v
}

#[test]
fn forward_oracle_gate() {
    if !device_available() {
        not_run("no CUDA device");
        return;
    }
    let Some(dir) = pack_dir() else {
        not_run("REXL3_INKLING2_LOOP_DIR unset (or no pack there)");
        return;
    };
    let out = std::env::var_os("LOOP_TEST_OUT")
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join(format!("loop-rank-{}", std::process::id())));
    let tokens = ids();
    let t = tokens.len();
    assert!((8..=64).contains(&t), "the prompt must be 8 to 64 tokens");
    let cfg = Inkling2LoopConfig::from_json(&serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap())
        .unwrap();
    let t0 = std::time::Instant::now();
    let w = load_pack(&cfg, &dir).unwrap();
    println!("LOOP_load_seconds {:.1} weight_gib {:.3}", t0.elapsed().as_secs_f64(), w.bytes as f64 / (1u64 << 30) as f64);
    let opts = ModelOptions { slots: 2, kv_pages: 16, max_context: 4096, prefill_rows: 64, window_rows: 8 };
    let mut rank = Inkling2LoopRank::new(cfg, w, opts).unwrap();
    println!("LOOP_buffer_bytes {}", rank.buffer_bytes);

    // the sky prompt (no `LOOP_IDS_FILE`) is pinned to the hashes of a lab record and -graph-exact
    let default_prompt = std::env::var_os("LOOP_IDS_FILE").is_none();
    // A, B: the oracle dump twice
    let mut dumps = Vec::new();
    for name in ["a", "b"] {
        rank.set_dump(Some((out.join(name), true))).unwrap();
        let cand = prefill(&mut rank, &tokens, 64, true).expect("candidates");
        rank.end_slot(0);
        let f = chunk_files(&out.join(name));
        assert_eq!(f.len(), 1);
        let bytes = std::fs::read(&f[0]).unwrap();
        println!("LOOP_dump_{name} sha256 {} bytes {}", sha(&bytes), bytes.len());
        if default_prompt {
            assert_eq!(sha(&bytes), SKY_DUMP_SHA256, "the sky prompt's dump (all 11 planes) is not the one this engine's record pins");
        }
        let top = cand.ids[0] as usize;
        let logits = f32_rows(&plane(&f[0], "logits"));
        assert_eq!(logits.len(), t * VALID);
        assert_eq!(top, first_max(&logits[(t - 1) * VALID..]), "the candidates' best is the first maximum of the last row");
        println!("LOOP_top1 {top} logit {}", cand.vals[0]);
        dumps.push(bytes);
    }
    assert!(dumps[0] == dumps[1], "two runs of the same prompt wrote different dumps");
    println!("LOOP_determinism identical {} bytes", dumps[0].len());
    let a_logits = plane(&chunk_files(&out.join("a"))[0], "logits");
    assert!(a_logits.iter().any(|&b| b != 0));
    assert!(f32_rows(&a_logits).iter().all(|v| v.is_finite()), "non-finite logits");

    // C: chunk-width invariance
    for width in [7usize, 11] {
        let d = out.join(format!("c{width}"));
        rank.set_dump(Some((d.clone(), false))).unwrap();
        prefill(&mut rank, &tokens, width, false);
        rank.end_slot(0);
        let cat: Vec<u8> = chunk_files(&d).iter().flat_map(|f| plane(f, "logits")).collect();
        assert!(cat == a_logits, "chunks of {width} rows give other logits than one chunk");
        println!("LOOP_chunk_width {width} logits_identical {} bytes sha256 {}", cat.len(), sha(&cat));
        if default_prompt {
            assert_eq!(sha(&cat), SKY_LOGITS_SHA256, "the sky prompt's logits plane is not the one this engine's record pins");
        }
    }
    rank.set_dump(None).unwrap();

    let row = |r: usize| &a_logits[r * VALID * 4..(r + 1) * VALID * 4];
    let bytes_of = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };

    // D: decode == prefill row
    let split = t - 4;
    prefill(&mut rank, &tokens[..split], 64, false);
    for p in split..t {
        let l = rank.window_logits(&batch(&tokens[p..p + 1], p)).unwrap();
        assert!(bytes_of(&l) == row(p), "decode row {p} differs from the prefill's row");
        rank.commit(0, 1);
        println!("LOOP_decode_row {p} identical");
    }
    rank.flush().unwrap();
    rank.end_slot(0);

    // E: a window of 3 rows committed at 2, then continued
    let split = t - 5;
    prefill(&mut rank, &tokens[..split], 64, false);
    let l = rank.window_logits(&batch(&tokens[split..split + 3], split)).unwrap();
    for j in 0..3 {
        assert!(bytes_of(&l[j * VALID..(j + 1) * VALID]) == row(split + j), "window row {j} differs");
    }
    rank.commit(0, 2);
    let l = rank.window_logits(&batch(&tokens[split + 2..split + 5], split + 2)).unwrap();
    for j in 0..3 {
        assert!(bytes_of(&l[j * VALID..(j + 1) * VALID]) == row(split + 2 + j), "continued window row {j} differs");
    }
    rank.commit(0, 3);
    rank.flush().unwrap();
    println!("LOOP_window_commit rollback identical");
    rank.end_slot(0);
}

#[test]
fn long_context_gate() {
    if !device_available() {
        not_run("no CUDA device");
        return;
    }
    let (Some(dir), Some(file)) = (pack_dir(), std::env::var_os("LOOP_LONG_IDS_FILE")) else {
        not_run("REXL3_INKLING2_LOOP_DIR or LOOP_LONG_IDS_FILE unset");
        return;
    };
    let tokens: Vec<u32> = serde_json::from_str(&std::fs::read_to_string(file).unwrap()).unwrap();
    let t = tokens.len();
    assert!((1100..=2000).contains(&t), "the prompt must be 1,100 to 2,000 tokens");
    let cfg = Inkling2LoopConfig::from_json(&serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap())
        .unwrap();
    let w = load_pack(&cfg, &dir).unwrap();
    let opts = ModelOptions { slots: 1, kv_pages: 8, max_context: 2048, prefill_rows: 2000, window_rows: 8 };
    let mut rank = Inkling2LoopRank::new(cfg, w, opts).unwrap();
    println!("LOOP_long_tokens {t}");
    let whole = prefill(&mut rank, &tokens, 2000, true).expect("candidates");
    rank.end_slot(0);
    println!("LOOP_long_top1 {} logit {}", whole.ids[0], whole.vals[0]);
    for width in [129usize, 300] {
        let c = prefill(&mut rank, &tokens, width, true).expect("candidates");
        rank.end_slot(0);
        assert!(c == whole, "chunks of {width} rows give other candidates than one chunk");
        println!("LOOP_long_chunk_width {width} candidates_identical");
    }
    prefill(&mut rank, &tokens[..t - 4], 2000, false);
    let mut last = None;
    for p in t - 4..t {
        last = Some(rank.window_candidates(&batch(&tokens[p..p + 1], p), 64).unwrap());
        rank.commit(0, 1);
    }
    rank.flush().unwrap();
    rank.end_slot(0);
    assert!(last.unwrap() == whole, "the last decode row differs from the prefill's");
    println!("LOOP_long_decode_row {} candidates_identical", t - 1);
}
