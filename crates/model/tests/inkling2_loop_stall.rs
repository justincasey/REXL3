//! An image encode must not stall the engine thread's decode windows (the server encodes images on a blocking thread beside the engine
//! thread, `VisionService`).
//!
//! `decode_windows_keep_their_latency_during_an_image_encode`: a rank with 4 slots decodes windows of one row a slot on this thread; after 40
//! quiet windows another thread encodes a 4,096-token image on the tower (`REXL3_INKLING2_LOOP_DIR`'s 6-bit tower, a synthetic fp16 patch
//! grid of 64 x 64 merged cells) on a stream of the kind `LOOP_ENC_STREAM` names: `nonblocking` (default; what `LoopEncoder` uses) or `blocking`
//! (what it used before). The test prints `LOOP_STALL_*` lines (quiet and during-encode window latencies, the encode's own time) and asserts
//! that no window during the encode took longer than a quarter of the encode: a window that waits for the tower's launches (the legacy
//! default stream's implicit synchronisation with every blocking stream) takes about as long as the encode.
//!
//! Needs `REXL3_INKLING2_LOOP_DIR` and `LOOP_LONG_IDS_FILE` (1,100 to 2,000 ids). `REXL3_REQUIRE_GPU=1` turns a missing device, pack or ids file
//! into a failure instead of a silent pass.

use gb_cuda::inkling2::vision::{TowerImage, MERGE, PATCH_K};
use gb_cuda::{device_available, Stream};
use gb_engine::RowRequest;
use gb_model::families::inkling2_loop::config::Inkling2LoopConfig;
use gb_model::families::inkling2_loop::model::{load_pack, Inkling2LoopRank, ModelOptions};
use gb_model::families::inkling2_loop::vision::{load_tower, BIAS_MODE};
use gb_model::pack::Pack;
use gb_model::rows::RowBatch;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

fn skip(why: &str) -> bool {
    if std::env::var("REXL3_REQUIRE_GPU").as_deref() == Ok("1") {
        panic!("REXL3_REQUIRE_GPU=1 and {why}");
    }
    eprintln!("{why}: not run");
    true
}

fn req(slot: usize, tokens: &[u32], first: usize) -> RowRequest {
    RowRequest { slot, tokens: tokens.to_vec(), first_position: first as u64 }
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

#[test]
fn decode_windows_keep_their_latency_during_an_image_encode() {
    if !device_available() {
        if skip("no CUDA device") {
            return;
        }
    }
    let (Some(dir), Some(file)) = (std::env::var_os("REXL3_INKLING2_LOOP_DIR").map(PathBuf::from), std::env::var_os("LOOP_LONG_IDS_FILE")) else {
        skip("REXL3_INKLING2_LOOP_DIR or LOOP_LONG_IDS_FILE unset");
        return;
    };
    let tokens: Vec<u32> = serde_json::from_str(&std::fs::read_to_string(file).unwrap()).unwrap();
    let kind = std::env::var("LOOP_ENC_STREAM").unwrap_or_else(|_| "nonblocking".into());
    assert!(kind == "blocking" || kind == "nonblocking", "LOOP_ENC_STREAM is blocking or nonblocking");
    let cfg = Inkling2LoopConfig::from_json(&serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap()).unwrap();
    let w = load_pack(&cfg, &dir).unwrap();
    let opts = ModelOptions { slots: 4, kv_pages: 24, max_context: 4096, prefill_rows: 2000, window_rows: 8 };
    let mut rank = Inkling2LoopRank::new(cfg.clone(), w, opts).unwrap();
    for s in 0..4 {
        rank.begin_slot(s).unwrap();
        rank.prefill_chunk(&RowBatch::from_requests(&[req(s, &tokens[s * 100..s * 100 + 300], 0)]), None).unwrap();
    }
    rank.flush().unwrap();
    let pack = Pack::open(&dir).unwrap();
    let mut tower = load_tower(&pack, &cfg, 4096, BIAS_MODE).unwrap();
    let make = |cells: usize| -> Vec<u16> {
        // fp16 patches of small values (0x2c00 = 0.0625 up to a few steps), deterministic
        (0..MERGE * MERGE * cells * cells * PATCH_K).map(|i| 0x2c00 + (i % 61) as u16).collect()
    };
    let enc_stream = || if kind == "blocking" { Stream::new().unwrap() } else { Stream::new_nonblocking().unwrap() };
    // warm the tower's kernels on a small image
    {
        let st = enc_stream();
        let small = make(8);
        tower.encode_host(&[TowerImage { patches: &small, rows: 8, cols: 8 }], &st).unwrap();
    }
    let big = make(64);
    let pos = [300usize; 4];
    let mut pos = pos;
    let mut window = |rank: &mut Inkling2LoopRank, pos: &mut [usize; 4]| -> f64 {
        let reqs: Vec<RowRequest> = (0..4).map(|s| req(s, &[tokens[pos[s] % tokens.len()]], pos[s])).collect();
        let t = Instant::now();
        rank.window_candidates(&RowBatch::from_requests(&reqs), 28).unwrap();
        let ms = t.elapsed().as_secs_f64() * 1e3;
        for s in 0..4 {
            rank.commit(s, 1);
            pos[s] += 1;
        }
        ms
    };
    for _ in 0..8 {
        window(&mut rank, &mut pos);
    }
    let mut quiet: Vec<f64> = (0..40).map(|_| window(&mut rank, &mut pos)).collect();
    let (mut during, mut encode_ms) = (Vec::new(), 0.0);
    let (started, done) = (AtomicBool::new(false), AtomicBool::new(false));
    let origin = Instant::now();
    let phases = std::sync::Mutex::new(Vec::<(&'static str, f64)>::new());
    let mark = |what: &'static str| phases.lock().unwrap().push((what, origin.elapsed().as_secs_f64() * 1e3));
    let mut log: Vec<(f64, f64)> = Vec::new();
    std::thread::scope(|sc| {
        let h = sc.spawn(|| {
            let st = enc_stream();
            started.store(true, Ordering::SeqCst);
            let t = Instant::now();
            mark("encode_start");
            let rows = tower.encode_host(&[TowerImage { patches: &big, rows: 64, cols: 64 }], &st).unwrap();
            mark("rows_on_host");
            let ms = t.elapsed().as_secs_f64() * 1e3;
            assert_eq!(rows.len(), 4096 * 2304);
            done.store(true, Ordering::SeqCst);
            ms
        });
        while !started.load(Ordering::SeqCst) {
            std::hint::spin_loop();
        }
        while !done.load(Ordering::SeqCst) || during.len() < 5 {
            let at = origin.elapsed().as_secs_f64() * 1e3;
            let ms = window(&mut rank, &mut pos);
            during.push(ms);
            log.push((at, ms));
            assert!(pos[0] < 4000, "the encode outlived the test's context");
        }
        encode_ms = h.join().unwrap();
    });
    println!("LOOP_STALL_phases_ms {:?}", phases.lock().unwrap());
    println!("LOOP_STALL_windows_at_ms {:?}", log.iter().map(|(a, d)| format!("{a:.0}+{d:.0}")).collect::<Vec<_>>());
    let max = during.iter().cloned().fold(0.0, f64::max);
    let mut d2 = during.clone();
    println!(
        "LOOP_STALL_{kind} quiet_median_ms {:.2} during_windows {} during_median_ms {:.2} during_max_ms {:.2} encode_ms {:.1}",
        median(&mut quiet),
        during.len(),
        median(&mut d2),
        max,
        encode_ms
    );
    rank.flush().unwrap();
    assert!(max < 0.25 * encode_ms, "a decode window took {max:.1} ms during a {encode_ms:.1} ms image encode: the windows waited for the tower");
}
