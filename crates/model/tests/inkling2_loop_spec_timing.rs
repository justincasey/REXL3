//! What a drafted round costs on the Mini's rank (plan step 4.6, the measurements behind the decision notes): the time of a verify window by
//! streams and rows at several contexts, with and without the drafter attached, and of a proposal by requests.
//!
//! `round_cost_table` (ignored unless `LOOP_TIMING=1`: it prefills 4 slots to each context, 32K takes about a minute) prints lines starting
//! `LOOP_TIMING`:
//!
//! * `window ctx=C streams=S rows=R drafter=D ms=M`: the median over 16 windows (after 4 warm-up windows that capture and replay the shape) of
//!   one verify round's rank time: `window_candidates` of S slots of R rows each, then `commit(slot, 1)` for each (the next window applies the
//!   commits, and with the drafter attached feeds it: both are in the time). The context drifts by one position a window.
//! * `propose ctx=C requests=B ms=M`: the median over 20 calls of the drafter's seven drafts for B slots at position C.
//!
//! `LOOP_TIMING_ONLY=propose` skips the windows (and the plain rank): only the proposals are timed (the target of `nsys profile` for the drafter).
//!
//! `LOOP_REAL_IDS_FILE` (a JSON list of token lists, one text a slot) replaces the synthetic prompts and rows by real texts.
//!
//! The ids are `LOOP_LONG_IDS_FILE` cycled (a synthetic list: the experts a row touches are the file's, not a real text's, so read the rows
//! as a shape, not as the served mix). `LOOP_TIMING_CTX` (default `1024,4096,32768`) lists the contexts.

use gb_cuda::device_available;
use gb_engine::RowRequest;
use gb_model::families::inkling2_loop::config::Inkling2LoopConfig;
use gb_model::families::inkling2_loop::model::{Inkling2LoopRank, ModelOptions};
use gb_model::families::inkling2_loop::{bind, device, draft, inventory};
use gb_model::rows::RowBatch;
use std::path::PathBuf;
use std::time::Instant;

const SLOTS: usize = 4;
const WARM: usize = 4;
const ITERS: usize = 16;

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn prompt(ids: &[u32], slot: usize, n: usize) -> Vec<u32> {
    (0..n).map(|i| ids[(i * 7 + slot * 131) % ids.len()]).collect()
}

fn req(slot: usize, tokens: Vec<u32>, first: usize) -> RowRequest {
    RowRequest { slot, tokens, first_position: first as u64 }
}

/// The rows of slot `s` at `pos`: with real texts (`LOOP_REAL_IDS_FILE`) the slot's own text, consecutive tokens (a verify window's shape);
/// else the cycled synthetic list.
fn window_tokens(ids: &[u32], real: Option<&[Vec<u32>]>, s: usize, pos: usize, rows: usize) -> Vec<u32> {
    match real {
        Some(r) => {
            let t = &r[s % r.len()];
            (0..rows).map(|k| t[(pos + k) % t.len()]).collect()
        }
        None => (0..rows).map(|k| ids[(pos * 3 + k * 5 + s) % ids.len()]).collect(),
    }
}

fn window_ms(
    rank: &mut Inkling2LoopRank,
    ids: &[u32],
    real: Option<&[Vec<u32>]>,
    pos: &mut [usize; SLOTS],
    streams: usize,
    rows: usize,
) -> f64 {
    let mut samples = Vec::new();
    for it in 0..WARM + ITERS {
        let reqs: Vec<RowRequest> = (0..streams).map(|s| req(s, window_tokens(ids, real, s, pos[s], rows), pos[s])).collect();
        let b = RowBatch::from_requests(&reqs);
        let t = Instant::now();
        rank.window_candidates(&b, 1).unwrap();
        for s in 0..streams {
            rank.commit(s, 1);
            pos[s] += 1;
        }
        let dt = t.elapsed().as_secs_f64() * 1e3;
        if it >= WARM {
            samples.push(dt);
        }
    }
    rank.flush().unwrap();
    median(samples)
}

#[test]
fn round_cost_table() {
    if std::env::var("LOOP_TIMING").as_deref() != Ok("1") {
        eprintln!("LOOP_TIMING=1 not set: not run");
        return;
    }
    if !device_available() {
        eprintln!("no CUDA device: not run");
        return;
    }
    let (Some(dir), Some(file)) = (std::env::var_os("REXL3_INKLING2_LOOP_DIR").map(PathBuf::from), std::env::var_os("LOOP_LONG_IDS_FILE"))
    else {
        eprintln!("REXL3_INKLING2_LOOP_DIR or LOOP_LONG_IDS_FILE unset: not run");
        return;
    };
    let ids: Vec<u32> = serde_json::from_str(&std::fs::read_to_string(file).unwrap()).unwrap();
    // `LOOP_REAL_IDS_FILE`: a JSON list of token lists, one text a slot (cycled): the prompts and the windows' rows are those texts, so the
    // experts a window touches are a real text's, not the synthetic list's
    let real: Option<Vec<Vec<u32>>> =
        std::env::var_os("LOOP_REAL_IDS_FILE").map(|f| serde_json::from_str(&std::fs::read_to_string(f).unwrap()).unwrap());
    let real = real.as_deref();
    let ctxs: Vec<usize> = std::env::var("LOOP_TIMING_CTX")
        .unwrap_or_else(|_| "1024,4096,32768".into())
        .split(',')
        .map(|x| x.trim().parse().unwrap())
        .collect();
    let max_ctx = ctxs.iter().max().unwrap() + 4096;
    let cfg = Inkling2LoopConfig::from_json(&serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap())
        .unwrap();
    let (ck, inv) = inventory::scan(&dir).unwrap();
    let bound = bind::bind(&cfg, &inv).unwrap();
    let dw = device::load(&cfg, &dir, &ck, &inv, &bound).unwrap();
    let pages = SLOTS * max_ctx.div_ceil(256) + 8;
    let opts = ModelOptions { slots: SLOTS, kv_pages: pages, max_context: max_ctx, prefill_rows: 4096, window_rows: 32 };
    let mut rank = Inkling2LoopRank::new(cfg, dw, opts).unwrap();
    let host = draft::load(&dir, &inv, &bound.drafter).unwrap();
    // the plain rank first (no tap is written), then the same rank with the drafter attached
    for drafter in [0usize, 1] {
        if drafter == 1 {
            let (w, st) = rank.attach_drafter(&host, SLOTS).unwrap();
            println!("LOOP_TIMING drafter attached weights_bytes={w} state_and_taps_bytes={st}");
        }
        if drafter == 0 && std::env::var("LOOP_TIMING_ONLY").as_deref() == Ok("propose") {
            continue;
        }
        for &ctx in &ctxs {
            for s in 0..SLOTS {
                rank.end_slot(s);
                rank.begin_slot(s).unwrap();
                let p = match real {
                    Some(r) => (0..ctx).map(|i| r[s % r.len()][i % r[s % r.len()].len()]).collect(),
                    None => prompt(&ids, s, ctx),
                };
                let mut at = 0;
                while at < ctx {
                    let end = (at + 4096).min(ctx);
                    rank.prefill_chunk(&RowBatch::from_requests(&[req(s, p[at..end].to_vec(), at)]), None).unwrap();
                    at = end;
                }
                rank.flush().unwrap();
            }
            let mut pos = [ctx; SLOTS];
            if drafter == 1 {
                for b in [1usize, 2, 4] {
                    let reqs: Vec<(usize, u32, usize)> = (0..b).map(|s| (s, ids[s], ctx)).collect();
                    let mut samples = Vec::new();
                    for it in 0..3 + 20 {
                        let t = Instant::now();
                        let r = rank.propose(&reqs).unwrap();
                        let dt = t.elapsed().as_secs_f64() * 1e3;
                        assert!(r.iter().all(|x| x.is_some()), "the drafter must serve a freshly prefilled slot");
                        if it >= 3 {
                            samples.push(dt);
                        }
                    }
                    println!("LOOP_TIMING propose ctx={ctx} requests={b} ms={:.3}", median(samples));
                }
            }
            if std::env::var("LOOP_TIMING_ONLY").as_deref() == Ok("propose") {
                continue;
            }
            let shapes: Vec<(usize, usize)> = if drafter == 0 {
                [1usize, 2, 4].iter().flat_map(|&s| (1..=8).map(move |r| (s, r))).collect()
            } else {
                [1usize, 2, 4].iter().flat_map(|&s| [1usize, 3, 8].map(move |r| (s, r))).collect()
            };
            for (streams, rows) in shapes {
                let ms = window_ms(&mut rank, &ids, real, &mut pos, streams, rows);
                println!("LOOP_TIMING window ctx={ctx} streams={streams} rows={rows} drafter={drafter} ms={ms:.3}");
            }
        }
    }
}
