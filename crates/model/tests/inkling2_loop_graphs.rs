//! The Mini rank's decode-window CUDA graphs on a GPU (`families::inkling2_loop::graphs`): a replayed window equals the eager window bit for bit.
//!
//! `graph_replay_equals_eager` loads the pack once and prefills four slots (a prompt of 1,100 to 2,000 ids from `LOOP_LONG_IDS_FILE`, cut at
//! its length less 40, and at 700, 508 and 1,020 positions). Every window below runs eager first (`set_graphs(false)`), then through the graph cache three
//! times (the first sighting of a shape runs eagerly, the second captures and replays, the third replays): the soft-capped logits of every
//! row (`window_logits`: the graph ends at the final norm) and the top-64 candidates (`window_candidates`: the graph holds the unembed and the
//! top-k) are equal to the eager ones bit for bit. A window leaves the state as it was until `commit`, so the four runs start from the same
//! state. The windows:
//!
//! * one-row decode steps of one slot, the graph replayed at new positions;
//! * one-row steps across the chunk-bucket boundaries (position 511 to 512: 1 to 2 global chunks; 1,023 to 1,024: 2 to 3 chunks, whose graph
//!   is built for 4 and launches an extra, idle chunk of CTAs);
//! * an 8-row window of one slot, committed at 5 and continued;
//! * four slots of one row each, and a window of two slots with 3 and 2 rows (the plan's row blocks differ);
//! * a slot's row in the four-slot window equals the same row alone.
//!
//! The reference of every window is the sequential eager one (`set_graphs(false)`, `set_overlap(false)`): the overlapped eager window (side
//! streams for independent chains, `REXL3_INKLING2_LOOP_OVERLAP`) equals it too.
//!
//! `capture_refusal_runs_eager_and_counts` makes the capture fail on purpose (a host synchronisation inside it): the window still answers, the
//! shape runs eagerly for good and `capture_failures` counts it. Lines starting `LOOP_GRAPH_` are the measured values.

use gb_cuda::device_available;
use gb_engine::RowRequest;
use gb_model::families::inkling2_loop::config::Inkling2LoopConfig;
use gb_model::families::inkling2_loop::model::{load_pack, Inkling2LoopRank, ModelOptions};
use gb_model::forward::Candidates;
use gb_model::rows::RowBatch;
use sha2::{Digest, Sha256};
use std::path::PathBuf;

const COUNT: usize = 64;

fn pack_dir() -> Option<PathBuf> {
    let dir = PathBuf::from(std::env::var_os("REXL3_INKLING2_LOOP_DIR")?);
    dir.join("config.json").exists().then_some(dir)
}

fn rank_and_tokens() -> Option<(Inkling2LoopRank, Vec<u32>)> {
    if !device_available() {
        eprintln!("no CUDA device: not run");
        return None;
    }
    let (Some(dir), Some(file)) = (pack_dir(), std::env::var_os("LOOP_LONG_IDS_FILE")) else {
        eprintln!("REXL3_INKLING2_LOOP_DIR or LOOP_LONG_IDS_FILE unset: not run");
        return None;
    };
    let tokens: Vec<u32> = serde_json::from_str(&std::fs::read_to_string(file).unwrap()).unwrap();
    assert!((1100..=2000).contains(&tokens.len()), "the prompt must be 1,100 to 2,000 tokens");
    let cfg = Inkling2LoopConfig::from_json(&serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap())
        .unwrap();
    let w = load_pack(&cfg, &dir).unwrap();
    let opts = ModelOptions { slots: 4, kv_pages: 24, max_context: 4096, prefill_rows: 2000, window_rows: 8 };
    Some((Inkling2LoopRank::new(cfg, w, opts).unwrap(), tokens))
}

fn req(slot: usize, tokens: &[u32], first: usize) -> RowRequest {
    RowRequest { slot, tokens: tokens.to_vec(), first_position: first as u64 }
}

fn prefill(rank: &mut Inkling2LoopRank, slot: usize, tokens: &[u32]) {
    rank.begin_slot(slot).unwrap();
    rank.prefill_chunk(&RowBatch::from_requests(&[req(slot, tokens, 0)]), None).unwrap();
    rank.flush().unwrap();
}

fn bytes_of(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

struct Checked {
    hasher: Sha256,
    windows: usize,
}

impl Checked {
    /// The window `reqs` run eagerly, then three times through the graph cache: logits and candidates equal bit for bit. Returns the eager candidates.
    fn check(&mut self, rank: &mut Inkling2LoopRank, name: &str, reqs: &[RowRequest]) -> Candidates {
        let b = RowBatch::from_requests(reqs);
        // the reference: no graph, no side streams (every chain one after another on the rank's stream)
        rank.set_graphs(false);
        rank.set_overlap(false);
        let logits = rank.window_logits(&b).unwrap();
        let cand = rank.window_candidates(&b, COUNT).unwrap();
        // eager with the side streams
        rank.set_overlap(true);
        let l = rank.window_logits(&b).unwrap();
        assert!(bytes_of(&l) == bytes_of(&logits), "{name}: the overlapped eager window's logits differ from the sequential one's");
        assert!(rank.window_candidates(&b, COUNT).unwrap() == cand, "{name}: the overlapped eager window's candidates differ");
        rank.set_graphs(true);
        for run in 0..3 {
            let l = rank.window_logits(&b).unwrap();
            assert!(bytes_of(&l) == bytes_of(&logits), "{name} run {run}: the graph window's logits differ from the eager window's");
            let c = rank.window_candidates(&b, COUNT).unwrap();
            assert!(c == cand, "{name} run {run}: the graph window's candidates differ from the eager window's");
        }
        self.hasher.update(bytes_of(&logits));
        self.windows += 1;
        cand
    }
}

#[test]
fn graph_replay_equals_eager() {
    let Some((mut rank, tokens)) = rank_and_tokens() else { return };
    let t = tokens.len();
    let cut0 = t - 40;
    prefill(&mut rank, 0, &tokens[..cut0]);
    prefill(&mut rank, 1, &tokens[300..1000]);
    prefill(&mut rank, 2, &tokens[..508]);
    prefill(&mut rank, 3, &tokens[..1020]);
    let mut ck = Checked { hasher: Sha256::new(), windows: 0 };
    let mut pos = [cut0, 700, 508, 1020];

    // one-row steps of slot 0: the graph replays at new positions
    for _ in 0..6 {
        let p = pos[0];
        ck.check(&mut rank, &format!("slot 0 row {p}"), &[req(0, &tokens[p..p + 1], p)]);
        rank.commit(0, 1);
        pos[0] += 1;
    }
    // across the first chunk boundary (1 chunk to 2), then the second (2 chunks to 3, bucket 4)
    for _ in 0..13 {
        let p = pos[2];
        ck.check(&mut rank, &format!("slot 2 row {p}"), &[req(2, &tokens[p..p + 1], p)]);
        rank.commit(2, 1);
        pos[2] += 1;
    }
    for _ in 0..11 {
        let p = pos[3];
        ck.check(&mut rank, &format!("slot 3 row {p}"), &[req(3, &tokens[p..p + 1], p)]);
        rank.commit(3, 1);
        pos[3] += 1;
    }
    // an 8-row window, committed at 5, and again from there
    for _ in 0..2 {
        let p = pos[0];
        ck.check(&mut rank, &format!("slot 0 rows {p}..{}", p + 8), &[req(0, &tokens[p..p + 8], p)]);
        rank.commit(0, 5);
        pos[0] += 5;
    }
    // four slots of one row: solo equals concurrent
    for step in 0..3 {
        let reqs: Vec<RowRequest> = (0..4).map(|s| req(s, &tokens[pos[s]..pos[s] + 1], pos[s])).collect();
        let c4 = ck.check(&mut rank, &format!("four slots step {step}"), &reqs);
        for s in 0..4 {
            let solo_b = RowBatch::from_requests(&[req(s, &tokens[pos[s]..pos[s] + 1], pos[s])]);
            let solo = rank.window_candidates(&solo_b, COUNT).unwrap();
            assert!(
                solo.ids[..] == c4.ids[s * COUNT..(s + 1) * COUNT] && bytes_of(&solo.vals) == bytes_of(&c4.vals[s * COUNT..(s + 1) * COUNT]),
                "four slots step {step}: slot {s}'s row concurrent differs from solo"
            );
        }
        // the solo windows replaced the pending one: run the four-slot window once more so the commits below name its slots
        rank.window_candidates(&RowBatch::from_requests(&reqs), COUNT).unwrap();
        for s in 0..4 {
            rank.commit(s, 1);
            pos[s] += 1;
        }
    }
    // two slots, 3 and 2 rows
    for _ in 0..2 {
        let (p0, p1) = (pos[0], pos[1]);
        ck.check(&mut rank, "two slots 3+2 rows", &[req(0, &tokens[p0..p0 + 3], p0), req(1, &tokens[p1..p1 + 2], p1)]);
        rank.commit(0, 3);
        rank.commit(1, 2);
        pos[0] += 3;
        pos[1] += 2;
    }
    rank.flush().unwrap();
    let st = rank.graph_stats();
    println!(
        "LOOP_GRAPH_equal windows {} logits_sha256 {:x} captures {} replays {} eager {} capture_failures {} evictions {}",
        ck.windows,
        ck.hasher.finalize(),
        st.captures,
        st.replays,
        st.eager_windows,
        st.capture_failures,
        st.evictions
    );
    assert_eq!(st.capture_failures, 0, "no capture failed: {:?}", st.last_failure);
    assert!(st.captures >= 10, "the shapes captured ({} captures)", st.captures);
    assert!(st.replays > st.captures, "the shapes replayed ({} replays, {} captures)", st.replays, st.captures);
    for s in 0..4 {
        rank.end_slot(s);
    }
}

#[test]
fn capture_refusal_runs_eager_and_counts() {
    let Some((mut rank, tokens)) = rank_and_tokens() else { return };
    prefill(&mut rank, 0, &tokens[..600]);
    let b = RowBatch::from_requests(&[req(0, &tokens[600..601], 600)]);
    rank.set_graphs(false);
    let want = rank.window_candidates(&b, COUNT).unwrap();
    rank.set_graphs(true);
    rank.clear_graphs().unwrap();
    rank.set_capture_sync_mutant(true);
    for run in 0..4 {
        let c = rank.window_candidates(&b, COUNT).unwrap();
        assert!(c == want, "run {run}: a refused capture changed the answer");
    }
    let st = rank.graph_stats();
    println!("LOOP_GRAPH_refusal captures {} capture_failures {} eager {} replays {} last_failure {:?}", st.captures, st.capture_failures, st.eager_windows, st.replays, st.last_failure);
    assert_eq!((st.captures, st.replays), (0, 0), "nothing was captured or replayed");
    assert_eq!(st.capture_failures, 1, "the shape's capture failed once and is eager for good");
    assert!(st.last_failure.is_some());
    // the refusal left the rank usable: the mutant off, another shape captures and replays
    rank.set_capture_sync_mutant(false);
    let b2 = RowBatch::from_requests(&[req(0, &tokens[600..603], 600)]);
    rank.set_graphs(false);
    let want2 = rank.window_candidates(&b2, COUNT).unwrap();
    rank.set_graphs(true);
    for run in 0..3 {
        let c = rank.window_candidates(&b2, COUNT).unwrap();
        assert!(c == want2, "run {run}: a graph window after a refused capture differs");
    }
    let st = rank.graph_stats();
    // the capturing call replays its own graph without counting it as a replay: one capture, the third run the only replay
    assert_eq!((st.captures, st.replays, st.capture_failures), (1, 1, 1));
    rank.end_slot(0);
}

/// `LOOP_PROFILE_STEPS=<n>`: the wall time of `n` one-row decode steps (a window of 1 row, committed) at a context of `LOOP_PROFILE_CTX`
/// positions (default 3,800; the rank holds 4,096 positions), in the modes of `LOOP_PROFILE_MODE` (`graph`, `eager` or `both`, default both): the median and the
/// mean, microseconds, after 5 discarded steps. Unset: not run. It is the quick A/B of a decode change and the target of `nsys profile`.
#[test]
fn decode_step_timing() {
    let Some(steps) = std::env::var("LOOP_PROFILE_STEPS").ok().and_then(|v| v.parse::<usize>().ok()) else { return };
    let Some((mut rank, tokens)) = rank_and_tokens() else { return };
    let ctx: usize = std::env::var("LOOP_PROFILE_CTX").ok().and_then(|v| v.parse().ok()).unwrap_or(3800);
    assert!(ctx + 2 * (steps + 5) + 12 <= 4096, "the rank here holds 4,096 positions");
    let ids: Vec<u32> = (0..ctx + 2 * (steps + 5) + 12).map(|i| tokens[i % tokens.len()]).collect();
    rank.begin_slot(0).unwrap();
    let mut at = 0;
    while at < ctx {
        let n = 1500.min(ctx - at);
        rank.prefill_chunk(&RowBatch::from_requests(&[req(0, &ids[at..at + n], at)]), None).unwrap();
        at += n;
    }
    rank.flush().unwrap();
    let mode = std::env::var("LOOP_PROFILE_MODE").unwrap_or_else(|_| "both".into());
    let mut pos = ctx;
    for (name, on) in [("graph", true), ("eager", false)] {
        if mode != "both" && mode != name {
            continue;
        }
        rank.set_graphs(on);
        let mut us = Vec::with_capacity(steps);
        for i in 0..steps + 5 {
            let b = RowBatch::from_requests(&[req(0, &ids[pos..pos + 1], pos)]);
            let t = std::time::Instant::now();
            rank.window_candidates(&b, COUNT).unwrap();
            let d = t.elapsed().as_secs_f64() * 1e6;
            rank.commit(0, 1);
            pos += 1;
            if i >= 5 {
                us.push(d);
            }
        }
        us.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!(
            "LOOP_GRAPH_step_us mode {name} ctx {ctx} steps {steps} median {:.0} mean {:.0} min {:.0}",
            us[us.len() / 2],
            us.iter().sum::<f64>() / us.len() as f64,
            us[0]
        );
    }
    rank.flush().unwrap();
    rank.end_slot(0);
}
