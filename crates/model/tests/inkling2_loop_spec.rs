//! The Mini rank's block drafter on a GPU (plan step 4.6): what the forward hands it and what it keeps. Drafts only propose (the target's verify
//! window decides every committed token), so these tests pin the three things a draft rides on: the taps are the oracle dump's planes, the tap
//! writes change no bit the target computes, and the drafter's context follows prefill and commits exactly.
//!
//! * `taps_equal_the_oracle_dump_planes`: the taps buffer of a 700-token prefill chunk equals the dump's `hidden[5]`, `hidden[23]`, `hidden[41]` and
//!   `h_final` byte for byte; the same prompt cut at 311 (dump off) writes the same taps for both chunks' rows;
//! * `no_drafter_means_no_tap_work_and_the_same_bits`: a rank with the drafter and one without answer the same windows with the same bits;
//! * `graph_replay_equals_eager_with_taps_on`: a replayed window writes the eager window's taps (and answers its logits and candidates);
//! * `the_drafter_follows_prefill_and_commits`: the drafter's length after prefill, after commits of 1, 3, 8 rows and a rollback; the requests it
//!   refuses; proposals are deterministic and independent of their batch;
//! * `draft_equals_the_forced_replay`: a prompt prefilled in one chunk and in two gives the same drafts, round after round of verified windows;
//! * `a_dflash2_snapshot_restores_the_context_window` (needs `REXL3_INKLING2_LOOP_DRAFT_DIR`): a snapshot carries the trained DFlash2 draft's
//!   context window (a wrapped one included), and the restored slot drafts what the slot it was taken from drafts.
//!
//! The ranks load the pack once each and the tests run one at a time (the weights are 14 GB a rank). Lines starting `LOOP_SPEC_` are the measured
//! values. Needs `REXL3_INKLING2_LOOP_DIR` and `LOOP_LONG_IDS_FILE` (1,100 to 2,000 ids); without a device or the variables a test returns.

use gb_cuda::device_available;
use gb_engine::RowRequest;
use gb_model::families::inkling2_loop::config::Inkling2LoopConfig;
use gb_model::families::inkling2_loop::model::{Inkling2LoopRank, ModelOptions};
use gb_model::families::inkling2_loop::{bind, device, draft, inventory};
use gb_model::forward::Candidates;
use gb_model::rows::RowBatch;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};

/// `REXL3_REQUIRE_GPU=1`: a missing device, pack or ids file fails the test instead of letting it pass by not running (set by every gate run).
fn not_run(why: &str) {
    if std::env::var("REXL3_REQUIRE_GPU").as_deref() == Ok("1") {
        panic!("REXL3_REQUIRE_GPU=1 and {why}");
    }
    eprintln!("{why}: not run");
}

const COUNT: usize = 64;
/// Elements of one tap plane of a row, and of the four of them.
const H: usize = 2304;
const TAP_ROW: usize = 4 * H;
/// The target visits whose entering partial block the first three taps copy.
const TAP_VISITS: [usize; 3] = [5, 23, 41];

/// One rank on the device at a time per test binary thread: the tests share the card.
static GPU: Mutex<()> = Mutex::new(());

fn serial() -> MutexGuard<'static, ()> {
    GPU.lock().unwrap_or_else(|e| e.into_inner())
}

struct Env {
    dir: PathBuf,
    tokens: Vec<u32>,
}

fn env() -> Option<Env> {
    if !device_available() {
        not_run("no CUDA device");
        return None;
    }
    let (Some(dir), Some(file)) = (std::env::var_os("REXL3_INKLING2_LOOP_DIR").map(PathBuf::from), std::env::var_os("LOOP_LONG_IDS_FILE"))
    else {
        not_run("REXL3_INKLING2_LOOP_DIR or LOOP_LONG_IDS_FILE unset");
        return None;
    };
    if !dir.join("config.json").exists() {
        not_run(&format!("{}: no config.json", dir.display()));
        return None;
    }
    let tokens: Vec<u32> = serde_json::from_str(&std::fs::read_to_string(file).unwrap()).unwrap();
    assert!((1100..=2000).contains(&tokens.len()), "the prompt must be 1,100 to 2,000 tokens");
    Some(Env { dir, tokens })
}

/// A rank over the pack, with the block drafter attached (for 4 requests a call) when `drafter`.
fn rank(env: &Env, drafter: bool) -> Inkling2LoopRank {
    rank_with(env, drafter, ModelOptions { slots: 4, kv_pages: 24, max_context: 4096, prefill_rows: 2000, window_rows: 8 })
}

fn rank_with(env: &Env, drafter: bool, opts: ModelOptions) -> Inkling2LoopRank {
    let cfg = Inkling2LoopConfig::from_json(&serde_json::from_str(&std::fs::read_to_string(env.dir.join("config.json")).unwrap()).unwrap())
        .unwrap();
    let (ck, inv) = inventory::scan(&env.dir).unwrap();
    let w = bind::bind(&cfg, &inv).unwrap();
    let dw = device::load(&cfg, &env.dir, &ck, &inv, &w).unwrap();
    let mut rank = Inkling2LoopRank::new(cfg, dw, opts).unwrap();
    if drafter {
        let host = draft::load(&env.dir, &inv, &w.drafter).unwrap();
        rank.attach_drafter(&host, 4).unwrap();
    }
    rank
}

fn req(slot: usize, tokens: &[u32], first: usize) -> RowRequest {
    RowRequest { slot, tokens: tokens.to_vec(), first_position: first as u64 }
}

fn batch(slot: usize, tokens: &[u32], first: usize) -> RowBatch {
    RowBatch::from_requests(&[req(slot, tokens, first)])
}

/// Begins `slot` and prefills `tokens` in chunks of the given ends (the last end is `tokens.len()`).
fn prefill(rank: &mut Inkling2LoopRank, slot: usize, tokens: &[u32], ends: &[usize]) {
    rank.begin_slot(slot).unwrap();
    let mut at = 0;
    for &end in ends {
        rank.prefill_chunk(&batch(slot, &tokens[at..end], at), None).unwrap();
        at = end;
    }
    assert_eq!(at, tokens.len(), "the chunks cover the prompt");
    rank.flush().unwrap();
}

fn bytes_of(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Elements of `a` that differ from `b`, and the first of them.
fn diff(a: &[u16], b: &[u16]) -> (usize, Option<usize>) {
    assert_eq!(a.len(), b.len(), "planes of different lengths");
    let mut n = 0;
    let mut first = None;
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        if x != y {
            n += 1;
            first.get_or_insert(i);
        }
    }
    (n, first)
}

/// One plane of a safetensors file as the u16 words of its (BF16) data, and its shape.
fn read_plane(path: &Path, name: &str) -> (Vec<usize>, Vec<u16>) {
    let raw = std::fs::read(path).unwrap();
    let n = u64::from_le_bytes(raw[..8].try_into().unwrap()) as usize;
    let header: serde_json::Value = serde_json::from_slice(&raw[8..8 + n]).unwrap();
    let e = &header[name];
    assert_eq!(e["dtype"], "BF16", "plane {name}");
    let shape: Vec<usize> = e["shape"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
    let (a, b) = (e["data_offsets"][0].as_u64().unwrap() as usize, e["data_offsets"][1].as_u64().unwrap() as usize);
    let data = &raw[8 + n + a..8 + n + b];
    assert_eq!(data.len(), shape.iter().product::<usize>() * 2, "plane {name}: the data is not the shape");
    (shape, data.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect())
}

/// The plane `k` (0..4) of rows `r0..r0 + rows` of a taps buffer, one row after another.
fn tap_plane(taps: &[u16], k: usize, rows: std::ops::Range<usize>) -> Vec<u16> {
    rows.flat_map(|r| taps[r * TAP_ROW + k * H..r * TAP_ROW + (k + 1) * H].iter().copied()).collect()
}

#[test]
fn taps_equal_the_oracle_dump_planes() {
    let _g = serial();
    let Some(env) = env() else { return };
    let t = 700;
    let tokens = &env.tokens[..t];
    let mut rank = rank(&env, true);
    let dir = std::env::temp_dir().join(format!("loop_spec_dump_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);

    // one chunk with the dump on: the taps against the planes the dump grabs from the same buffers
    rank.set_dump(Some((dir.clone(), false))).unwrap();
    prefill(&mut rank, 0, tokens, &[t]);
    rank.set_dump(None).unwrap();
    let taps = rank.read_taps(t).unwrap();
    let file = dir.join("prefill00000.safetensors");
    let (shape, hidden) = read_plane(&file, "hidden");
    assert_eq!(shape, vec![49, t, H], "the dump's hidden plane");
    let (shape, h_final) = read_plane(&file, "h_final");
    assert_eq!(shape, vec![t, H], "the dump's h_final plane");
    for (k, want) in [(0, 5), (1, 23), (2, 41)] {
        assert_eq!(TAP_VISITS[k], want);
        let plane = &hidden[want * t * H..(want + 1) * t * H];
        let got = tap_plane(&taps, k, 0..t);
        let (n, first) = diff(&got, plane);
        println!("LOOP_SPEC_tap{k} visit {want} rows {t} elements {} mismatched {n} first {first:?}", got.len());
        assert!(got.iter().any(|&x| x != 0), "tap {k} is all zeros");
        assert_eq!(n, 0, "tap {k} (visit {want}) differs from hidden[{want}] (first at element {first:?})");
    }
    let got = tap_plane(&taps, 3, 0..t);
    let (n, first) = diff(&got, &h_final);
    println!("LOOP_SPEC_tap3 final norm rows {t} elements {} mismatched {n} first {first:?}", got.len());
    assert!(got.iter().any(|&x| x != 0), "tap 3 is all zeros");
    assert_eq!(n, 0, "tap 3 differs from h_final (first at element {first:?})");
    let _ = std::fs::remove_dir_all(&dir);

    // the same prompt in two chunks, dump off: both chunks' taps equal the one chunk's rows
    rank.end_slot(0);
    let cut = 311;
    rank.begin_slot(0).unwrap();
    rank.prefill_chunk(&batch(0, &tokens[..cut], 0), None).unwrap();
    let first = rank.read_taps(cut).unwrap();
    rank.prefill_chunk(&batch(0, &tokens[cut..], cut), None).unwrap();
    let second = rank.read_taps(t - cut).unwrap();
    rank.flush().unwrap();
    let (n1, f1) = diff(&first, &taps[..cut * TAP_ROW]);
    let (n2, f2) = diff(&second, &taps[cut * TAP_ROW..]);
    println!("LOOP_SPEC_chunks cut {cut} first_chunk_mismatched {n1} first {f1:?} second_chunk_mismatched {n2} first {f2:?}");
    assert_eq!(n1, 0, "the first chunk's taps differ from the one-chunk run's rows (first at element {f1:?})");
    assert_eq!(n2, 0, "the second chunk's taps differ from the one-chunk run's rows (first at element {f2:?})");
    assert_eq!(rank.draft_len(0), Some(t), "the drafter's context after two chunks");
    rank.end_slot(0);
}

/// The logits and top-64 candidates of the windows of 8 rows and of 1 row at position 600, three runs each (the shapes capture and replay).
fn window_bits(rank: &mut Inkling2LoopRank, tokens: &[u32]) -> Vec<(Vec<u8>, Candidates)> {
    let mut out = Vec::new();
    for rows in [8, 1] {
        let b = batch(0, &tokens[600..600 + rows], 600);
        for _ in 0..3 {
            let logits = bytes_of(&rank.window_logits(&b).unwrap());
            out.push((logits, rank.window_candidates(&b, COUNT).unwrap()));
        }
    }
    out
}

#[test]
fn no_drafter_means_no_tap_work_and_the_same_bits() {
    let _g = serial();
    let Some(env) = env() else { return };
    let mut plain = rank(&env, false);
    let mut drafting = rank(&env, true);
    assert!(!plain.has_drafter(), "the plain rank holds a drafter");
    assert!(drafting.has_drafter(), "the drafting rank holds no drafter");
    assert!(plain.draft_len(0).is_none(), "the plain rank has a drafter length");
    prefill(&mut plain, 0, &env.tokens[..600], &[600]);
    prefill(&mut drafting, 0, &env.tokens[..600], &[600]);
    assert!(plain.read_taps(1).is_err(), "a rank without a drafter read taps");
    assert!(plain.propose(&[(0, env.tokens[600], 600)]).is_err(), "a rank without a drafter proposed");
    let a = window_bits(&mut plain, &env.tokens);
    let b = window_bits(&mut drafting, &env.tokens);
    assert_eq!(a.len(), b.len());
    let mut same = 0;
    for (i, ((la, ca), (lb, cb))) in a.iter().zip(&b).enumerate() {
        assert!(la == lb, "window run {i}: the logits differ with the drafter attached");
        assert!(ca == cb, "window run {i}: the candidates differ with the drafter attached");
        same += 1;
    }
    println!("LOOP_SPEC_no_drafter_bits runs {same} equal (8-row and 1-row windows, logits and top-{COUNT})");
    // the taps of the drafting rank's last window (1 row) exist and are not the plain rank's absence
    assert!(drafting.read_taps(1).unwrap().iter().any(|&x| x != 0), "the drafting rank's taps are all zeros");
    plain.end_slot(0);
    drafting.end_slot(0);
}

#[test]
fn graph_replay_equals_eager_with_taps_on() {
    let _g = serial();
    let Some(env) = env() else { return };
    let tokens = &env.tokens;
    let mut rank = rank(&env, true);
    prefill(&mut rank, 0, &tokens[..600], &[600]);
    let mut windows = 0;
    for rows in [8usize, 1] {
        let b = batch(0, &tokens[600..600 + rows], 600);
        // a window of other tokens at the same positions: its taps differ, so a replay that wrote none could not pass
        let other: Vec<u32> = tokens[600..600 + rows].iter().map(|&t| t ^ 1).collect();
        let scramble = batch(0, &other, 600);
        rank.set_graphs(false);
        let logits = rank.window_logits(&b).unwrap();
        let taps_l = rank.read_taps(rows).unwrap();
        let cand = rank.window_candidates(&b, COUNT).unwrap();
        let taps_c = rank.read_taps(rows).unwrap();
        assert!(taps_l == taps_c, "{rows} rows: the eager logits and candidates windows wrote different taps");
        assert!(taps_l.iter().any(|&x| x != 0), "{rows} rows: the eager taps are all zeros");
        rank.window_logits(&scramble).unwrap();
        assert!(rank.read_taps(rows).unwrap() != taps_l, "{rows} rows: the scrambled window wrote the same taps");
        for run in 0..3 {
            rank.set_graphs(false);
            rank.window_logits(&scramble).unwrap();
            rank.set_graphs(true);
            let l = rank.window_logits(&b).unwrap();
            assert!(bytes_of(&l) == bytes_of(&logits), "{rows} rows run {run}: the graph window's logits differ from the eager window's");
            let (n, first) = diff(&rank.read_taps(rows).unwrap(), &taps_l);
            assert_eq!(n, 0, "{rows} rows run {run}: the graph window's taps differ after the logits window (first at element {first:?})");
            rank.set_graphs(false);
            rank.window_candidates(&scramble, COUNT).unwrap();
            rank.set_graphs(true);
            let c = rank.window_candidates(&b, COUNT).unwrap();
            assert!(c == cand, "{rows} rows run {run}: the graph window's candidates differ from the eager window's");
            let (n, first) = diff(&rank.read_taps(rows).unwrap(), &taps_c);
            assert_eq!(n, 0, "{rows} rows run {run}: the graph window's taps differ after the candidates window (first at element {first:?})");
            windows += 1;
        }
    }
    let st = rank.graph_stats();
    println!(
        "LOOP_SPEC_graph_taps windows {windows} captures {} replays {} eager {} capture_failures {}",
        st.captures, st.replays, st.eager_windows, st.capture_failures
    );
    assert_eq!(st.capture_failures, 0, "no capture failed: {:?}", st.last_failure);
    assert!(st.captures >= 1 && st.replays >= 1, "the shapes captured and replayed ({} captures, {} replays)", st.captures, st.replays);
    rank.end_slot(0);
}

#[test]
fn the_drafter_follows_prefill_and_commits() {
    let _g = serial();
    let Some(env) = env() else { return };
    let tokens = &env.tokens;
    let mut rank = rank(&env, true);
    let n = 700;
    prefill(&mut rank, 0, &tokens[..n], &[n]);
    assert_eq!(rank.draft_len(0), Some(n), "the drafter's length after a prefill of {n}");
    prefill(&mut rank, 1, &tokens[300..900], &[250, 600]);
    assert_eq!(rank.draft_len(1), Some(600), "the drafter's length after a prefill of 600 in two chunks");
    assert_eq!(rank.draft_len(2), Some(0), "a slot never begun holds nothing");

    // windows of 8 committed at 1, 3, 8, then 1 after an 8 (the rollback), and 8: the drafter holds exactly the kept rows
    let mut pos = n;
    for (i, keep) in [1usize, 3, 8, 1, 8].into_iter().enumerate() {
        rank.window_candidates(&batch(0, &tokens[pos..pos + 8], pos), COUNT).unwrap();
        rank.commit(0, keep);
        let at = pos + keep;
        // the commit is applied by the next call that needs it: `draft_refusal` on even rounds, `propose` on odd ones
        if i % 2 == 0 {
            let why = rank.draft_refusal(0, at).unwrap();
            assert!(why.is_none(), "round {i}: the drafter refuses at {at}: {why:?}");
        } else {
            let p = rank.propose(&[(0, tokens[at], at)]).unwrap();
            assert!(p[0].is_some(), "round {i}: no drafts at {at}");
        }
        assert_eq!(rank.draft_len(0), Some(at), "round {i}: the drafter's length after a commit of {keep} of a window at {pos}");
        println!("LOOP_SPEC_follow round {i} window_at {pos} keep {keep} draft_len {at}");
        pos = at;
    }
    let (a0, a1) = (tokens[pos], tokens[900]);

    // a request whose position is not the drafter's length gets nothing; the others in the call are served
    let alone = rank.propose(&[(0, a0, pos)]).unwrap();
    let alone = alone[0].expect("slot 0 drafts at its length");
    let mix = rank.propose(&[(0, a0, pos + 1), (1, a1, 600), (0, a0, pos - 1), (3, a0, 0)]).unwrap();
    assert!(mix[0].is_none() && mix[2].is_none(), "a request away from the drafter's length was served: {mix:?}");
    assert!(mix[3].is_none(), "a slot never begun was served");
    let solo1 = mix[1].expect("slot 1 drafts at 600 beside refused requests");
    assert_eq!(rank.draft_len(0), Some(pos), "refused requests moved the drafter");

    // deterministic and independent of the batch
    let again = rank.propose(&[(0, a0, pos)]).unwrap()[0].unwrap();
    assert_eq!(again, alone, "the same request twice gave different drafts");
    let both = rank.propose(&[(0, a0, pos), (1, a1, 600)]).unwrap();
    assert_eq!(both[0], Some(alone), "slot 0's drafts differ inside a call with a second slot");
    assert_eq!(both[1], Some(solo1), "slot 1's drafts differ between two calls");
    let swapped = rank.propose(&[(1, a1, 600), (0, a0, pos)]).unwrap();
    assert_eq!(swapped[0], Some(solo1), "slot 1's drafts differ when first in the call");
    assert_eq!(swapped[1], Some(alone), "slot 0's drafts differ when second in the call");
    let one = rank.propose(&[(1, a1, 600)]).unwrap()[0].unwrap();
    assert_eq!(one, solo1, "slot 1's drafts differ alone");
    println!("LOOP_SPEC_propose slot0_at {pos} drafts {alone:?} slot1_at 600 drafts {solo1:?}");
    rank.end_slot(0);
    rank.end_slot(1);
}

#[test]
fn draft_equals_the_forced_replay() {
    let _g = serial();
    let Some(env) = env() else { return };
    let tokens = &env.tokens;
    let mut rank = rank(&env, true);
    let n = 1000;
    // slot 0: the prompt in one chunk; slot 1: the same prompt in 500 + the rest
    prefill(&mut rank, 0, &tokens[..n], &[n]);
    prefill(&mut rank, 1, &tokens[..n], &[500, n]);
    let mut seq: Vec<u32> = tokens[..n].to_vec();
    let mut anchor = tokens[n];
    let (mut drafted, mut accepted, mut rounds) = (0usize, 0usize, 0usize);
    let mut last = None;
    for round in 0..4 {
        let pos = seq.len();
        let p0 = rank.propose(&[(0, anchor, pos)]).unwrap()[0].expect("slot 0 drafts");
        let p1 = rank.propose(&[(1, anchor, pos)]).unwrap()[0].expect("slot 1 drafts");
        assert_eq!(p0, p1, "round {round}: the drafts of the one-chunk and the two-chunk prefill differ");
        let both = rank.propose(&[(0, anchor, pos), (1, anchor, pos)]).unwrap();
        assert!(both[0] == Some(p0) && both[1] == Some(p0), "round {round}: the drafts differ inside one call");
        // the target's verify window over [anchor, d1..d7] on each slot: what the engine's round runs
        let window: Vec<u32> = std::iter::once(anchor).chain(p0).collect();
        let c0 = rank.window_candidates(&batch(0, &window, pos), COUNT).unwrap();
        let acc = (0..7).take_while(|&i| c0.ids[i * COUNT] as u32 == p0[i]).count();
        let next = c0.ids[acc * COUNT] as u32;
        rank.commit(0, acc + 1);
        let c1 = rank.window_candidates(&batch(1, &window, pos), COUNT).unwrap();
        assert!(c0 == c1, "round {round}: the target's window differs between the one-chunk and the two-chunk prefill");
        rank.commit(1, acc + 1);
        println!("LOOP_SPEC_replay round {round} pos {pos} drafts {p0:?} accepted {acc} next {next}");
        drafted += 7;
        accepted += acc;
        rounds += 1;
        seq.push(anchor);
        seq.extend_from_slice(&p0[..acc]);
        anchor = next;
        last = Some(p0);
    }
    // the last round's state: both slots propose the same block again
    let pos = seq.len();
    let q0 = rank.propose(&[(0, anchor, pos)]).unwrap()[0].expect("slot 0 drafts after the rounds");
    let q1 = rank.propose(&[(1, anchor, pos)]).unwrap()[0].expect("slot 1 drafts after the rounds");
    assert_eq!(q0, q1, "after {rounds} rounds the drafts of the two slots differ");
    println!("LOOP_SPEC_replay rounds {rounds} drafted {drafted} accepted {accepted} final_drafts {q0:?} previous {last:?}");
    // the drafter fed by the windows' taps against one fed by a prefill of the same ids (recorded equal; asserted so a drift of either path fails)
    prefill(&mut rank, 2, &seq, &[seq.len()]);
    let q2 = rank.propose(&[(2, anchor, pos)]).unwrap()[0].expect("slot 2 drafts");
    println!("LOOP_SPEC_replay_vs_prefill_context equal {} window_fed {q0:?} prefill_fed {q2:?}", q0 == q2);
    assert_eq!(q0, q2, "the drafter fed by the windows' taps proposes differently from one fed by a prefill of the same ids");
    for s in 0..3 {
        rank.end_slot(s);
    }
}

/// Seven proposals of `slot` alone at `pos`.
fn propose_one(rank: &mut Inkling2LoopRank, slot: usize, anchor: u32, pos: usize) -> [u32; 7] {
    rank.propose(&[(slot, anchor, pos)]).unwrap()[0].unwrap_or_else(|| panic!("slot {slot} has no drafts at {pos}"))
}

/// Prefills `p[from..to]` into `slot` (begun or restored) in chunks of at most 512 rows.
fn prefill_range(rank: &mut Inkling2LoopRank, slot: usize, p: &[u32], from: usize, to: usize) {
    let mut at = from;
    while at < to {
        let end = (at + 512).min(to);
        rank.prefill_chunk(&batch(slot, &p[at..end], at), None).unwrap();
        at = end;
    }
    rank.flush().unwrap();
}

/// The proposals of slots `a` and `b` (both at `pos`, anchor `anchor`): equal alone and together. Returns the block.
fn equal_proposals(rank: &mut Inkling2LoopRank, a: usize, b: usize, pos: usize, anchor: u32, what: &str) -> [u32; 7] {
    let pa = propose_one(rank, a, anchor, pos);
    let pb = propose_one(rank, b, anchor, pos);
    assert_eq!(pa, pb, "{what}: the drafts of slot {a} and slot {b} differ");
    let both = rank.propose(&[(a, anchor, pos), (b, anchor, pos)]).unwrap();
    assert!(both[0] == Some(pa) && both[1] == Some(pa), "{what}: the drafts differ inside one call: {both:?} against {pa:?}");
    pa
}

/// One verify round of two slots in step: equal proposals, one window `[anchor, d1..d7]` of each (one call), the candidates of both equal, the
/// greedy acceptance, the same commit on both. Returns the drafts, the accepted count and the target's next token.
fn verify_round(rank: &mut Inkling2LoopRank, a: usize, b: usize, pos: usize, anchor: u32, what: &str) -> ([u32; 7], usize, u32) {
    let drafts = equal_proposals(rank, a, b, pos, anchor, what);
    let window: Vec<u32> = std::iter::once(anchor).chain(drafts).collect();
    let c = rank.window_candidates(&RowBatch::from_requests(&[req(a, &window, pos), req(b, &window, pos)]), COUNT).unwrap();
    let half = 8 * COUNT;
    assert!(c.ids[..half] == c.ids[half..2 * half], "{what}: the candidate ids of the two slots' windows differ");
    assert!(bytes_of(&c.vals[..half]) == bytes_of(&c.vals[half..2 * half]), "{what}: the candidate values of the two slots' windows differ");
    let acc = (0..7).take_while(|&i| c.ids[i * COUNT] as u32 == drafts[i]).count();
    let next = c.ids[acc * COUNT] as u32;
    rank.commit(a, acc + 1);
    rank.commit(b, acc + 1);
    (drafts, acc, next)
}

/// A prompt of 1,400 ids (the id file cycled when it is shorter) and a rank of 2-slot snapshots over it: windows of up to 16 rows (two slots of 8).
fn snapshot_rank(env: &Env) -> Inkling2LoopRank {
    let opts = ModelOptions { slots: 4, kv_pages: 48, max_context: 4096, prefill_rows: 2000, window_rows: 16 };
    let mut rank = rank_with(env, true, opts);
    let bytes = rank.enable_snapshots(2).unwrap();
    let priced = gb_model::families::inkling2_loop::memory::snapshot_bytes(&rank.cfg, true, false);
    assert_eq!(bytes, priced, "a snapshot slot holds the bytes the memory model priced");
    println!("LOOP_SPEC_snapshot_bytes {bytes} priced {priced}");
    rank
}

fn long_prompt(env: &Env) -> Vec<u32> {
    env.tokens.iter().cycle().take(1400).copied().collect()
}

#[test]
fn a_snapshot_restores_the_drafters_proposals() {
    let _g = serial();
    let Some(env) = env() else { return };
    let p = long_prompt(&env);
    let n = p.len();
    let mut rank = snapshot_rank(&env);
    let anchor = env.tokens[5];
    for cut in [512usize, 700, 1024, 1100] {
        // slot 0 prefills the cut, is snapshotted, then prefills the rest; slot 1 restores the snapshot and prefills the same rest
        rank.begin_slot(0).unwrap();
        prefill_range(&mut rank, 0, &p, 0, cut);
        assert_eq!(rank.draft_len(0), Some(cut), "cut {cut}: the drafter's length after the cut");
        let (snap, pages) = rank.take_snapshot(0, cut).unwrap().unwrap_or_else(|| panic!("cut {cut}: no snapshot was taken"));
        prefill_range(&mut rank, 0, &p, cut, n);
        rank.restore_prefix(1, snap, &pages, cut).unwrap();
        assert_eq!(rank.draft_len(1), Some(cut), "cut {cut}: the restore left the drafter's book empty");
        prefill_range(&mut rank, 1, &p, cut, n);
        assert_eq!(rank.draft_len(0), Some(n), "cut {cut}: slot 0's drafter length");
        assert_eq!(rank.draft_len(1), Some(n), "cut {cut}: slot 1's drafter length");
        let first = equal_proposals(&mut rank, 0, 1, n, anchor, &format!("cut {cut} after the prefill"));
        let (drafts, acc, next) = verify_round(&mut rank, 0, 1, n, anchor, &format!("cut {cut} verify round"));
        assert_eq!(drafts, first);
        let after = n + acc + 1;
        // the commit reaches the drafter when the next call applies it (a proposal here)
        let again = equal_proposals(&mut rank, 0, 1, after, next, &format!("cut {cut} after the commit"));
        assert_eq!(rank.draft_len(0), Some(after), "cut {cut}: slot 0's drafter length after the commit");
        assert_eq!(rank.draft_len(1), Some(after), "cut {cut}: slot 1's drafter length after the commit");
        println!("LOOP_SPEC_snapshot cut {cut} pages {} drafts {first:?} accepted {acc} next_drafts {again:?}", pages.len());
        rank.release_prefix(snap, &pages);
        rank.end_slot(0);
        rank.end_slot(1);
    }
}

/// The trained DFlash2 draft's pack, when the environment names one (the published checkpoint or an EXL3 copy): the test that restores its
/// context window runs only then, as the other family's draft tests do.
fn dflash_dir() -> Option<PathBuf> {
    match std::env::var_os("REXL3_INKLING2_LOOP_DRAFT_DIR").map(PathBuf::from) {
        Some(d) if d.join("config.json").exists() => Some(d),
        _ => {
            eprintln!("REXL3_INKLING2_LOOP_DRAFT_DIR is not set (or has no config.json): not run");
            None
        }
    }
}

/// [`snapshot_rank`] with the trained DFlash2 draft attached instead of the pack's own, and 2 snapshot slots of both states' bytes.
fn snapshot_rank_dflash(env: &Env, dir: &Path) -> Inkling2LoopRank {
    use gb_model::draft::{Draft, DraftGeom, BLOCK};
    let cfg = Inkling2LoopConfig::from_json(&serde_json::from_str(&std::fs::read_to_string(env.dir.join("config.json")).unwrap()).unwrap())
        .unwrap();
    let (ck, inv) = inventory::scan(&env.dir).unwrap();
    let w = bind::bind(&cfg, &inv).unwrap();
    let head_bits = w.unembed.bits() as usize;
    let dw = device::load(&cfg, &env.dir, &ck, &inv, &w).unwrap();
    let opts = ModelOptions { slots: 4, kv_pages: 48, max_context: 4096, prefill_rows: 2000, window_rows: 16 };
    let mut rank = Inkling2LoopRank::new(cfg.clone(), dw, opts.clone()).unwrap();
    let pack = gb_model::pack::Pack::open(dir).unwrap();
    let (draft, _) = Draft::load_geom_quant(
        &pack,
        DraftGeom::INKLING2_MINI,
        head_bits,
        cfg.vocab.next_multiple_of(128),
        opts.slots,
        2048,
        BLOCK,
        0,
    )
    .unwrap();
    rank.attach_dflash(draft).unwrap();
    let bytes = rank.enable_snapshots(2).unwrap();
    let priced = gb_model::families::inkling2_loop::memory::snapshot_bytes(&cfg, false, true);
    assert_eq!(bytes, priced, "a snapshot slot holds the DFlash2 window the memory model priced");
    println!("LOOP_SPEC_dflash_snapshot_bytes {bytes} priced {priced}");
    rank
}

#[test]
fn a_dflash2_snapshot_restores_the_context_window() {
    let _g = serial();
    let Some(env) = env() else { return };
    let Some(ddir) = dflash_dir() else { return };
    // 3,000 tokens: the window is the last 2,048, and it wraps the draft's 2,560-row ring (lo 952, 1,608 rows before the wrap)
    let (cap, w) = (gb_cuda::dflash2::DraftCtxLayout::DEFAULT_CAP, gb_cuda::dflash2::DraftCtxLayout::WINDOW);
    let p: Vec<u32> = env.tokens.iter().cycle().take(3000).copied().collect();
    let n = p.len();
    let lo = n - w;
    assert!(lo % cap + w > cap, "the window wraps the ring");
    let mut rank = snapshot_rank_dflash(&env, &ddir);
    rank.begin_slot(0).unwrap();
    prefill_range(&mut rank, 0, &p, 0, n);
    assert_eq!(rank.draft_len(0), Some(n), "the draft's context after the prefill");
    let want = rank.dflash().unwrap().ring_window_hash(0, lo, w).unwrap();
    let (snap, pages) = rank.take_snapshot(0, n).unwrap().expect("a snapshot of the prefill");
    rank.restore_prefix(1, snap, &pages, n).unwrap();
    rank.flush().unwrap();
    assert_eq!(rank.draft_len(1), Some(n), "the restore left the draft's context empty");
    assert_eq!(
        rank.dflash().unwrap().ring_window_hash(1, lo, w).unwrap(),
        want,
        "the restored context window is the snapshot's, bit for bit"
    );
    // the restored slot drafts what the slot the snapshot was taken from drafts, and its proposals are not empty
    let anchor = env.tokens[5];
    let first = equal_proposals(&mut rank, 0, 1, n, anchor, "after the restore");
    assert!(first.iter().any(|&t| t != 0));
    let (drafts, acc, next) = verify_round(&mut rank, 0, 1, n, anchor, "the restore's first round");
    assert_eq!(drafts, first);
    let after = n + acc + 1;
    equal_proposals(&mut rank, 0, 1, after, next, "after the commit");
    assert_eq!(rank.draft_len(0), Some(after), "slot 0's context after the commit");
    assert_eq!(rank.draft_len(1), Some(after), "slot 1's context after the commit");
    println!("LOOP_SPEC_dflash_snapshot cut {n} lo {lo} pages {} drafts {first:?} accepted {acc}", pages.len());
    rank.release_prefix(snap, &pages);
    rank.end_slot(0);
    rank.end_slot(1);
}

#[test]
fn a_cached_decode_equals_the_uncached_one_through_windows() {
    let _g = serial();
    let Some(env) = env() else { return };
    let p = long_prompt(&env);
    let n = p.len();
    let cut = 700;
    let mut rank = snapshot_rank(&env);
    // an earlier prefill of P[..700] in slot 2 leaves the snapshot slot 1 restores
    rank.begin_slot(2).unwrap();
    prefill_range(&mut rank, 2, &p, 0, cut);
    let (snap, pages) = rank.take_snapshot(2, cut).unwrap().expect("a snapshot of the earlier prefill");
    rank.end_slot(2);
    // slot 0: uncached, in the chunks the cached slot's two parts make
    rank.begin_slot(0).unwrap();
    prefill_range(&mut rank, 0, &p, 0, cut);
    prefill_range(&mut rank, 0, &p, cut, n);
    rank.restore_prefix(1, snap, &pages, cut).unwrap();
    assert_eq!(rank.draft_len(1), Some(cut), "the restore left the drafter's book empty");
    prefill_range(&mut rank, 1, &p, cut, n);
    assert_eq!(rank.draft_len(0), Some(n));
    assert_eq!(rank.draft_len(1), Some(n));

    let (mut pos, mut anchor) = (n, env.tokens[5]);
    let mut committed: Vec<u32> = Vec::new();
    for round in 0..6 {
        let (drafts, acc, next) = verify_round(&mut rank, 0, 1, pos, anchor, &format!("round {round}"));
        committed.push(anchor);
        committed.extend_from_slice(&drafts[..acc]);
        pos += acc + 1;
        anchor = next;
        println!("LOOP_SPEC_cached_decode round {round} pos {pos} drafts {drafts:?} accepted {acc} next {next}");
    }
    // both slots committed the same tokens by construction of `verify_round` (one acceptance for both, their candidates equal): the drafters
    // and the target states they left agree on the next block too
    let last = equal_proposals(&mut rank, 0, 1, pos, anchor, "after the six rounds");
    println!("LOOP_SPEC_cached_decode committed {} tokens {committed:?} final_drafts {last:?}", committed.len());
    rank.release_prefix(snap, &pages);
    rank.end_slot(0);
    rank.end_slot(1);
}

/// The chat prompt of `inkling2_loop_rank.rs`, tokenized with the pack's tokenizer.
const SKY: [u32; 26] = [
    200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 13, 24, 200010, 200000, 200004, 100887, 149881, 150011, 156021, 151661,
    149876, 158808, 149884, 152978, 152778, 13, 200010,
];

/// A drafter that proposes nothing a verify window accepts is a drafter with wrong weights or taps: on a real chat prompt some drafts of 16 rounds
/// are accepted (the replay test above runs noise prompts, where none are).
#[test]
fn drafts_are_accepted_on_a_chat_prompt() {
    let _g = serial();
    let Some(env) = env() else { return };
    // two slots of an 8-row window each
    let mut rank = rank_with(&env, true, ModelOptions { slots: 4, kv_pages: 24, max_context: 4096, prefill_rows: 2000, window_rows: 16 });
    rank.begin_slot(0).unwrap();
    rank.begin_slot(1).unwrap();
    let c = rank.prefill_chunk(&batch(0, &SKY, 0), Some(SKY.len() - 1)).unwrap().expect("candidates of the last row");
    rank.prefill_chunk(&batch(1, &SKY, 0), None).unwrap();
    rank.flush().unwrap();
    let (mut pos, mut anchor) = (SKY.len(), c.ids[0] as u32);
    let (mut accepted, mut rounds) = (0usize, 0usize);
    for round in 0..16 {
        let (drafts, acc, next) = verify_round(&mut rank, 0, 1, pos, anchor, &format!("round {round}"));
        println!("LOOP_SPEC_chat round {round} pos {pos} drafts {drafts:?} accepted {acc} next {next}");
        accepted += acc;
        rounds += 1;
        pos += acc + 1;
        anchor = next;
    }
    println!("LOOP_SPEC_chat rounds {rounds} accepted {accepted}");
    assert!(accepted > 0, "no draft of {rounds} rounds on a chat prompt was accepted: the drafter's weights or taps are wrong");
    rank.end_slot(0);
    rank.end_slot(1);
}

/// The rank's and the drafter's host staging is released by `flush` (the step's own sync) even when no stream proposes: the drafter's copies of
/// every commit used to wait for a proposal's sync that never came, a leak of a few small buffers a window.
#[test]
fn flush_releases_the_drafters_staging_when_nothing_proposes() {
    let _g = serial();
    let Some(env) = env() else { return };
    let mut rank = rank(&env, true);
    prefill(&mut rank, 0, &env.tokens[..600], &[600]);
    let mut worst = 0;
    for w in 0..40 {
        let pos = 600 + w;
        // what the backend does each step: flush, a window, its commit; the drafter is fed by the commit at the next call and never asked
        rank.flush().unwrap();
        rank.window_candidates(&batch(0, &env.tokens[pos..pos + 1], pos), COUNT).unwrap();
        rank.commit(0, 1);
        rank.flush().unwrap();
        worst = worst.max(rank.draft_staged().unwrap());
        assert_eq!(rank.staged(), 0, "window {w}: the rank's staging after a flush");
    }
    println!("LOOP_SPEC_staged worst_after_flush {worst}");
    assert_eq!(worst, 0, "the drafter's staging was not released by flush");
    rank.end_slot(0);
}
