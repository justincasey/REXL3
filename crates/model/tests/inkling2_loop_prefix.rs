//! The Inkling 2 Mini rank's snapshot and restore on a GPU and the real pack (`REXL3_INKLING2_LOOP_DIR`): after a restore, the rest of the
//! prefill and the decode are bit-identical to the run that never stopped (`families::inkling2_loop::model::snapshot`).
//!
//! * `prefix_exact_at_cuts`: for cuts below, at and above the 1,024-token window and around the ring's wraps (1,031 and 2,062), on
//!   different chunk grids for the cold run and the resumed one: the restored slot's state (every sliding visit's last 1,024 ring rows,
//!   the 8 global visits' int8 K/V of every position, all 48 visits' conv state) equals the cold slot's at the cut; the candidates of
//!   the last row of the rest of the prefill, the state after it and 4 greedy decode steps (the first as the full logits plane) are
//!   equal bit for bit; the pages and snapshot slots all come back.
//! * `prefix_logits_planes_equal`: the next prefill chunk's full logits plane (`REXL3_INKLING2_LOOP_DUMP`: hidden, core_out, h_final,
//!   logits of every row) is byte-equal between the cold slot and the restored one.
//! * `prefix_restore_after_eviction`: the donor's slot is reused and its pages recycled, another snapshot is evicted, and a restore from the
//!   surviving snapshot still gives the cold result; a released snapshot cannot be restored; every page returns.
//! * `prefix_restore_beside_decoding_streams`: a restore and the prefill after it between the windows of two decoding streams, then
//!   windows of both together: every stream equals its solo run.
//! * `prefix_long_prompt`: a 12,300-token prompt cut at 12,000.
//! * `prefix_snapshot_costs`: the time of a snapshot and a restore (a measurement; no assertion on time).
//!
//! Lines starting `LOOP_PFX` are the measured values. Prompts are pseudo-random token ids (`LOOP_PFX_SEED`): the invariant is bitwise, not
//! semantic.

use gb_cuda::device_available;
use gb_engine::RowRequest;
use gb_model::families::inkling2_loop::config::{Inkling2LoopConfig, IMAGE_PAD_ID};
use gb_model::families::inkling2_loop::model::{load_pack, Inkling2LoopRank, ModelOptions, SlotState};
use gb_model::families::inkling2_loop::vision::{LoopImageFeatures, LoopSplice};
use gb_model::forward::Candidates;
use gb_model::rows::RowBatch;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

const KV_PAGES: usize = 400;

fn pack_dir() -> Option<PathBuf> {
    let dir = PathBuf::from(std::env::var_os("REXL3_INKLING2_LOOP_DIR")?);
    dir.join("config.json").exists().then_some(dir)
}

/// A rank with 4 slots on the real pack, or `None` (and a line saying why) without a device or the pack.
fn open(snapshots: usize) -> Option<Inkling2LoopRank> {
    if !device_available() {
        eprintln!("no CUDA device: not run");
        return None;
    }
    let Some(dir) = pack_dir() else {
        eprintln!("REXL3_INKLING2_LOOP_DIR unset: not run");
        return None;
    };
    let cfg =
        Inkling2LoopConfig::from_json(&serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap())
            .unwrap();
    let w = load_pack(&cfg, &dir).unwrap();
    let opts = ModelOptions { slots: 4, kv_pages: KV_PAGES, max_context: 16384, prefill_rows: 2048, window_rows: 8 };
    let mut rank = Inkling2LoopRank::new(cfg, w, opts).unwrap();
    let bytes = rank.enable_snapshots(snapshots).unwrap();
    println!("LOOP_PFX_snapshot_slot_bytes {bytes} slots {snapshots}");
    Some(rank)
}

fn seed() -> u64 {
    std::env::var("LOOP_PFX_SEED").ok().and_then(|s| s.parse().ok()).unwrap_or(20_261_123)
}

fn mix(a: u64, b: u64) -> u64 {
    let mut x = a ^ b.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^= x >> 31;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^ (x >> 29)
}

/// `n` pseudo-random token ids from the text part of the vocabulary.
fn tokens(stream: u64, n: usize) -> Vec<u32> {
    (0..n).map(|i| 1000 + (mix(seed() ^ stream, i as u64) % 140_000) as u32).collect()
}

fn batch(slot: usize, toks: &[u32], first: usize) -> RowBatch {
    RowBatch::from_requests(&[RowRequest { slot, tokens: toks.to_vec(), first_position: first as u64 }])
}

/// An image in a prompt: its first placeholder row and its feature rows (synthetic, seeded).
#[derive(Clone)]
struct Img {
    start: usize,
    f: Arc<LoopImageFeatures>,
}

/// Seeded bf16 feature rows of `merged.0 x merged.1` tokens, 2,304 wide, values in [-2, 2] (the scale of normed embeddings).
fn feats(seed: u64, merged: (usize, usize)) -> Arc<LoopImageFeatures> {
    let tokens = merged.0 * merged.1;
    let rows: Vec<u16> = (0..tokens * 2304)
        .map(|i| {
            let x = (mix(seed, i as u64) % 40_001) as f32 / 10_000.0 - 2.0;
            (x.to_bits() >> 16) as u16
        })
        .collect();
    Arc::new(LoopImageFeatures::from_rows(rows, merged, 2304, mix(seed, 7) | 1).unwrap())
}

/// `toks` with the placeholder id over each image's rows.
fn with_placeholders(toks: &[u32], imgs: &[Img]) -> Vec<u32> {
    let mut t = toks.to_vec();
    for im in imgs {
        for x in &mut t[im.start..im.start + im.f.tokens] {
            *x = IMAGE_PAD_ID;
        }
    }
    t
}

/// `toks[from..to]` on `slot` in chunks of `width` rows (a prefill from 0 begins the slot); the candidates of the last row when asked.
fn prefill(
    rank: &mut Inkling2LoopRank,
    slot: usize,
    toks: &[u32],
    from: usize,
    to: usize,
    width: usize,
    want: bool,
) -> Option<Candidates> {
    prefill_img(rank, slot, toks, &[], from, to, width, want)
}

/// [`prefill`] of a prompt with images: every chunk takes the part of each image that lies inside it (from the prompt's own rows, so a
/// prefill that starts at a restored length skips the images before it and clips the later ones to its own chunk grid).
#[allow(clippy::too_many_arguments)]
fn prefill_img(
    rank: &mut Inkling2LoopRank,
    slot: usize,
    toks: &[u32],
    imgs: &[Img],
    from: usize,
    to: usize,
    width: usize,
    want: bool,
) -> Option<Candidates> {
    if from == 0 {
        rank.begin_slot(slot).unwrap();
    }
    let (mut at, mut cand) = (from, None);
    while at < to {
        let end = (at + width).min(to);
        let splices: Vec<LoopSplice> =
            imgs.iter().filter_map(|im| LoopSplice::whole(im.f.clone(), im.start).clip(at, end)).collect();
        let w = (end == to && want).then_some(end - at - 1);
        cand = if splices.is_empty() {
            rank.prefill_chunk(&batch(slot, &toks[at..end], at), w).unwrap()
        } else {
            rank.prefill_chunk_mm(&batch(slot, &toks[at..end], at), w, &splices).unwrap()
        };
        at = end;
    }
    rank.flush().unwrap();
    cand
}

/// A one-row window on `slot` at `pos`, committed.
fn decode(rank: &mut Inkling2LoopRank, slot: usize, token: u32, pos: usize) -> Candidates {
    let c = rank.window_candidates(&batch(slot, &[token], pos), 64).unwrap();
    rank.commit(slot, 1);
    c
}

/// `steps` greedy decode steps after the prefill whose last-row candidates are `first`, from position `pos`.
fn greedy(rank: &mut Inkling2LoopRank, slot: usize, first: &Candidates, pos: usize, steps: usize) -> Vec<Candidates> {
    let mut out = Vec::new();
    let mut next = first.ids[0] as u32;
    for i in 0..steps {
        let c = decode(rank, slot, next, pos + i);
        next = c.ids[0] as u32;
        out.push(c);
    }
    rank.flush().unwrap();
    out
}

fn sha(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().take(8).map(|b| format!("{b:02x}")).collect()
}

fn cands_sha(cs: &[Candidates]) -> String {
    let mut b = Vec::new();
    for c in cs {
        b.extend(c.ids.iter().flat_map(|x| x.to_le_bytes()));
        b.extend(c.vals.iter().flat_map(|x| x.to_bits().to_le_bytes()));
    }
    sha(&b)
}

fn state_sha(s: &SlotState) -> String {
    let mut h = Sha256::new();
    h.update((s.len as u64).to_le_bytes());
    for part in s.kv.iter().chain(&s.rings) {
        h.update(part);
    }
    h.update(&s.conv);
    h.finalize().iter().take(8).map(|b| format!("{b:02x}")).collect()
}

fn first_diff(a: &[u8], b: &[u8]) -> String {
    match a.iter().zip(b).position(|(x, y)| x != y) {
        Some(i) => format!("byte {i} of {} ({:#04x} vs {:#04x})", a.len(), a[i], b[i]),
        None => format!("lengths {} vs {}", a.len(), b.len()),
    }
}

/// The two states are equal, or the first part and byte that differ are named.
fn assert_state(what: &str, a: &SlotState, b: &SlotState) {
    assert_eq!(a.len, b.len, "{what}: lengths");
    for (i, (x, y)) in a.kv.iter().zip(&b.kv).enumerate() {
        assert!(x == y, "{what}: global visit {i}'s KV differs at {}", first_diff(x, y));
    }
    for (i, (x, y)) in a.rings.iter().zip(&b.rings).enumerate() {
        assert!(x == y, "{what}: sliding visit {i}'s ring rows differ at {}", first_diff(x, y));
    }
    assert!(a.conv == b.conv, "{what}: conv state differs at {}", first_diff(&a.conv, &b.conv));
}

fn assert_cands(what: &str, a: &Candidates, b: &Candidates) {
    assert!(
        a == b,
        "{what}: candidates differ (ids {:?} vs {:?}; vals {:?} vs {:?})",
        &a.ids[..4],
        &b.ids[..4],
        &a.vals[..4],
        &b.vals[..4]
    );
}

/// One scenario: a cold prefill of `toks[..total]` that snapshots at `cut` (chunks of `cold` rows), then the restored slot's rest of the
/// prefill (chunks of `resumed` rows) and four decode steps against it. Returns the digests for the record.
fn scenario(
    rank: &mut Inkling2LoopRank,
    toks: &[u32],
    cut: usize,
    total: usize,
    cold: usize,
    resumed: usize,
) -> (String, String, String) {
    scenario_img(rank, toks, &[], cut, total, cold, resumed)
}

/// [`scenario`] of a prompt with images (`toks` already holds the placeholders).
fn scenario_img(
    rank: &mut Inkling2LoopRank,
    toks: &[u32],
    imgs: &[Img],
    cut: usize,
    total: usize,
    cold: usize,
    resumed: usize,
) -> (String, String, String) {
    let baseline = rank.free_pages();
    // the cold run: slot 0
    prefill_img(rank, 0, toks, imgs, 0, cut, cold, false);
    let at_cut = rank.read_slot_state(0).unwrap();
    let (snap, pages) = rank.take_snapshot(0, cut).unwrap().expect("a free snapshot slot");
    assert_eq!(pages.len(), cut.div_ceil(256));
    let cold_cand = prefill_img(rank, 0, toks, imgs, cut, total, cold, true).unwrap();
    let cold_end = rank.read_slot_state(0).unwrap();
    // the first decode step as the full logits plane, the rest as candidates
    let t0 = cold_cand.ids[0] as u32;
    let cold_logits = rank.window_logits(&batch(0, &[t0], total)).unwrap();
    rank.commit(0, 1);
    let next = {
        let row = &cold_logits[..200_058];
        let mut best = 0;
        for (i, &v) in row.iter().enumerate() {
            if v > row[best] {
                best = i;
            }
        }
        best as u32
    };
    let mut cold_trace = Vec::new();
    let mut tok = next;
    for i in 0..3 {
        let c = decode(rank, 0, tok, total + 1 + i);
        tok = c.ids[0] as u32;
        cold_trace.push(c);
    }
    rank.flush().unwrap();
    rank.end_slot(0);

    // the resumed run: slot 1, restored from the snapshot
    rank.restore_prefix(1, snap, &pages, cut).unwrap();
    let restored = rank.read_slot_state(1).unwrap();
    assert_state(&format!("cut {cut}: the restored state"), &restored, &at_cut);
    let cand = prefill_img(rank, 1, toks, imgs, cut, total, resumed, true).unwrap();
    assert_cands(&format!("cut {cut} (cold {cold}, resumed {resumed}): last row after the restore"), &cand, &cold_cand);
    assert_state(&format!("cut {cut}: the state after the rest of the prefill"), &rank.read_slot_state(1).unwrap(), &cold_end);
    let logits = rank.window_logits(&batch(1, &[t0], total)).unwrap();
    rank.commit(1, 1);
    assert!(
        logits.iter().zip(&cold_logits).all(|(a, b)| a.to_bits() == b.to_bits()) && logits.len() == cold_logits.len(),
        "cut {cut}: the first decode step's logits plane differs"
    );
    let mut tok = next;
    let mut trace = Vec::new();
    for i in 0..3 {
        let c = decode(rank, 1, tok, total + 1 + i);
        tok = c.ids[0] as u32;
        trace.push(c);
    }
    rank.flush().unwrap();
    for (i, (a, b)) in trace.iter().zip(&cold_trace).enumerate() {
        assert_cands(&format!("cut {cut}: decode step {}", i + 1), a, b);
    }
    rank.end_slot(1);
    rank.release_prefix(snap, &pages);
    assert_eq!((rank.free_pages(), rank.held_snapshots()), (baseline, 0), "cut {cut}: pages or snapshot slots leaked");
    (cands_sha(&[cold_cand]), state_sha(&cold_end), cands_sha(&cold_trace))
}

#[test]
fn prefix_exact_at_cuts() {
    let Some(mut rank) = open(2) else { return };
    // (cut, cold chunk rows, resumed chunk rows): cuts below the window, on page boundaries, at the window (1,024), around the ring's first
    // wrap (1,031) and the second (2,062), and the grids differ between the two runs (a cut is never on both grids)
    let cases: [(usize, usize, usize); 20] = [
        (1, 2048, 129),
        (255, 700, 129),
        (256, 700, 7),
        (300, 2048, 300),
        (512, 129, 1),
        (1023, 700, 129),
        (1024, 2048, 300),
        (1025, 300, 7),
        (1030, 700, 129),
        (1031, 700, 129),
        (1032, 2048, 1),
        (1100, 300, 129),
        (1500, 129, 700),
        (2047, 2048, 129),
        (2048, 700, 300),
        (2049, 300, 129),
        (2062, 2048, 7),
        (2063, 700, 129),
        (3000, 2048, 300),
        (4096, 700, 129),
    ];
    for (n, &(cut, cold, resumed)) in cases.iter().enumerate() {
        let toks = tokens(n as u64, cut + 200);
        let (cand, state, trace) = scenario(&mut rank, &toks, cut, cut + 200, cold, resumed);
        println!("LOOP_PFX_cut {cut} cold_chunk {cold} resumed_chunk {resumed} last_row_sha {cand} state_sha {state} decode_sha {trace} identical");
    }
    // the decode windows of 20 cold and 20 restored runs went through the graph cache (on by default): a window shape is captured on its
    // second sighting and replayed after, so the restored runs' decode steps are replays compared with the cold runs' eager and captured ones
    let g = rank.graph_stats();
    println!(
        "LOOP_PFX_graphs captures {} replays {} eager_windows {} capture_failures {}",
        g.captures, g.replays, g.eager_windows, g.capture_failures
    );
}

#[test]
fn prefix_long_prompt() {
    let Some(mut rank) = open(1) else { return };
    let toks = tokens(99, 12_300);
    let (cand, state, trace) = scenario(&mut rank, &toks, 12_000, 12_300, 2048, 300);
    println!("LOOP_PFX_long total 12300 cut 12000 last_row_sha {cand} state_sha {state} decode_sha {trace} identical");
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

#[test]
fn prefix_logits_planes_equal() {
    let Some(mut rank) = open(1) else { return };
    let out = std::env::var_os("LOOP_TEST_OUT").map(PathBuf::from).unwrap_or_else(std::env::temp_dir).join("loop-prefix-planes");
    let _ = std::fs::remove_dir_all(&out);
    for (n, &(cut, cold)) in [(300usize, 2048usize), (1024, 700), (1500, 129), (2048, 700)].iter().enumerate() {
        let toks = tokens(500 + n as u64, cut + 40);
        prefill(&mut rank, 0, &toks, 0, cut, cold, false);
        let (snap, pages) = rank.take_snapshot(0, cut).unwrap().unwrap();
        let (da, db) = (out.join(format!("cold{cut}")), out.join(format!("cached{cut}")));
        // the next chunk (40 rows) on the cold slot, dumped; then on the restored slot, dumped
        rank.set_dump(Some((da.clone(), false))).unwrap();
        prefill(&mut rank, 0, &toks, cut, cut + 40, 2048, true);
        rank.set_dump(None).unwrap();
        rank.end_slot(0);
        rank.restore_prefix(1, snap, &pages, cut).unwrap();
        rank.set_dump(Some((db.clone(), false))).unwrap();
        prefill(&mut rank, 1, &toks, cut, cut + 40, 2048, true);
        rank.set_dump(None).unwrap();
        rank.end_slot(1);
        rank.release_prefix(snap, &pages);
        let mut shas = Vec::new();
        for name in ["hidden", "core_out", "h_final", "logits"] {
            let (a, b) = (plane(&da.join("prefill00000.safetensors"), name), plane(&db.join("prefill00000.safetensors"), name));
            assert!(a == b, "cut {cut}: the {name} plane differs at {}", first_diff(&a, &b));
            shas.push(format!("{name} {} ({} B)", sha(&a), a.len()));
        }
        println!("LOOP_PFX_planes cut {cut} next_chunk_rows 40 {} identical", shas.join(" "));
        let _ = std::fs::remove_dir_all(&da);
        let _ = std::fs::remove_dir_all(&db);
    }
    let _ = std::fs::remove_dir_all(&out);
}

#[test]
fn prefix_restore_after_eviction() {
    let Some(mut rank) = open(2) else { return };
    let (cut, total) = (1092usize, 1500usize);
    let a = tokens(7, total);
    let b = tokens(8, 1600);
    let baseline = rank.free_pages();
    // the donor, then its slot reused by an unrelated prompt (its ring and recycled pages are overwritten), each leaving a snapshot
    prefill(&mut rank, 0, &a, 0, cut, 700, false);
    let at_cut = rank.read_slot_state(0).unwrap();
    let (sa, pa) = rank.take_snapshot(0, cut).unwrap().unwrap();
    let cold = prefill(&mut rank, 0, &a, cut, total, 700, true).unwrap();
    let cold_end = rank.read_slot_state(0).unwrap();
    let cold_trace = greedy(&mut rank, 0, &cold, total, 4);
    rank.end_slot(0);
    prefill(&mut rank, 0, &b, 0, cut, 700, false);
    let (sb, pb) = rank.take_snapshot(0, cut).unwrap().unwrap();
    prefill(&mut rank, 0, &b, cut, 1600, 700, false);
    rank.end_slot(0);
    assert_eq!((rank.held_snapshots(), rank.free_snapshots()), (2, 0));
    let check = |rank: &mut Inkling2LoopRank, slot: usize, what: &str| {
        rank.restore_prefix(slot, sa, &pa, cut).unwrap();
        assert_state(&format!("{what}: restored"), &rank.read_slot_state(slot).unwrap(), &at_cut);
        let c = prefill(rank, slot, &a, cut, total, 129, true).unwrap();
        assert_cands(&format!("{what}: last row"), &c, &cold);
        assert_state(&format!("{what}: after the prefill"), &rank.read_slot_state(slot).unwrap(), &cold_end);
        for (i, (x, y)) in greedy(rank, slot, &c, total, 4).iter().zip(&cold_trace).enumerate() {
            assert_cands(&format!("{what}: decode {i}"), x, y);
        }
        rank.end_slot(slot);
    };
    check(&mut rank, 2, "after the donor's slot was reused");
    // the comparison is not vacuous: another prompt's state at the same cut gives another answer
    rank.restore_prefix(1, sb, &pb, cut).unwrap();
    let other = prefill(&mut rank, 1, &a, cut, total, 129, true).unwrap();
    assert!(other != cold, "a restore from another prompt's snapshot left the reply unchanged: the equality tests prove nothing");
    rank.end_slot(1);
    // an eviction (the other snapshot is released) and a second restore from the survivor
    let before = rank.free_pages();
    rank.release_prefix(sb, &pb);
    assert!(rank.free_pages() > before, "the evicted snapshot's own pages go back to the pool");
    assert_eq!((rank.held_snapshots(), rank.free_snapshots()), (1, 1));
    check(&mut rank, 3, "after another snapshot was evicted");
    // a snapshot slot is reused by a new snapshot, and the first still restores
    prefill(&mut rank, 0, &b, 0, 700, 700, false);
    let (sc, pc) = rank.take_snapshot(0, 700).unwrap().unwrap();
    rank.end_slot(0);
    assert_eq!(sc, sb, "the freed snapshot slot is the one reused");
    check(&mut rank, 1, "after its neighbour slot was refilled");
    rank.release_prefix(sc, &pc);
    // released: nothing to restore, an error by name, and the slot holds nothing
    rank.release_prefix(sa, &pa);
    let e = rank.restore_prefix(1, sa, &pa, cut).unwrap_err().to_string();
    assert!(e.contains("not held"), "{e}");
    assert_eq!((rank.free_pages(), rank.held_snapshots()), (baseline, 0), "pages or snapshot slots leaked");
    println!(
        "LOOP_PFX_eviction cut {cut} restores 3 after_reuse after_eviction after_refill identical pages_returned {baseline}"
    );
}

/// The candidates of row `r` of a multi-row window, as a one-row result.
fn row_of(c: &Candidates, r: usize) -> Candidates {
    let n = c.count;
    Candidates { rows: 1, count: n, ids: c.ids[r * n..(r + 1) * n].to_vec(), vals: c.vals[r * n..(r + 1) * n].to_vec() }
}

#[test]
fn prefix_restore_beside_decoding_streams() {
    let Some(mut rank) = open(2) else { return };
    let (a, b, c) = (tokens(21, 900), tokens(22, 1400), tokens(23, 600));
    let steps = 12usize;
    // solo runs
    let solo = |rank: &mut Inkling2LoopRank, toks: &[u32]| -> (Candidates, Vec<Candidates>) {
        let first = prefill(rank, 0, toks, 0, toks.len(), 700, true).unwrap();
        let t = greedy(rank, 0, &first, toks.len(), steps);
        rank.end_slot(0);
        (first, t)
    };
    let ((fa, solo_a), (fb, solo_b), (fc, solo_c)) = (solo(&mut rank, &a), solo(&mut rank, &b), solo(&mut rank, &c));
    // the donor leaves B's first 1,100 tokens
    prefill(&mut rank, 3, &b, 0, 1100, 700, false);
    let (snap, pages) = rank.take_snapshot(3, 1100).unwrap().unwrap();
    rank.end_slot(3);
    // the interleaving: stream A decodes while B is restored and prefilled in 100-row chunks and C is prefilled cold in 150-row chunks
    let ca = prefill(&mut rank, 0, &a, 0, a.len(), 700, true).unwrap();
    assert_cands("A's prefill", &ca, &fa);
    let (mut ta, mut next_a) = (Vec::new(), ca.ids[0] as u32);
    let mut pos_a = a.len();
    let step_a = |rank: &mut Inkling2LoopRank, ta: &mut Vec<Candidates>, next: &mut u32, pos: &mut usize| {
        let x = decode(rank, 0, *next, *pos);
        *next = x.ids[0] as u32;
        *pos += 1;
        ta.push(x);
    };
    step_a(&mut rank, &mut ta, &mut next_a, &mut pos_a);
    rank.restore_prefix(1, snap, &pages, 1100).unwrap();
    step_a(&mut rank, &mut ta, &mut next_a, &mut pos_a);
    rank.begin_slot(2).unwrap();
    let (mut at_b, mut at_c) = (1100usize, 0usize);
    let (mut cb, mut cc) = (None, None);
    while at_b < b.len() || at_c < c.len() {
        if at_b < b.len() {
            let end = (at_b + 100).min(b.len());
            cb = rank.prefill_chunk(&batch(1, &b[at_b..end], at_b), (end == b.len()).then_some(end - at_b - 1)).unwrap();
            at_b = end;
            step_a(&mut rank, &mut ta, &mut next_a, &mut pos_a);
        }
        if at_c < c.len() {
            let end = (at_c + 150).min(c.len());
            cc = rank.prefill_chunk(&batch(2, &c[at_c..end], at_c), (end == c.len()).then_some(end - at_c - 1)).unwrap();
            at_c = end;
        }
    }
    let (cb, cc) = (cb.unwrap(), cc.unwrap());
    assert_cands("B's prefill after the restore, beside A's decode", &cb, &fb);
    assert_cands("C's prefill beside A's decode", &cc, &fc);
    // the three streams decode in one window each step
    let (mut tb, mut tc) = (Vec::new(), Vec::new());
    let (mut next_b, mut next_c) = (cb.ids[0] as u32, cc.ids[0] as u32);
    let (mut pos_b, mut pos_c) = (b.len(), c.len());
    while tb.len() < steps {
        let rows = [
            RowRequest { slot: 0, tokens: vec![next_a], first_position: pos_a as u64 },
            RowRequest { slot: 1, tokens: vec![next_b], first_position: pos_b as u64 },
            RowRequest { slot: 2, tokens: vec![next_c], first_position: pos_c as u64 },
        ];
        let w = rank.window_candidates(&RowBatch::from_requests(&rows), 64).unwrap();
        for s in 0..3 {
            rank.commit(s, 1);
        }
        let (xa, xb, xc) = (row_of(&w, 0), row_of(&w, 1), row_of(&w, 2));
        (next_a, next_b, next_c) = (xa.ids[0] as u32, xb.ids[0] as u32, xc.ids[0] as u32);
        ta.push(xa);
        tb.push(xb);
        tc.push(xc);
        (pos_a, pos_b, pos_c) = (pos_a + 1, pos_b + 1, pos_c + 1);
    }
    rank.flush().unwrap();
    // stream A took 2 + ceil(300 / 100) single steps before the windows
    let solo_steps = ta.len().min(solo_a.len());
    // A's steps were taken a different number of times than the solo run's: compare the prefix both have
    for i in 0..solo_steps {
        assert_cands(&format!("stream A, step {i}"), &ta[i], &solo_a[i]);
    }
    for i in 0..steps {
        assert_cands(&format!("stream B (restored), step {i}"), &tb[i], &solo_b[i]);
        assert_cands(&format!("stream C, step {i}"), &tc[i], &solo_c[i]);
    }
    for s in 0..3 {
        rank.end_slot(s);
    }
    rank.release_prefix(snap, &pages);
    println!(
        "LOOP_PFX_concurrent streams 3 a_steps {} b_steps {steps} c_steps {steps} a_sha {} b_sha {} c_sha {} identical",
        ta.len(),
        cands_sha(&ta[..solo_steps]),
        cands_sha(&tb),
        cands_sha(&tc)
    );
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

#[test]
fn prefix_snapshot_costs() {
    let Some(mut rank) = open(1) else { return };
    println!("LOOP_PFX_clock see the record's meta (the GPU clock is locked by the controller)");
    for len in [300usize, 1500, 4096, 12_000] {
        let toks = tokens(300 + len as u64, len);
        prefill(&mut rank, 0, &toks, 0, len, 2048, false);
        let (mut snap_ms, mut rest_ms) = (Vec::new(), Vec::new());
        for run in 0..6 {
            let t = Instant::now();
            let (snap, pages) = rank.take_snapshot(0, len).unwrap().unwrap();
            rank.flush().unwrap();
            let s = t.elapsed().as_secs_f64() * 1e3;
            let t = Instant::now();
            rank.restore_prefix(1, snap, &pages, len).unwrap();
            rank.flush().unwrap();
            let r = t.elapsed().as_secs_f64() * 1e3;
            rank.end_slot(1);
            rank.release_prefix(snap, &pages);
            if run > 0 {
                (snap_ms.push(s), rest_ms.push(r));
            }
        }
        println!(
            "LOOP_PFX_cost len {len} snapshot_ms_median {:.3} restore_ms_median {:.3} runs 5 (one warm-up discarded) bytes {}",
            median(snap_ms),
            median(rest_ms),
            rank.snapshot_bytes()
        );
        rank.end_slot(0);
    }
}

/// A 1,800-token prompt with two images (rows 300..364 and 1,200..1,300) and the placeholders in its ids.
fn image_prompt(seed: u64, a: u64, b: u64) -> (Vec<u32>, Vec<Img>) {
    let imgs = vec![Img { start: 300, f: feats(a, (8, 8)) }, Img { start: 1200, f: feats(b, (10, 10)) }];
    (with_placeholders(&tokens(seed, 1800), &imgs), imgs)
}

#[test]
fn prefix_images_exact() {
    let Some(mut rank) = open(2) else { return };
    let (toks, imgs) = image_prompt(70, 1, 2);
    // cuts before the first image (250), right after it (364), between the two (700), at the second image's start (1,200: the planner's
    // cut for a cut inside it) and after it (1,300); the grids differ between the runs, and the resumed grid starts at the cut, so the
    // second image meets the resumed chunks at other rows (cut 700, chunks of 129: rows 1,158..1,287 hold 42 of its rows, then 58)
    for (cut, cold, resumed) in
        [(250usize, 700usize, 129usize), (364, 129, 300), (700, 2048, 129), (1200, 300, 700), (1300, 700, 7)]
    {
        let (cand, state, trace) = scenario_img(&mut rank, &toks, &imgs, cut, 1800, cold, resumed);
        println!("LOOP_PFX_image_cut {cut} images 2 cold_chunk {cold} resumed_chunk {resumed} last_row_sha {cand} state_sha {state} decode_sha {trace} identical");
    }
    let g = rank.graph_stats();
    println!(
        "LOOP_PFX_graphs captures {} replays {} eager_windows {} capture_failures {}",
        g.captures, g.replays, g.eager_windows, g.capture_failures
    );
}

#[test]
fn prefix_images_another_image_changes_the_reply() {
    let Some(mut rank) = open(2) else { return };
    // the same text under image A and under image B: different replies (the features are not ignored), and a restore from the snapshot
    // taken after image A, continued with image B in the image list (the span is before the restored length: not spliced), gives A's reply
    let (toks, ia) = image_prompt(71, 1, 2);
    let ib = vec![Img { start: 300, f: feats(5, (8, 8)) }, ia[1].clone()];
    let cut = 700;
    prefill_img(&mut rank, 0, &toks, &ia, 0, cut, 700, false);
    let (snap, pages) = rank.take_snapshot(0, cut).unwrap().unwrap();
    let cand_a = prefill_img(&mut rank, 0, &toks, &ia, cut, 1800, 700, true).unwrap();
    rank.end_slot(0);
    let cand_b = prefill_img(&mut rank, 0, &toks, &ib, 0, 1800, 700, true).unwrap();
    rank.end_slot(0);
    assert!(cand_a != cand_b, "another image under the same text left the reply unchanged: the image tests prove nothing");
    rank.restore_prefix(1, snap, &pages, cut).unwrap();
    let restored = prefill_img(&mut rank, 1, &toks, &ib, cut, 1800, 129, true).unwrap();
    assert_cands("restored from A's snapshot, B in the list", &restored, &cand_a);
    assert!(restored != cand_b);
    rank.end_slot(1);
    rank.release_prefix(snap, &pages);
    println!(
        "LOOP_PFX_image_negative cut {cut} a_sha {} b_sha {} restored_equals_a identical_not_b",
        cands_sha(&[cand_a]),
        cands_sha(&[cand_b])
    );
}
