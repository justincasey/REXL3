//! Drafting through the backend and the real engine on a toy rank (host only): the engine's draft round (`propose_batch_scored` ->
//! `step_verified` -> accept -> `commit`) drives [`Inkling2LoopBackend`] over a rank whose language model is `next = f(previous)`, so a
//! drafted reply must be the serial reply token for token whatever the drafter got right, and the rank's call log says what each round
//! asked of it. A drafter only proposes: every committed token is the toy model's own greedy choice.
//!
//! The rank's drafter is scripted per slot: the `k`th entry of a slot's script is how many leading tokens of the next block are right
//! (the rest are wrong), consumed once per block asked of that slot. [`plan`] predicts the rank's whole call log for one stream from the
//! script, so the engine's rounds are checked against arithmetic that does not share its code.

use super::*;
use gb_engine::{Engine, EngineConfig, FinishReason, NoDrafts, Output, Request};
use gb_sampling::Sampling;
use gb_sched::{Admission, CostModel, ModelMemory};
use std::cell::RefCell;
use std::collections::VecDeque;
use std::rc::Rc;

const VOCAB: usize = 128;
const SLOTS: usize = 4;
const BLOCK: usize = 7;
const ROWS: usize = 32;

/// The toy language model: the greedy token after `t`. A permutation of `0..97` (7 is a unit mod 97), so no token is a dead end.
fn f(t: u32) -> u32 {
    (t * 7 + 3) % 97
}

/// The serial reply of the toy model after a prompt that ends in `last`: `n` tokens.
fn serial(last: u32, n: usize) -> Vec<u32> {
    let mut out = Vec::with_capacity(n);
    let mut t = last;
    for _ in 0..n {
        t = f(t);
        out.push(t);
    }
    out
}

/// What the rank was asked, in order.
#[derive(Clone, Debug, PartialEq)]
enum Ev {
    Begin(usize),
    End(usize),
    /// `(slot, rows)` of each stream of one window.
    Window(Vec<(usize, usize)>),
    Commit(usize, usize),
    /// `(slot, anchor, position)` of each ask of one call.
    Propose(Vec<(usize, u32, usize)>),
}

#[derive(Default)]
struct State {
    drafter: bool,
    /// `Some(fatal)`: the next `propose` fails with an error of that kind.
    fail: Option<bool>,
    /// Blocks `propose` returns as they are (instead of the scripted ones).
    blocks: Option<Vec<Option<Vec<u32>>>>,
    script: BTreeMap<usize, VecDeque<usize>>,
    len: [usize; SLOTS],
    window: [Option<usize>; SLOTS],
    log: Vec<Ev>,
}

#[derive(Clone)]
struct MockRank(Rc<RefCell<State>>);

fn candidates_after(rows: impl Iterator<Item = u32>) -> Candidates {
    let (mut ids, mut vals, mut n) = (Vec::new(), Vec::new(), 0);
    for t in rows {
        let top = f(t);
        for i in 0..64u32 {
            ids.push(((top + i) % VOCAB as u32) as i32);
            vals.push(100.0 - i as f32);
        }
        n += 1;
    }
    Candidates { rows: n, count: 64, ids, vals }
}

impl LoopRank for MockRank {
    fn vocab_size(&self) -> usize {
        VOCAB
    }
    fn begin_slot(&mut self, slot: usize) -> Result<(), ModelError> {
        let mut s = self.0.borrow_mut();
        s.len[slot] = 0;
        s.window[slot] = None;
        s.log.push(Ev::Begin(slot));
        Ok(())
    }
    fn end_slot(&mut self, slot: usize) {
        self.0.borrow_mut().log.push(Ev::End(slot));
    }
    fn enable_snapshots(&mut self, _: usize) -> Result<u64, ModelError> {
        Ok(0)
    }
    fn free_snapshots(&self) -> usize {
        0
    }
    fn take_snapshot(&mut self, _: usize, _: usize) -> Result<Option<(u32, Vec<u32>)>, ModelError> {
        Ok(None)
    }
    fn restore_prefix(&mut self, _: usize, _: u32, _: &[u32], _: usize) -> Result<(), ModelError> {
        Err(ModelError::Request("no prefix cache in the toy rank".into()))
    }
    fn release_prefix(&mut self, _: u32, _: &[u32]) {}
    fn prefill_chunk(&mut self, b: &RowBatch, want: Option<usize>) -> Result<Option<Candidates>, ModelError> {
        let mut s = self.0.borrow_mut();
        let slot = b.row_slot[0] as usize;
        if b.positions[0] as usize != s.len[slot] {
            return Err(ModelError::Request(format!("slot {slot}: rows start at {}, it holds {}", b.positions[0], s.len[slot])));
        }
        s.len[slot] += b.rows;
        Ok(want.map(|r| candidates_after(std::iter::once(b.ids[r] as u32))))
    }
    fn prefill_chunk_mm(&mut self, _: &RowBatch, _: Option<usize>, _: &[LoopSplice]) -> Result<Option<Candidates>, ModelError> {
        Err(ModelError::Request("no images in the toy rank".into()))
    }
    fn window_candidates(&mut self, b: &RowBatch, _: usize) -> Result<Candidates, ModelError> {
        let mut s = self.0.borrow_mut();
        let mut seqs = Vec::new();
        for i in 0..b.n_seq() {
            let slot = b.seq_slot[i] as usize;
            for (j, r) in b.seq_rows(i).enumerate() {
                if b.positions[r] as usize != s.len[slot] + j {
                    return Err(ModelError::Request(format!("slot {slot}: window row {j} at {}, it holds {}", b.positions[r], s.len[slot])));
                }
            }
            s.window[slot] = Some(b.seq_rows(i).len());
            seqs.push((slot, b.seq_rows(i).len()));
        }
        s.log.push(Ev::Window(seqs));
        Ok(candidates_after(b.ids.iter().map(|&t| t as u32)))
    }
    fn commit(&mut self, slot: usize, keep: usize) {
        let mut s = self.0.borrow_mut();
        let rows = s.window[slot].take().expect("a window to commit");
        assert!(keep >= 1 && keep <= rows, "commit of {keep} of {rows} rows");
        s.len[slot] += keep;
        s.log.push(Ev::Commit(slot, keep));
    }
    fn flush(&mut self) -> Result<(), ModelError> {
        Ok(())
    }
    fn has_drafter(&self) -> bool {
        self.0.borrow().drafter
    }
    fn propose(&mut self, reqs: &[(usize, u32, usize)]) -> Result<Vec<Option<Vec<u32>>>, ModelError> {
        let mut s = self.0.borrow_mut();
        s.log.push(Ev::Propose(reqs.to_vec()));
        match s.fail {
            Some(true) => return Err(ModelError::StateLost("the drafter lost its state".into())),
            Some(false) => return Err(ModelError::Request("the drafter refused".into())),
            None => {}
        }
        if let Some(b) = s.blocks.clone() {
            return Ok(b);
        }
        let mut out = Vec::new();
        for &(slot, anchor, pos) in reqs {
            // the drafter's context ends at the anchor, which the rank has not fed yet
            assert_eq!(pos, s.len[slot], "slot {slot}: the anchor's position");
            let Some(k) = s.script.get_mut(&slot).map(|q| q.pop_front().unwrap_or(0)) else {
                out.push(None);
                continue;
            };
            let (mut block, mut t) = (Vec::new(), anchor);
            for i in 0..BLOCK {
                let right = f(t);
                t = if i < k { right } else { (right + 1) % 97 };
                block.push(t);
            }
            out.push(Some(block));
        }
        Ok(out)
    }
}

fn state(drafter: bool) -> Rc<RefCell<State>> {
    Rc::new(RefCell::new(State { drafter, ..Default::default() }))
}

fn greedy() -> Sampling {
    Sampling { seed: 7, temperature: 0.0, top_k: 20, top_p: 0.95, min_p: 0.0 }
}

fn backend(st: &Rc<RefCell<State>>) -> Inkling2LoopBackend<MockRank> {
    Inkling2LoopBackend::new(MockRank(st.clone()), 16, SLOTS, ROWS).unwrap()
}

fn proposes(st: &Rc<RefCell<State>>) -> usize {
    st.borrow().log.iter().filter(|e| matches!(e, Ev::Propose(_))).count()
}

#[test]
fn the_backend_forwards_each_anchor_in_one_call_and_cuts_each_block_to_its_max() {
    let st = state(true);
    let mut b = backend(&st);
    let s = greedy();
    let (t0, t1, t2) = ([5u32, 6, 7], [9u32], [1u32, 2, 3, 4, 5]);
    let reqs = [
        ProposeRequest { slot: 0, tokens: &t0, sampling: &s, max: 3 },
        ProposeRequest { slot: 2, tokens: &t1, sampling: &s, max: 7 },
        ProposeRequest { slot: 3, tokens: &t2, sampling: &s, max: 5 },
        ProposeRequest { slot: 1, tokens: &t0, sampling: &s, max: 20 },
    ];
    st.borrow_mut().blocks =
        Some(vec![Some(vec![11, 12, 13, 14, 15, 16, 17]), None, Some(vec![21, 22, 23, 24, 25, 26, 27]), Some(vec![31, 32, 33, 34, 35, 36, 37])]);
    let out = b.propose_batch_scored(&reqs);
    // one call; the anchor is the stream's last token, its position the index of that token
    assert_eq!(st.borrow().log, vec![Ev::Propose(vec![(0, 7, 2), (2, 9, 0), (3, 5, 4), (1, 7, 2)])]);
    assert_eq!(out.len(), 4);
    assert_eq!(out[0].as_ref().unwrap().tokens, vec![11, 12, 13]);
    assert!(out[1].is_none(), "a stream the rank could not serve gets no drafts");
    assert_eq!(out[2].as_ref().unwrap().tokens, vec![21, 22, 23, 24, 25]);
    assert_eq!(out[3].as_ref().unwrap().tokens, vec![31, 32, 33, 34, 35, 36, 37], "a max past the block leaves the block whole");
    assert!(b.take_error().is_none());
}

#[test]
fn a_rank_without_a_drafter_or_a_dead_backend_is_not_asked() {
    let st = state(false);
    let mut b = backend(&st);
    let s = greedy();
    let t = [5u32, 6];
    let reqs = [ProposeRequest { slot: 0, tokens: &t, sampling: &s, max: 7 }];
    assert_eq!(b.propose_batch_scored(&reqs), vec![None]);
    assert_eq!(proposes(&st), 0, "no drafter: no call");
    assert!(b.propose_batch_scored(&[]).is_empty());

    // a drafter that fails fatally kills the backend: later asks are answered without a call
    let st = state(true);
    st.borrow_mut().fail = Some(true);
    let mut b = backend(&st);
    assert_eq!(b.propose_batch_scored(&reqs), vec![None]);
    assert_eq!(proposes(&st), 1);
    st.borrow_mut().fail = None;
    st.borrow_mut().blocks = Some(vec![Some(vec![1; 7])]);
    assert_eq!(b.propose_batch_scored(&reqs), vec![None], "a dead backend drafts nothing");
    assert_eq!(proposes(&st), 1, "and does not ask the rank");
}

#[test]
fn a_rank_error_is_recorded_once_and_a_fatal_one_for_good() {
    let st = state(true);
    let mut b = backend(&st);
    let s = greedy();
    let (t0, t1) = ([5u32, 6], [8u32]);
    let reqs = [ProposeRequest { slot: 0, tokens: &t0, sampling: &s, max: 7 }, ProposeRequest { slot: 1, tokens: &t1, sampling: &s, max: 7 }];

    st.borrow_mut().fail = Some(false);
    assert_eq!(b.propose_batch_scored(&reqs), vec![None, None], "every stream goes on without drafts");
    let e = b.take_error().expect("the error is recorded");
    assert!(!e.fatal, "a refused ask is retryable: {}", e.message);
    assert!(e.message.contains("drafting") && e.message.contains("the drafter refused"), "{}", e.message);
    assert!(b.take_error().is_none(), "a retryable error is taken once");

    // the next round drafts again
    st.borrow_mut().fail = None;
    st.borrow_mut().blocks = Some(vec![Some(vec![1; 7]), Some(vec![2; 7])]);
    let out = b.propose_batch_scored(&reqs);
    assert!(out.iter().all(|o| o.is_some()));
    assert!(b.take_error().is_none());

    // a block count that does not match the asks is a retryable error too, with no drafts
    st.borrow_mut().blocks = Some(vec![Some(vec![1; 7])]);
    assert_eq!(b.propose_batch_scored(&reqs), vec![None, None]);
    assert!(!b.take_error().expect("recorded").fatal);

    st.borrow_mut().blocks = None;
    st.borrow_mut().fail = Some(true);
    assert_eq!(b.propose_batch_scored(&reqs), vec![None, None]);
    assert!(b.take_error().expect("recorded").fatal);
    let calls = proposes(&st);
    st.borrow_mut().fail = None;
    assert_eq!(b.propose_batch_scored(&reqs), vec![None, None]);
    assert_eq!(proposes(&st), calls, "a dead backend does not ask");
    assert!(b.take_error().expect("still fatal").fatal, "a fatal error stays");
    assert!(b.take_error().expect("still fatal").fatal);
}

// ---- the engine round ----

fn admission() -> Admission {
    let mm = ModelMemory {
        weights_bytes: 14 << 30,
        kv_bytes_per_token: 16_512,
        state_bytes_per_slot: 166 << 20,
        activation_reserve: 5 << 30,
    };
    Admission::new(100 << 30, 8 << 30, mm, SLOTS).unwrap()
}

fn engine(st: &Rc<RefCell<State>>, drafting: bool) -> Engine<Inkling2LoopBackend<MockRank>> {
    let cfg = EngineConfig { max_rows: ROWS, max_drafts: BLOCK, cost: CostModel::from_table(vec![(1, 1.0), (ROWS, 1.0)]), drafting };
    Engine::new(backend(st), admission(), cfg, Box::new(|| Box::new(NoDrafts)))
}

struct Job {
    prompt: Vec<u32>,
    max_new: usize,
    stop: Vec<u32>,
    script: Vec<usize>,
}

fn job(prompt: &[u32], max_new: usize, script: &[usize]) -> Job {
    Job { prompt: prompt.to_vec(), max_new, stop: vec![], script: script.to_vec() }
}

/// Runs `jobs` together (slot `i` for job `i`: the engine hands slots out in order); the outputs and the rank's log.
fn run(drafting: bool, jobs: &[Job]) -> (Vec<Output>, Vec<Ev>) {
    let st = state(drafting);
    let mut e = engine(&st, drafting);
    let ids: Vec<u64> = jobs
        .iter()
        .map(|j| {
            let req = Request {
                prompt: j.prompt.clone(),
                sampling: greedy(),
                max_new: j.max_new,
                stop: j.stop.clone(),
                draft: drafting,
                images: vec![],
                cache: false,
            };
            e.submit(req).unwrap()
        })
        .collect();
    let begun: Vec<usize> = st.borrow().log.iter().filter_map(|e| if let Ev::Begin(s) = e { Some(*s) } else { None }).collect();
    assert_eq!(begun, (0..jobs.len()).collect::<Vec<_>>(), "slots are handed out in submit order");
    for (i, j) in jobs.iter().enumerate() {
        st.borrow_mut().script.insert(i, j.script.iter().copied().collect());
    }
    e.run().unwrap();
    let outs = e.take_outputs();
    let outs = ids.iter().map(|id| outs.iter().find(|o| o.id == *id).expect("an output").clone()).collect();
    let log = st.borrow().log.clone();
    (outs, log)
}

/// One slot's share of the rank's log.
#[derive(Clone, Debug, PartialEq)]
enum Item {
    Begin,
    Propose { anchor: u32, pos: usize },
    Window(usize),
    Commit(usize),
    End,
}

fn project(log: &[Ev], slot: usize) -> Vec<Item> {
    let mut out = Vec::new();
    for e in log {
        match e {
            Ev::Begin(s) if *s == slot => out.push(Item::Begin),
            Ev::End(s) if *s == slot => out.push(Item::End),
            Ev::Commit(s, k) if *s == slot => out.push(Item::Commit(*k)),
            Ev::Window(w) => out.extend(w.iter().filter(|(s, _)| *s == slot).map(|&(_, r)| Item::Window(r))),
            Ev::Propose(p) => out.extend(p.iter().filter(|(s, ..)| *s == slot).map(|&(_, anchor, pos)| Item::Propose { anchor, pos })),
            _ => {}
        }
    }
    out
}

/// The rank's log of one stream and its reply, worked out from the toy model: a prompt of `prompt` (never 48, the model's fixed point),
/// at most `max_new` tokens, ending at generated index `stop_at` when given (the stop token is that token), `script` as above. Round
/// by round: `m = min(7, left - 1)` drafts are asked (none when `m == 0`), the first `min(k, m)` of them are right, so the window has
/// `1 + m` rows and `a = min(k, m)` drafts are accepted; the round ends the stream when it commits the last allowed token or the stop
/// token (then nothing is committed, the slot is ended), else commits `a + 1` rows.
fn plan(prompt: &[u32], max_new: usize, stop_at: Option<usize>, script: &[usize]) -> (Vec<Item>, Vec<u32>) {
    let seq = serial(*prompt.last().unwrap(), max_new);
    let mut items = vec![Item::Begin];
    let mut g = 1; // generated tokens so far: the first came from the prefill
    let mut script = script.iter().copied();
    let reply_len = loop {
        let left = max_new - g;
        let m = BLOCK.min(left.saturating_sub(1));
        let a = if m == 0 {
            0
        } else {
            items.push(Item::Propose { anchor: seq[g - 1], pos: prompt.len() + g - 1 });
            script.next().unwrap_or(0).min(m)
        };
        items.push(Item::Window(1 + m));
        if let Some(e) = stop_at.filter(|&e| e >= g && e <= g + a) {
            break e + 1;
        }
        if g + a + 1 >= max_new {
            break max_new;
        }
        items.push(Item::Commit(a + 1));
        g += a + 1;
    };
    items.push(Item::End);
    (items, seq[..reply_len].to_vec())
}

/// The first index at which `seq[e]` occurs, so a stop token is the stream's stop at `e` and not earlier.
fn first_at(seq: &[u32], e: usize) -> usize {
    seq.iter().position(|&t| t == seq[e]).unwrap()
}

/// The drafted run of `jobs` against the serial run of each, and every stream's rank log against its plan.
fn check(jobs: &[Job], stops: &[Option<usize>]) -> Vec<Vec<Item>> {
    let (drafted, log) = run(true, jobs);
    let mut projected = Vec::new();
    for (i, j) in jobs.iter().enumerate() {
        let (alone, solo_log) = run(false, std::slice::from_ref(j));
        assert_eq!(drafted[i].tokens, alone[0].tokens, "stream {i}: drafted == serial");
        assert_eq!((drafted[i].finish, drafted[i].stopped), (alone[0].finish, alone[0].stopped), "stream {i}: the same ending");
        assert!(!solo_log.iter().any(|e| matches!(e, Ev::Propose(_))), "the serial run asks no drafts");
        let (items, reply) = plan(&j.prompt, j.max_new, stops[i], &j.script);
        assert_eq!(drafted[i].tokens, reply, "stream {i}: the toy model's own reply");
        assert_eq!(project(&log, i), items, "stream {i}: what the rank was asked");
        projected.push(items);
    }
    projected
}

#[test]
fn a_fully_rejected_block_commits_one_row_and_the_reply_is_the_serial_one() {
    let j = job(&[5, 11, 2], 20, &[0; 12]);
    let items = check(std::slice::from_ref(&j), &[None]).remove(0);
    let windows: Vec<&Item> = items.iter().filter(|i| matches!(i, Item::Window(_))).collect();
    assert_eq!(windows[0], &Item::Window(8), "the anchor and 7 drafts");
    assert!(items.iter().all(|i| !matches!(i, Item::Commit(k) if *k != 1)), "every round commits only the bonus row: {items:?}");
    assert!(items.contains(&Item::Commit(1)));
}

#[test]
fn a_fully_accepted_block_commits_eight_rows_and_the_bonus_token_anchors_the_next_round() {
    let prompt = [5u32, 11, 2];
    let seq = serial(2, 40);
    let j = job(&prompt, 40, &[7, 7, 7, 7]);
    let items = check(std::slice::from_ref(&j), &[None]).remove(0);
    assert_eq!(
        &items[..7],
        &[
            Item::Begin,
            Item::Propose { anchor: seq[0], pos: 3 },
            Item::Window(8),
            Item::Commit(8),
            // seq[8] is the sample past the 7th draft (the bonus token)
            Item::Propose { anchor: seq[8], pos: 11 },
            Item::Window(8),
            Item::Commit(8),
        ],
    );
    assert!(matches!(items[7], Item::Propose { anchor, pos: 19 } if anchor == seq[16]));
}

#[test]
fn partial_acceptance_commits_what_the_target_kept() {
    for script in [&[3usize, 3, 3, 3, 3, 3][..], &[0, 3, 7, 1, 5, 7, 0, 2][..], &[7, 0, 7, 0, 7, 0][..], &[1; 30][..]] {
        let j = job(&[30, 61], 33, script);
        let items = check(std::slice::from_ref(&j), &[None]).remove(0);
        for (i, it) in items.iter().enumerate() {
            if let Item::Commit(k) = it {
                assert!(matches!(items[i - 1], Item::Window(r) if r >= *k), "{items:?}");
            }
        }
    }
}

#[test]
fn a_stop_token_inside_a_block_ends_the_reply_there_and_nothing_is_committed_after_it() {
    let seq = serial(2, 40);
    for e in [4usize, 7, 8, 9] {
        let e = first_at(&seq, e); // (the toy model's orbit is long: the first occurrence is e itself)
        let mut j = job(&[5, 11, 2], 40, &[7, 7, 7, 7]);
        j.stop = vec![seq[e]];
        let (drafted, log) = run(true, std::slice::from_ref(&j));
        let (alone, _) = run(false, std::slice::from_ref(&j));
        assert_eq!(drafted[0].tokens, seq[..=e].to_vec(), "the reply ends at the stop token (index {e})");
        assert_eq!(drafted[0].tokens, alone[0].tokens);
        assert_eq!((drafted[0].finish, drafted[0].stopped), (Some(FinishReason::Stop), true));
        assert_eq!(alone[0].finish, Some(FinishReason::Stop));
        // round 1 covers generated indices 1..=8: a stop there is a draft or the bonus sample, index 9 is round 2's first sample
        assert_eq!(drafted[0].stopped_in_draft, e <= 8);
        let items = project(&log, 0);
        assert_eq!(items, plan(&j.prompt, j.max_new, Some(e), &j.script).0, "stop at {e}");
        // the last window is not committed: the slot ends right after it
        assert!(matches!(items[items.len() - 2], Item::Window(_)) && items[items.len() - 1] == Item::End);
        assert_eq!(items.iter().filter(|i| **i == Item::End).count(), 1);
    }
}

#[test]
fn max_tokens_inside_a_block_stops_at_exactly_max_tokens() {
    for max_new in [2usize, 3, 4, 5, 8, 9, 10, 12, 16, 17] {
        for k in [0usize, 2, 7] {
            let j = job(&[5, 11, 2], max_new, &[k; 20]);
            let (drafted, _) = run(true, std::slice::from_ref(&j));
            assert_eq!(drafted[0].tokens.len(), max_new, "max_new {max_new}, k {k}");
            assert_eq!(drafted[0].finish, Some(FinishReason::Length));
            check(std::slice::from_ref(&j), &[None]);
        }
    }
    // the first round of max_new 5 has 4 tokens left, 3 of them drafts: the block of 7 is cut to what can still be committed
    let (_, log) = run(true, &[job(&[5, 11, 2], 5, &[7])]);
    assert!(log.contains(&Ev::Window(vec![(0, 4)])), "{log:?}");
}

#[test]
fn a_stream_without_drafts_runs_the_serial_window() {
    // slot 0 has no script: the rank answers None for it
    let st = state(true);
    let mut e = engine(&st, true);
    let req = Request {
        prompt: vec![5, 11, 2],
        sampling: greedy(),
        max_new: 10,
        stop: vec![],
        draft: true,
        images: vec![],
        cache: false,
    };
    let id = e.submit(req).unwrap();
    e.run().unwrap();
    let out = e.take_outputs().into_iter().find(|o| o.id == id).unwrap();
    assert_eq!(out.tokens, serial(2, 10));
    assert!(st.borrow().log.iter().all(|ev| !matches!(ev, Ev::Window(w) if w[0].1 != 1)), "one-row windows only");
    assert_eq!(st.borrow().log.iter().filter(|ev| matches!(ev, Ev::Commit(0, 1))).count(), 8);
}

#[test]
fn concurrent_streams_each_equal_their_solo_run_and_a_finished_one_frees_its_slot() {
    let jobs = [
        job(&[5, 11, 2], 30, &[7, 7, 3, 0, 7, 1, 7, 7]),
        job(&[40, 9], 25, &[0; 10]),
        job(&[77], 3, &[1]),                            // done in its first round
        job(&[13, 21, 34, 55], 31, &[2, 6, 7, 0, 4, 5, 7, 1, 3]),
    ];
    let items = check(&jobs, &[None, None, None, None]);
    let (_, log) = run(true, &jobs);

    // the first round drafts for all four in one call
    let first = log.iter().find_map(|e| if let Ev::Propose(p) = e { Some(p.clone()) } else { None }).unwrap();
    assert_eq!(first.iter().map(|p| p.0).collect::<Vec<_>>(), vec![0, 1, 2, 3]);
    let w = log.iter().find_map(|e| if let Ev::Window(w) = e { Some(w.clone()) } else { None }).unwrap();
    assert_eq!(w, vec![(0, 8), (1, 8), (2, 2), (3, 8)], "one window for every stream: 1 + drafts rows each");

    // slot 2 ended once, in the first round, while the others went on
    let ends = |s: usize| log.iter().filter(|e| **e == Ev::End(s)).count();
    assert_eq!((ends(0), ends(1), ends(2), ends(3)), (1, 1, 1, 1));
    let end2 = log.iter().position(|e| *e == Ev::End(2)).unwrap();
    let last_commit = log.iter().rposition(|e| matches!(e, Ev::Commit(s, _) if *s != 2)).unwrap();
    assert!(end2 < last_commit, "slot 2 is freed while the others still commit");
    assert!(items[2].iter().all(|i| !matches!(i, Item::Commit(_))), "a stream that ends in its first round commits nothing");
    assert!(!log.iter().skip(end2).any(|e| matches!(e, Ev::Window(w) if w.iter().any(|(s, _)| *s == 2))), "no window after its end");
}

#[test]
fn concurrent_streams_with_a_stop_token_and_a_length_end_each_keep_their_serial_ending() {
    let prompts: [&[u32]; 4] = [&[5, 11, 2], &[40, 9], &[77], &[13, 21, 34, 55]];
    let mut jobs: Vec<Job> = prompts.iter().map(|p| job(p, 24, &[7, 3, 0, 7, 5, 7])).collect();
    let seq = serial(9, 24);
    let e = first_at(&seq, 10);
    jobs[1].stop = vec![seq[e]];
    let stops = [None, Some(e), None, None];
    check(&jobs, &stops);
    let (drafted, _) = run(true, &jobs);
    assert_eq!(drafted[1].finish, Some(FinishReason::Stop));
    assert_eq!(drafted[1].tokens.len(), e + 1);
    assert_eq!(drafted[0].finish, Some(FinishReason::Length));
    assert_eq!(drafted[0].tokens.len(), 24);
}
