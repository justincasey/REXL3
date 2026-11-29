//! The copy hybrid (`Engine::with_copy_hybrid`) chooses, per round and stream, between the block drafter's draft and a copy of the stream's own
//! text. A draft changes the acceptance of a round and its cost, never a byte of a reply: every mix of the two sources must give the replies
//! of the serial path, with a stop token or a length limit landing anywhere in a copy draft, and the choice must follow the cost.
//!
//! The mock model continues the latest earlier occurrence of the last bigram (`mock_logits`), so a prompt with a repeated phrase gives the
//! copy drafter long matches that are right, and the block drafter (right 75 % of the time, wrong by a hash of the position) is the weaker
//! source there, as the real drafter is in repeated text.

use gb_engine::mock::{mock_logits, Fault, MockBackend};
use gb_engine::{
    Backend, BackendError, BudgetPolicy, ChainedRound, CopyHybrid, Drafter, Engine, EngineConfig, ImageSpan, PrefillStep, Proposal,
    ProposeRequest, Request, RowOutput, RowRequest,
};
use gb_sampling::{top_candidates, Sampling};
use gb_sched::{Admission, CostModel, DraftCost, ModelMemory, RoundCost, StepCost};
use std::cell::RefCell;
use std::rc::Rc;

const VOCAB: usize = 512;
const SLOTS: usize = 8;

fn admission() -> Admission {
    let mm = ModelMemory {
        weights_bytes: 1 << 30,
        kv_bytes_per_token: 65536,
        state_bytes_per_slot: 150 << 20,
        activation_reserve: 1 << 30,
    };
    Admission::new(64 << 30, 6 << 30, mm, SLOTS).unwrap()
}

fn verify_table() -> CostModel {
    CostModel::from_table(vec![(1, 19.0), (8, 41.0), (16, 60.0), (32, 92.0), (64, 150.0)])
}

fn round_cost(draft_ms: f64) -> RoundCost {
    RoundCost {
        verify: StepCost::rows_only(verify_table()),
        tree_verify: None,
        draft: (draft_ms > 0.0).then(|| DraftCost::new(vec![(1, draft_ms), (4, draft_ms * 1.3)], vec![(1, 0.01), (64, 0.01)], 0.0)),
        kv_ms_per_token: 0.0,
        kv_pass_ms_per_token: 0.0,
        fixed_ms: 0.0,
    }
}

/// What every round asked of the backend: per request its window length and whether the block drafter was asked (a chained round) for it.
type Log = Rc<RefCell<Vec<(Vec<usize>, Vec<usize>)>>>;

/// The mock with a native block drafter and (when `chain`) a `chained_round` made of its own two calls, which runs the window of a stream
/// that is not asked with the drafts the host holds for it, as the Mini's does.
struct Backend2 {
    inner: MockBackend,
    chain: bool,
    fed: Vec<Vec<u32>>,
    window: Vec<Vec<u32>>,
    log: Log,
}

impl Backend for Backend2 {
    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }
    fn prefill(&mut self, slot: usize, start: u64, tokens: &[u32], candidates: usize) -> RowOutput {
        self.inner.prefill(slot, start, tokens, candidates)
    }
    fn prefill_slice(&mut self, slot: usize, prompt: &[u32], images: &[ImageSpan], done: usize, candidates: usize) -> PrefillStep {
        self.fed[slot] = prompt.to_vec();
        self.inner.prefill_slice(slot, prompt, images, done, candidates)
    }
    fn step(&mut self, reqs: &[RowRequest], candidates: usize) -> Vec<Vec<RowOutput>> {
        for r in reqs {
            self.window[r.slot] = r.tokens.clone();
        }
        self.log.borrow_mut().push((reqs.iter().map(|r| r.tokens.len()).collect(), Vec::new()));
        self.inner.step(reqs, candidates)
    }
    fn commit(&mut self, slot: usize, keep: usize) {
        let w = self.window[slot][..keep].to_vec();
        self.fed[slot].extend(w);
        self.inner.commit(slot, keep)
    }
    fn release(&mut self, slot: usize) {
        self.inner.release(slot)
    }
    fn take_error(&mut self) -> Option<BackendError> {
        self.inner.take_error()
    }
    fn propose_batch_scored(&mut self, reqs: &[ProposeRequest]) -> Vec<Option<Proposal>> {
        reqs.iter()
            .map(|r| {
                let mut ctx = self.fed[r.slot].clone();
                ctx.push(*r.tokens.last().unwrap());
                Some(Proposal { tokens: draft(&ctx, r.max), ..Default::default() })
            })
            .collect()
    }
    fn chained_round(&mut self, reqs: &[RowRequest], draft_max: &[usize], candidates: usize, greedy: &[bool]) -> Option<ChainedRound> {
        if !self.chain {
            return None;
        }
        let (mut drafts, mut ext) = (Vec::new(), Vec::new());
        for (r, &k) in reqs.iter().zip(draft_max) {
            // a stream that is asked carries only its anchor; one that is not carries whatever the host drafted
            assert!(k == 0 || r.tokens.len() == 1, "an asked stream carries only its anchor");
            let mut ctx = self.fed[r.slot].clone();
            ctx.push(r.tokens[0]);
            let d = draft(&ctx, k);
            let mut tokens = r.tokens.clone();
            tokens.extend_from_slice(&d);
            ext.push(RowRequest { slot: r.slot, tokens, first_position: r.first_position });
            drafts.push(d);
        }
        for r in &ext {
            self.window[r.slot] = r.tokens.clone();
        }
        self.log.borrow_mut().push((ext.iter().map(|r| r.tokens.len()).collect(), draft_max.to_vec()));
        let rows = self.inner.step_verified(&ext, candidates, greedy);
        Some(ChainedRound { drafts, rows })
    }
}

/// The block drafter's picks: the model's own greedy continuation, wrong (shifted) when a hash of the position says so.
fn draft(ctx: &[u32], max: usize) -> Vec<u32> {
    let mut ctx = ctx.to_vec();
    let mut tokens = Vec::new();
    for _ in 0..max {
        let truth = top_candidates(&mock_logits(&ctx, VOCAB), 1).0[0];
        let h = (ctx.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (*ctx.last().unwrap() as u64).wrapping_mul(0xD1B5_4A32);
        let t = if (h >> 33) % 100 < 25 { (truth + 1) % VOCAB as u32 } else { truth };
        tokens.push(t);
        ctx.push(t);
    }
    tokens
}

struct Setup {
    hybrid: Option<CopyHybrid>,
    chain: bool,
    drafting: bool,
    /// The block drafter's cost in a round (ms): a cheap one is never worth skipping.
    draft_ms: f64,
}

fn engine(s: &Setup) -> (Engine<Backend2>, Log) {
    let log: Log = Rc::new(RefCell::new(Vec::new()));
    let backend = Backend2 {
        inner: MockBackend::new(VOCAB, SLOTS, Fault::None),
        chain: s.chain,
        fed: vec![Vec::new(); SLOTS],
        window: vec![Vec::new(); SLOTS],
        log: log.clone(),
    };
    let e = Engine::new(
        backend,
        admission(),
        EngineConfig { max_rows: 64, max_drafts: 7, cost: verify_table(), drafting: s.drafting },
        Box::new(|| Box::new(gb_engine::NoDrafts) as Box<dyn Drafter>),
    )
    .with_budget(BudgetPolicy::Plan, round_cost(s.draft_ms))
    .with_learning(false);
    (if let Some(h) = s.hybrid { e.with_copy_hybrid(h) } else { e }, log)
}

/// A prompt that holds a phrase twice and ends in its start, so the model's copy behaviour (and the copy drafter) continue it.
fn prompt(i: usize) -> Vec<u32> {
    let phrase: Vec<u32> = (0..14).map(|j| ((i * 53 + j * 29) % 400) as u32 + 2).collect();
    let mut p = vec![7 + i as u32, 11];
    p.extend(&phrase);
    p.extend([3, 5, 8]);
    p.extend(&phrase);
    p.extend([3, 5, 8]);
    p.extend(&phrase[..6]);
    p
}

fn request(i: usize, max_new: usize, stop: Vec<u32>, temperature: f64) -> Request {
    Request {
        prompt: prompt(i),
        sampling: Sampling { seed: 7 + i as u64, temperature, top_k: 20, top_p: 0.95, min_p: 0.0 },
        max_new,
        stop,
        draft: true,
        images: vec![],
        cache: true,
    }
}

type Reply = (Vec<u32>, bool);

fn run(s: &Setup, streams: usize, max_new: usize, stop: &[Vec<u32>], temperature: f64) -> (Vec<Reply>, Log, [gb_spec::stats::PositionStats; 2]) {
    let (mut e, log) = engine(s);
    for i in 0..streams {
        e.submit(request(i, max_new + 11 * i, stop.get(i).cloned().unwrap_or_default(), temperature)).unwrap();
    }
    e.run().unwrap();
    let stats = e.spec_stats().copy.clone();
    let mut outs = e.take_outputs();
    outs.sort_by_key(|o| o.id);
    (outs.into_iter().map(|o| (o.tokens, o.stopped)).collect(), log, stats)
}

const ON: Option<CopyHybrid> = Some(CopyHybrid { min_match: 4 });

fn serial() -> Setup {
    Setup { hybrid: None, chain: false, drafting: false, draft_ms: 6.4 }
}

#[test]
fn every_mix_of_copy_and_block_drafts_gives_the_serial_replies() {
    for streams in [1, 3, 5] {
        let (want, _, _) = run(&serial(), streams, 150, &[], 0.0);
        for chain in [true, false] {
            for draft_ms in [0.5, 6.4, 40.0] {
                let s = Setup { hybrid: ON, chain, drafting: true, draft_ms };
                let (got, _, stats) = run(&s, streams, 150, &[], 0.0);
                assert_eq!(got, want, "{streams} streams, chain {chain}, block draft {draft_ms} ms");
                if draft_ms >= 6.4 {
                    assert!(stats[0].rounds > 0 && stats[0].accepted.iter().sum::<u64>() > 0, "the copy drafted ({streams} streams, chain {chain}): {stats:?}");
                }
            }
        }
    }
}

#[test]
fn sampled_streams_give_the_replies_of_the_same_run_without_the_hybrid() {
    for streams in [1, 3] {
        let plain = Setup { hybrid: None, chain: true, drafting: true, draft_ms: 6.4 };
        let hybrid = Setup { hybrid: ON, chain: true, drafting: true, draft_ms: 6.4 };
        let (want, _, _) = run(&serial(), streams, 120, &[], 0.7);
        assert_eq!(run(&plain, streams, 120, &[], 0.7).0, want);
        assert_eq!(run(&hybrid, streams, 120, &[], 0.7).0, want, "{streams} sampled streams");
    }
}

#[test]
fn a_stop_token_anywhere_in_a_copy_draft_ends_the_reply_where_the_serial_path_does() {
    let (full, _, _) = run(&serial(), 1, 150, &[], 0.0);
    let s = Setup { hybrid: ON, chain: true, drafting: true, draft_ms: 6.4 };
    let mut tried = 0;
    for at in 3..80 {
        let stop = full[0].0[at];
        if full[0].0[..at].contains(&stop) {
            continue;
        }
        let (want, _, _) = run(&serial(), 1, 150, &[vec![stop]], 0.0);
        let (got, _, _) = run(&s, 1, 150, &[vec![stop]], 0.0);
        assert_eq!(got, want, "stop token {stop} at index {at}");
        assert!(got[0].1, "the stop token ended the reply at index {at}");
        tried += 1;
    }
    assert!(tried > 8, "{tried} stop positions");
}

#[test]
fn the_length_limit_lands_inside_a_copy_draft_at_every_offset() {
    let s = Setup { hybrid: ON, chain: true, drafting: true, draft_ms: 6.4 };
    for max_new in 1..40 {
        let (want, _, _) = run(&serial(), 1, max_new, &[], 0.0);
        let (got, _, _) = run(&s, 1, max_new, &[], 0.0);
        assert_eq!(got, want, "max_new {max_new}");
        assert_eq!(got[0].0.len(), max_new);
    }
}

#[test]
fn a_round_whose_every_draft_is_a_copy_is_not_chained_and_a_cheap_block_draft_keeps_the_block() {
    // a block drafter that costs 40 ms a round is dearer than the window it feeds: the copy draft wins every round it exists
    let dear = Setup { hybrid: ON, chain: true, drafting: true, draft_ms: 40.0 };
    let (_, log, stats) = run(&dear, 1, 150, &[], 0.0);
    let copied = log.borrow().iter().filter(|(rows, asked)| rows[0] > 1 && asked.iter().all(|&k| k == 0)).count();
    assert!(copied > 0 && stats[0].rounds as usize >= copied, "{copied} unchained copy rounds, {stats:?}");
    // a block drafter that is nearly free is as good a source as any and the copy draft must beat it by its own acceptance: the replies are the
    // same bytes either way, the counters say which source ran
    let cheap = Setup { hybrid: ON, chain: true, drafting: true, draft_ms: 0.01 };
    let (_, _, cheap_stats) = run(&cheap, 1, 150, &[], 0.0);
    assert!(cheap_stats[0].rounds <= stats[0].rounds, "copy rounds: {} with a cheap block, {} with a dear one", cheap_stats[0].rounds, stats[0].rounds);
}

#[test]
fn a_hybrid_without_a_block_drafter_round_cost_never_changes_a_reply() {
    // the plan without a draft cost (the copy drafter's own cost model): the choice degenerates to the likelier draft
    let mut s = Setup { hybrid: ON, chain: false, drafting: true, draft_ms: 0.0 };
    let (want, _, _) = run(&serial(), 2, 100, &[], 0.0);
    s.draft_ms = 0.0;
    assert_eq!(run(&s, 2, 100, &[], 0.0).0, want);
}
