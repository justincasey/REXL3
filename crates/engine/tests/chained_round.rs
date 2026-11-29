//! A backend that answers `Backend::chained_round` (the draft and its window as one chain) must give the engine the same replies, the same
//! rounds and the same drafted/accepted counts as the same backend answering `None` (the engine's own propose-then-verify): the chain is
//! a change of schedule, never of bytes. The mock chains by running the two calls itself, so this pins the engine's side of the contract:
//! which rounds are offered to the chain (the `Plan` budget, one backend call), how the answer is checked and how the round continues from it.

use gb_engine::mock::{mock_logits, Fault, MockBackend};
use gb_engine::{
    Backend, BackendError, BudgetPolicy, ChainedRound, Drafter, Engine, EngineConfig, ImageSpan, PrefillStep, Proposal, ProposeRequest,
    Request, RowOutput, RowRequest,
};
use gb_sampling::{top_candidates, Sampling};
use gb_sched::{Admission, CostModel, DraftCost, ModelMemory, RoundCost, StepCost};
use std::cell::Cell;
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
    CostModel::from_table(vec![(1, 19.0), (8, 29.5), (16, 40.0), (32, 70.0), (48, 97.7), (64, 127.5)])
}

fn round_cost() -> RoundCost {
    RoundCost {
        verify: StepCost::rows_only(verify_table()),
        tree_verify: None,
        draft: Some(DraftCost::new(vec![(1, 2.0), (2, 2.5), (4, 3.0)], vec![(1, 0.1), (64, 0.1)], 0.0)),
        kv_ms_per_token: 0.0,
        kv_pass_ms_per_token: 0.0,
        fixed_ms: 0.0,
    }
}

/// The mock with a native drafter that is right 75% of the time, and (when `chain`) a `chained_round` made of its own two calls.
struct Chained {
    inner: MockBackend,
    chain: bool,
    /// Rounds the chain served.
    served: Rc<Cell<u32>>,
    /// Rounds the chain declined (a stream it could not draft for).
    declined: Rc<Cell<u32>>,
    /// Decline every round with a request in a slot of this parity (exercises the engine's fall back).
    decline_slot: Option<usize>,
    /// The tokens each slot has fed (its prompt and the committed window rows) and the window it ran last.
    fed: Vec<Vec<u32>>,
    window: Vec<Vec<u32>>,
}

impl Backend for Chained {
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
        if self.decline_slot.is_some_and(|s| reqs.iter().any(|r| r.slot % 2 == s)) {
            self.declined.set(self.declined.get() + 1);
            return None;
        }
        let mut drafts = Vec::new();
        let mut ext = Vec::new();
        for (r, &k) in reqs.iter().zip(draft_max) {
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
        let rows = self.inner.step_verified(&ext, candidates, greedy);
        self.served.set(self.served.get() + 1);
        Some(ChainedRound { drafts, rows })
    }
}

/// The drafter's picks: the model's own greedy continuation, wrong (shifted) when a hash of the position says so.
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

fn engine(chain: bool, decline_slot: Option<usize>) -> (Engine<Chained>, Rc<Cell<u32>>, Rc<Cell<u32>>) {
    let (served, declined) = (Rc::new(Cell::new(0)), Rc::new(Cell::new(0)));
    let backend = Chained {
        inner: MockBackend::new(VOCAB, SLOTS, Fault::None),
        chain,
        served: served.clone(),
        declined: declined.clone(),
        decline_slot,
        fed: vec![Vec::new(); SLOTS],
        window: vec![Vec::new(); SLOTS],
    };
    let e = Engine::new(
        backend,
        admission(),
        EngineConfig { max_rows: 64, max_drafts: 7, cost: verify_table(), drafting: true },
        Box::new(|| Box::new(gb_engine::NoDrafts) as Box<dyn Drafter>),
    )
    .with_budget(BudgetPolicy::Plan, round_cost())
    .with_learning(false);
    (e, served, declined)
}

fn request(i: usize, max_new: usize) -> Request {
    Request {
        prompt: (0..12).map(|j| ((i * 131 + j * 17) % 400) as u32 + 2).collect(),
        sampling: Sampling { seed: 7 + i as u64, temperature: 0.0, top_k: 20, top_p: 0.95, min_p: 0.0 },
        max_new,
        stop: vec![],
        draft: true,
        images: vec![],
        cache: true,
    }
}

type Reply = (Vec<u32>, u64, u64, u64);

fn run(chain: bool, decline_slot: Option<usize>, streams: usize) -> (Vec<Reply>, u32, u32) {
    let (mut e, served, declined) = engine(chain, decline_slot);
    for i in 0..streams {
        e.submit(request(i, 120 + 17 * i)).unwrap();
    }
    e.run().unwrap();
    let mut outs = e.take_outputs();
    outs.sort_by_key(|o| o.id);
    (outs.into_iter().map(|o| (o.tokens, o.rounds, o.drafted, o.accepted)).collect(), served.get(), declined.get())
}

#[test]
fn a_chained_round_gives_the_replies_rounds_and_counts_of_the_engines_own_path() {
    for streams in [1, 3] {
        let (plain, served, _) = run(false, None, streams);
        let (chained, served_chain, _) = run(true, None, streams);
        assert_eq!(served, 0);
        assert!(served_chain > 10, "the chain served {served_chain} rounds with {streams} streams");
        assert_eq!(plain, chained, "{streams} streams");
        assert!(plain.iter().all(|r| r.2 > 0 && r.3 > 0), "the runs drafted and accepted: {plain:?}");
    }
}

#[test]
fn a_backend_that_declines_a_round_falls_back_to_propose_then_verify_for_exactly_that_round() {
    let (plain, _, _) = run(false, None, 3);
    let (mixed, served, declined) = run(true, Some(0), 3);
    assert!(declined > 0, "declined {declined}, served {served}");
    assert_eq!(plain, mixed);
}
