//! The learnt class prior of the budget (`Engine::with_learning`) must not stay collapsed for ever. A round that drafts nothing
//! verifies nothing, so once prose has pushed the first position's acceptance under break-even every stream of that sampling mode
//! is given zero drafts and no class counter moves again: code traffic, which would draft well, never gets its speed-up back.

use gb_engine::mock::{mock_logits, Fault, MockBackend};
use gb_engine::{
    Backend, BudgetPolicy, Drafter, Engine, EngineConfig, ImageSpan, PrefillStep, Proposal, ProposeRequest, Request, RowOutput,
    RowRequest,
};
use gb_sampling::{top_candidates, Sampling};
use gb_sched::{Admission, CostModel, DraftCost, ModelMemory, RoundCost, StepCost};

const VOCAB: usize = 512;
const SLOTS: usize = 16;
/// A prompt that starts with this token is "prose": the drafter's picks land 8% of the time. Any other first token is "code": 97%.
const PROSE: u32 = 1;
const CODE: u32 = 300;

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
    CostModel::from_table(vec![(1, 66.0), (8, 69.1), (16, 72.3), (32, 80.7), (48, 97.7), (64, 127.5)])
}

fn round_cost() -> RoundCost {
    RoundCost {
        verify: StepCost::rows_only(verify_table()),
        tree_verify: None,
        draft: Some(DraftCost::new(
            vec![(1, 7.5), (2, 8.0), (4, 9.5), (6, 11.0)],
            vec![(1, 3.0), (7, 4.0), (16, 4.5), (32, 8.0), (48, 12.0), (64, 16.0)],
            0.5,
        )),
        kv_ms_per_token: 0.0003,
        kv_pass_ms_per_token: 0.0,
        fixed_ms: 0.0,
    }
}

/// The mock with a native drafter whose quality depends on the traffic class: its picks are wrong, scattered, 92% of the time for a prose
/// prompt and 3% of the time for a code one.
struct Traffic(MockBackend);

impl Backend for Traffic {
    fn vocab_size(&self) -> usize {
        self.0.vocab_size()
    }
    fn prefill(&mut self, slot: usize, start: u64, tokens: &[u32], candidates: usize) -> RowOutput {
        self.0.prefill(slot, start, tokens, candidates)
    }
    fn prefill_slice(
        &mut self,
        slot: usize,
        prompt: &[u32],
        images: &[ImageSpan],
        done: usize,
        candidates: usize,
    ) -> PrefillStep {
        self.0.prefill_slice(slot, prompt, images, done, candidates)
    }
    fn step(&mut self, reqs: &[RowRequest], candidates: usize) -> Vec<Vec<RowOutput>> {
        self.0.step(reqs, candidates)
    }
    fn commit(&mut self, slot: usize, keep: usize) {
        self.0.commit(slot, keep)
    }
    fn release(&mut self, slot: usize) {
        self.0.release(slot)
    }
    fn propose_batch_scored(&mut self, reqs: &[ProposeRequest]) -> Vec<Option<Proposal>> {
        reqs.iter()
            .map(|r| {
                let wrong_percent = if r.tokens[0] == PROSE { 92 } else { 3 };
                let mut ctx = r.tokens.to_vec();
                let mut tokens = Vec::new();
                for _ in 0..r.max {
                    let truth = top_candidates(&mock_logits(&ctx, VOCAB), 1).0[0];
                    let h = (ctx.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                        ^ (*ctx.last().unwrap() as u64).wrapping_mul(0xD1B5_4A32);
                    let t = if (h >> 33) % 100 < wrong_percent { (truth + 1) % VOCAB as u32 } else { truth };
                    tokens.push(t);
                    ctx.push(t);
                }
                Some(Proposal { tokens, ..Default::default() })
            })
            .collect()
    }
}

fn engine(policy: BudgetPolicy) -> Engine<Traffic> {
    Engine::new(
        Traffic(MockBackend::new(VOCAB, SLOTS, Fault::None)),
        admission(),
        EngineConfig { max_rows: 64, max_drafts: 7, cost: verify_table(), drafting: true },
        Box::new(|| Box::new(gb_engine::NoDrafts) as Box<dyn Drafter>),
    )
    .with_budget(policy, round_cost())
    .with_learning(true)
}

/// A greedy request of `class`; `i` varies the text so the requests are not copies of one another.
fn request(class: u32, i: usize) -> Request {
    Request {
        prompt: std::iter::once(class).chain((0..12).map(|j| ((i * 131 + j * 17) % 200) as u32 + 2)).collect(),
        sampling: Sampling { seed: 7 + i as u64, temperature: 0.0, top_k: 20, top_p: 0.95, min_p: 0.0 },
        max_new: 160,
        stop: vec![],
        draft: true,
        images: vec![],
        cache: true,
    }
}

/// Serve one request alone and report (rounds, drafted, accepted).
fn serve(e: &mut Engine<Traffic>, class: u32, i: usize) -> (u64, u64, u64) {
    e.submit(request(class, i)).unwrap();
    e.run().unwrap();
    let o = e.take_outputs().remove(0);
    (o.rounds, o.drafted, o.accepted)
}

/// Tokens per round of a batch of requests: 1 + accepted / rounds.
fn tokens_per_round(batch: &[(u64, u64, u64)]) -> f64 {
    let (rounds, accepted) = batch.iter().fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.2));
    1.0 + accepted as f64 / rounds as f64
}

#[test]
fn code_traffic_gets_its_drafts_back_after_prose_has_collapsed_the_class_prior() {
    for policy in [BudgetPolicy::Plan, BudgetPolicy::Margin, BudgetPolicy::Scored] {
        // the reference: what code gets on an engine that has only ever seen code
        let mut fresh = engine(policy);
        let code_only: Vec<_> = (0..40).map(|i| serve(&mut fresh, CODE, i)).collect();
        // prose first: 60 requests (9,600 rounds) of drafts that land 8% of the time
        let mut e = engine(policy);
        let prose: Vec<_> = (0..60).map(|i| serve(&mut e, PROSE, i)).collect();
        let rounds = |r: &[(u64, u64, u64)]| r.iter().map(|x| x.0).sum::<u64>();
        let drafted = |r: &[(u64, u64, u64)]| r.iter().map(|x| x.1).sum::<u64>();
        let (head, tail) = (&prose[..5], &prose[55..]);
        eprintln!(
            "{policy:?}: prose drafted/round: first 5 requests {:.3}, last 5 {:.3}",
            drafted(head) as f64 / rounds(head) as f64,
            drafted(tail) as f64 / rounds(tail) as f64
        );
        // the premise: prose has stopped being drafted (the fade costs a probe of a few drafts in a hundred rounds, about 0.04 drafts a round here, against 0 before it)
        assert!(drafted(tail) * 10 < rounds(tail), "{policy:?}: the class should be (nearly) closed to drafts by now: {tail:?}");
        let code: Vec<_> = (0..40).map(|i| serve(&mut e, CODE, i)).collect();
        eprintln!(
            "{policy:?}: code request tokens/round after prose: {:?}",
            code.iter().map(|r| format!("{:.1}", tokens_per_round(&[*r]))).collect::<Vec<_>>()
        );
        let (after, reference) = (tokens_per_round(&code), tokens_per_round(&code_only));
        let tail = tokens_per_round(&code[20..]);
        eprintln!("{policy:?}: code tokens/round: fresh {reference:.2}, after prose {after:.2}, last 20 {tail:.2}");
        assert!(
            tail > 0.9 * tokens_per_round(&code_only[20..]),
            "{policy:?}: code after prose gets {tail:.2} tokens/round in its second half, a fresh engine {:.2}",
            tokens_per_round(&code_only[20..])
        );
    }
}
