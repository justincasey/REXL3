//! The speculation arbiter of a Flash-Next server that drafts with a DFlash2 draft (`--draft`): per round and per stream, the draft's
//! depth, the copy drafter's proposal, or no drafts, chosen by `gb_spec::arbiter::Arbiter` from each stream's measured acceptance by depth
//! and what the round would cost (`--spec auto`). The draft call costs about the same whatever its depth (the block runs its 8 rows), and the
//! verify window grows by a measured 2.2 to 2.7 ms a row on this line (1 stream), so text that is hard to draft gets fewer verify rows and a
//! stream the draft does not help is not drafted. Drafts only decide how many rows a window carries, never which token is committed.
//!
//! The costs are this family's measured step grid (`engine::step_grid`: the verify step by streams AND rows, measured on the served pack) and
//! a draft call MEASURED on a GB10 (5.5 to 5.7 ms for 1 to 4 sequences of a full-head DFlash2 round), each rescaled by what the server
//! observes, as GLM's are.

use gb_sched::StepCost;
use gb_spec::arbiter::{Arbiter, ArbiterConfig, ArbiterCost, Ask, Choice};
use gb_spec::CopyDrafter;
use std::collections::BTreeMap;

/// The draft call by the sequences that draft in it (ms), MEASURED (`rexl3_round_phase_seconds_total{phase="draft"}` of a 1-stream decode
/// and of a 4-stream concurrency run on GB10, full head): 5.7 at one sequence, 5.7 to 6.0 at four. A batched call runs every sequence's
/// 8-row block through the same weights, so more sequences cost a little, not a multiple: the draft is sync-bound, not row-bound.
pub const DRAFT_MS: &[(usize, f64)] = &[(1, 5.5), (2, 5.6), (3, 5.7), (4, 5.8), (8, 6.0)];
/// The deepest draft (the block's rows past the anchor).
pub const MAX_DEPTH: usize = crate::draft::DRAFTS;

const SCALE_DECAY: f64 = 0.9;
const SCALE_RANGE: (f64, f64) = (0.7, 1.6);

/// What a Flash-Next round costs: the verify window by its streams and rows (the family's step grid) and the draft call, each times a
/// scale that tracks what was observed.
pub struct FnCost {
    verify: StepCost,
    draft: gb_sched::CostModel,
    pub verify_scale: f64,
    pub draft_scale: f64,
}

impl FnCost {
    pub fn new(step: StepCost) -> Self {
        Self { verify: step, draft: gb_sched::CostModel::from_table(DRAFT_MS.to_vec()), verify_scale: 1.0, draft_scale: 1.0 }
    }
    fn blend(scale: f64, ratio: f64) -> f64 {
        if !ratio.is_finite() || ratio <= 0.0 {
            return scale;
        }
        (scale * SCALE_DECAY + ratio * (1.0 - SCALE_DECAY)).clamp(SCALE_RANGE.0, SCALE_RANGE.1)
    }
    /// A window of `streams` sequences over `rows` rows took `ms`.
    pub fn observe_window(&mut self, streams: usize, rows: usize, ms: f64) {
        self.verify_scale = Self::blend(self.verify_scale, ms / self.verify.ms(rows, streams.max(1)));
    }
    /// A draft call for `streams` sequences took `ms`.
    pub fn observe_draft(&mut self, streams: usize, ms: f64) {
        self.draft_scale = Self::blend(self.draft_scale, ms / self.draft.ms(streams.max(1)));
    }
}

impl ArbiterCost for FnCost {
    fn verify_ms(&self, rows: usize) -> f64 {
        self.verify.ms(rows, 1) * self.verify_scale
    }
    /// The verify step of `streams` sequences over `rows` rows: the measured grid prices the per-sequence state, which one stream's rows
    /// cannot show (a 4-stream step of 4 rows costs a 1-stream step of 3, and a 4-stream step of 8 rows one of 5).
    fn verify_ms_of(&self, streams: usize, rows: usize) -> f64 {
        self.verify.ms(rows, streams.max(1)) * self.verify_scale
    }
    /// The draft runs its whole block whatever the depth, and absorbs the kept rows of the last window on the way (a few rows: free).
    fn mtp_ms(&self, streams: usize, _absorb_rows: usize, depth: usize) -> f64 {
        if streams == 0 || depth == 0 {
            return 0.0;
        }
        self.draft.ms(streams.max(1)) * self.draft_scale
    }
}

/// The arbiter's settings for the DFlash2 draft. The acceptance prior is MEASURED (the conditional acceptance by depth of `gates.py bench`
/// on a GB10: about 0.8 at the first draft, flatter behind it than a head's chain, 0.65-0.9 by class).
pub fn config() -> ArbiterConfig {
    ArbiterConfig {
        allow_mtp: true,
        allow_copy: true,
        max_mtp_depth: MAX_DEPTH,
        warmup_depth: 3,
        warmup_rounds: 2,
        max_rows: window_width(),
        mtp_prior: vec![0.82, 0.78, 0.76, 0.75, 0.75, 0.75, 0.75],
        mtp_chain: 0.95,
        ..ArbiterConfig::default()
    }
}

/// `REXL3_DRAFT_WIDTH`: the most rows the arbiter lets one round's verify window hold (every stream's base row and its drafts).
/// Unset or `0` keeps the engine's window ([`super::memory::WINDOW_ROWS`]). A width only decides how many drafts ride a window, never
/// which token is committed.
pub fn window_width() -> usize {
    std::env::var("REXL3_DRAFT_WIDTH")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|w| *w > 0)
        .map_or(super::memory::WINDOW_ROWS, |w| w.min(super::memory::WINDOW_ROWS))
}

/// `REXL3_SPEC_DEPTH`: pin every sequence that may draft to exactly this many drafts (1..=`MAX_DEPTH`), so a round's window has a
/// measured shape whatever the arbiter's estimates say (the engine's plan is pinned to the same depth, `engine::round_depth_pin`).
/// Unset or `0` leaves the width adaptive. Measurement knob.
pub fn pinned_depth() -> usize {
    std::env::var("REXL3_SPEC_DEPTH")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|d| *d > 0)
        .map_or(0, |d| d.min(MAX_DEPTH))
}

/// One stream's round in flight: what was offered, and how many of its drafts the engine verified.
#[derive(Clone, Copy, Debug)]
struct Round {
    choice: Choice,
    drafts: usize,
    verified: usize,
}

/// The arbiter, its costs, and each slot's copy drafter and round in flight.
pub struct DraftSpec {
    pub arbiter: Arbiter,
    pub cost: FnCost,
    copy: BTreeMap<usize, CopyDrafter>,
    rounds: BTreeMap<usize, Round>,
}

/// What the arbiter decided for one sequence.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Pick {
    /// Ask the draft for this many drafts.
    Draft(usize),
    /// Offer the copy drafter's proposal.
    Copy(Vec<u32>),
    /// No drafts this round.
    Serial,
}

impl DraftSpec {
    pub fn new(step: StepCost) -> Self {
        Self { arbiter: Arbiter::new(config()), cost: FnCost::new(step), copy: BTreeMap::new(), rounds: BTreeMap::new() }
    }

    /// A new sequence in `slot`: its estimates start from the priors, its copy drafter from nothing.
    pub fn begin(&mut self, slot: usize) {
        self.arbiter.begin(slot);
        self.copy.remove(&slot);
        self.rounds.remove(&slot);
    }

    /// This round's pick for each sequence `(slot, tokens, max, the draft's context is ready)`.
    pub fn choose(&mut self, reqs: &[(usize, &[u32], usize, bool)]) -> Vec<Pick> {
        let copies: Vec<Vec<u32>> = reqs
            .iter()
            .map(|&(slot, tokens, max, _)| self.copy.entry(slot).or_insert_with(|| CopyDrafter::new(8, 7)).propose(tokens, max))
            .collect();
        let asks: Vec<Ask> = reqs
            .iter()
            .zip(&copies)
            .map(|(&(slot, _, max, ready), copy)| Ask {
                stream: slot,
                max: max.min(MAX_DEPTH),
                copy_len: copy.len().min(max),
                mtp_ok: ready,
                absorb_rows: 0,
                must_absorb: false,
            })
            .collect();
        let choices = self.arbiter.choose(&self.cost, &asks);
        let pin = pinned_depth();
        choices
            .into_iter()
            .zip(copies)
            .zip(&asks)
            .map(|((c, copy), a)| match c {
                // a pinned depth rewrites what the arbiter chose for streams it would draft (a measurement of the window's cost)
                Choice::Mtp(_) if pin > 0 && a.mtp_ok && a.max > 0 => Pick::Draft(pin.min(a.max)),
                Choice::Mtp(d) if d > 0 => Pick::Draft(d),
                Choice::Copy(n) if n > 0 => Pick::Copy(copy[..n.min(copy.len())].to_vec()),
                _ => Pick::Serial,
            })
            .collect()
    }

    /// What `slot` was offered this round (after the draft ran: `drafts` is what it returned).
    pub fn offered(&mut self, slot: usize, pick: &Pick, drafts: usize) {
        let choice = match pick {
            Pick::Draft(_) if drafts > 0 => Choice::Mtp(drafts),
            Pick::Copy(c) if !c.is_empty() => Choice::Copy(c.len()),
            _ => Choice::None,
        };
        self.rounds.insert(slot, Round { choice, drafts, verified: 0 });
    }

    /// The engine put `rows` rows (the base row and the drafts it kept) in `slot`'s window.
    pub fn on_step(&mut self, slot: usize, rows: usize) {
        if let Some(r) = self.rounds.get_mut(&slot) {
            r.verified = rows.saturating_sub(1).min(r.drafts);
        }
    }

    /// `keep` rows of `slot`'s window were accepted: `keep - 1` drafts.
    pub fn on_commit(&mut self, slot: usize, keep: usize) {
        let Some(r) = self.rounds.remove(&slot) else { return };
        let choice = if r.verified == 0 { Choice::None } else { r.choice };
        self.arbiter.observe(slot, choice, r.verified, keep.saturating_sub(1).min(r.verified));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn step() -> StepCost {
        StepCost::from_grid(vec![(1, 1, 21.4), (1, 2, 23.0), (1, 4, 27.9), (1, 8, 37.0), (1, 16, 55.0), (1, 64, 220.0)])
    }

    #[test]
    fn a_stream_whose_drafts_land_is_drafted_deep_and_one_whose_drafts_miss_is_not() {
        let toks: Vec<u32> = (0..50).collect();
        // a stream that accepts every draft: the arbiter goes deep
        let mut s = DraftSpec::new(step());
        s.begin(0);
        let mut last = 0;
        for _ in 0..30 {
            let p = s.choose(&[(0, &toks, 12, true)]).remove(0);
            let Pick::Draft(d) = p else { panic!("expected a draft, got {p:?}") };
            s.offered(0, &Pick::Draft(d), d);
            s.on_step(0, d + 1);
            s.on_commit(0, d + 1);
            last = d;
        }
        assert_eq!(last, MAX_DEPTH, "every draft accepted: the whole block");
        // a stream whose first draft always misses: the arbiter stops drafting it (probes aside)
        let mut s = DraftSpec::new(step());
        s.begin(1);
        let mut drafted = Vec::new();
        for _ in 0..40 {
            let p = s.choose(&[(1, &toks, 12, true)]).remove(0);
            let d = if let Pick::Draft(d) = p { d } else { 0 };
            s.offered(1, &p, d);
            s.on_step(1, d + 1);
            s.on_commit(1, 1);
            drafted.push(d);
        }
        assert!(drafted[30..].iter().filter(|&&d| d > 0).count() <= 2, "a useless draft is not kept on: {drafted:?}");
    }

    #[test]
    fn a_stream_without_a_ready_context_is_never_asked_for_drafts() {
        let mut s = DraftSpec::new(step());
        let toks: Vec<u32> = (0..10).collect();
        for p in s.choose(&[(0, &toks, 7, false), (1, &toks, 7, false)]) {
            assert!(!matches!(p, Pick::Draft(_)), "{p:?}");
        }
    }

    #[test]
    fn the_costs_follow_what_is_observed_within_bounds() {
        let mut c = FnCost::new(step());
        assert!((c.verify_ms(8) - 37.0).abs() < 1e-9 && (c.mtp_ms(1, 0, 7) - 5.5).abs() < 1e-9);
        assert_eq!(c.mtp_ms(2, 0, 1), c.mtp_ms(2, 0, 7), "the block costs the same whatever the depth");
        assert_eq!(c.mtp_ms(1, 0, 0), 0.0);
        for _ in 0..100 {
            c.observe_window(1, 8, 2.0 * 37.0);
            c.observe_draft(1, 0.1);
        }
        assert!((c.verify_scale - SCALE_RANGE.1).abs() < 1e-9 && (c.draft_scale - SCALE_RANGE.0).abs() < 1e-9);
    }
}
