//! The engine's backend over the Mini's one rank: it slices prompts on an absolute grid of the prefill chunk (so "chunked equals
//! whole" is a row-invariance property of the kernels, not a bookkeeping one), keeps each slot's bookkeeping (begun slots, the rows
//! of the last window a commit may keep) and latches errors for `take_error` (the trait's methods cannot fail: an error is answered
//! with NaN rows, a fatal one stops the engine).
//!
//! **Images.** A chunk that meets an image span carries the span's feature rows (the tower made them) in [`LoopRank::prefill_chunk_mm`]
//! as splices clipped to the chunk; a chunk without one is the plain prefill call.
//!
//! **Prefix cache.** A slice ends at the first of the engine's cuts it would pass, so a snapshot is the state between two chunks (the
//! chunking moves no bit); the rank copies its state into a snapshot slot and holds the slot's pages by reference
//! (`model/snapshot.rs`), and a restore starts a slot over from one. **Drafts.** With the block drafter attached the backend proposes a
//! block per stream and the engine verifies it in the ordinary window (see `backend_spec_tests.rs`); `engine::build` refuses only an MTP
//! head and a pool-page cache. The rank is reached through [`LoopRank`], the calls this backend makes of it, so the
//! slicing and the bookkeeping are tested on the host against a recording rank.

use super::memory::{MAX_CANDIDATES, SLOT_WINDOW_ROWS};
use super::vision::LoopSplice;
use crate::error::ModelError;
use crate::forward::Candidates;
use crate::rows::RowBatch;
use gb_engine::{
    Backend, BackendError, CacheBudget, Captured, ChainedRound, CutStep, ImageSpan, PrefillStep, PrefixCaps, PrefixHandle, Proposal, ProposeRequest,
    RowOutput, RowRequest,
};
use std::collections::{BTreeMap, BTreeSet};

/// The switch of the chained drafted round: `0` runs the proposal and its window as two host-synchronised steps. Replies are the same bytes.
pub const ENV_CHAIN: &str = "REXL3_INKLING2_LOOP_CHAIN";

/// A slice that resumes at `done` ends at the next multiple of `chunk` (one absolute grid whatever the pieces).
pub fn next_chunk_end(done: usize, total: usize, chunk: usize) -> usize {
    done.saturating_add(chunk - done % chunk).min(total)
}

/// Where a slice from `done` ends: the grid's next chunk end, or the first cut it would pass (a snapshot is taken between chunks).
pub fn slice_end(done: usize, total: usize, chunk: usize, cuts: &[usize]) -> usize {
    let end = next_chunk_end(done, total, chunk);
    cuts.iter().copied().find(|&c| c > done && c < end).unwrap_or(end)
}

/// The prefix-cache path id: one arithmetic for every prompt length (every chunk is row-invariant), so one path.
const PREFIX_PATH: u32 = 1;

/// What the backend asks of the rank.
pub trait LoopRank {
    fn vocab_size(&self) -> usize;
    fn begin_slot(&mut self, slot: usize) -> Result<(), ModelError>;
    fn end_slot(&mut self, slot: usize);
    /// Allocates `slots` snapshot slots (once); the bytes of one.
    fn enable_snapshots(&mut self, slots: usize) -> Result<u64, ModelError>;
    /// Snapshot slots no snapshot holds.
    fn free_snapshots(&self) -> usize;
    /// A snapshot of `slot` after its first `len` tokens: the snapshot slot and the pages it holds; `None` when no slot is free.
    fn take_snapshot(&mut self, slot: usize, len: usize) -> Result<Option<(u32, Vec<u32>)>, ModelError>;
    /// Starts `slot` over from snapshot `snap` (`len` tokens, `pages`).
    fn restore_prefix(&mut self, slot: usize, snap: u32, pages: &[u32], len: usize) -> Result<(), ModelError>;
    /// Lets go of snapshot `snap` and its page references.
    fn release_prefix(&mut self, snap: u32, pages: &[u32]);
    /// One prefill chunk; the candidates of row `want` of the chunk when asked.
    fn prefill_chunk(&mut self, b: &RowBatch, want: Option<usize>) -> Result<Option<Candidates>, ModelError>;
    /// [`LoopRank::prefill_chunk`] of one prompt's chunk whose image rows take `splices` (chunk-relative).
    fn prefill_chunk_mm(&mut self, b: &RowBatch, want: Option<usize>, splices: &[LoopSplice]) -> Result<Option<Candidates>, ModelError>;
    /// One verify window over the slots of `b`: `count` candidates of every row.
    fn window_candidates(&mut self, b: &RowBatch, count: usize) -> Result<Candidates, ModelError>;
    /// Keeps the first `keep` rows of `slot`'s last window.
    fn commit(&mut self, slot: usize, keep: usize);
    /// Waits for the device to finish what was issued.
    fn flush(&mut self) -> Result<(), ModelError>;
    /// The rank's CUDA-graph cache counters; `None` for a rank without graphs.
    fn graph_counters(&self) -> Option<gb_engine::GraphCounters> {
        None
    }
    /// Whether the rank runs the block drafter.
    fn has_drafter(&self) -> bool {
        false
    }
    /// Whether the rank runs the trained DFlash2 draft beside it (`SPEC=auto` with `--draft DIR`).
    fn has_dflash(&self) -> bool {
        false
    }
    /// `slot`'s prompt length (0 until the rank's first decode window for it): the stream's generated tokens start there.
    fn prompt_len(&self, _slot: usize) -> usize {
        0
    }
    /// Seven greedy drafts for each `(slot, anchor, position of the anchor)` the drafter can serve now (its context ends at the anchor);
    /// `None` for the others. One call for all of them.
    fn propose(&mut self, reqs: &[(usize, u32, usize)]) -> Result<Vec<Option<Vec<u32>>>, ModelError> {
        Ok(vec![None; reqs.len()])
    }
    /// [`LoopRank::propose`] with the drafter each stream's own text picks (`SPEC=auto` with both drafters attached): the backend answers
    /// the default `propose` for every rank that runs one drafter.
    fn propose_picked(&mut self, reqs: &[(usize, u32, usize)], picks: &[super::model::Pick]) -> Result<Vec<Option<Vec<u32>>>, ModelError> {
        let _ = picks;
        self.propose(reqs)
    }
    /// A verify window whose drafts come from the drafter on the device, as one chain with no host wait between the proposal and the window
    /// ([`gb_engine::Backend::chained_round`]): `asks` are `(slot, anchor, position of the anchor, drafts wanted)` of the streams that draft;
    /// `b` is the whole window with a placeholder token in every draft row. `Ok(None)`: the rank cannot serve every ask now and has
    /// launched nothing; else each ask's drafts and the window's candidates.
    fn chain(&mut self, asks: &[(usize, u32, usize, usize)], b: &RowBatch, count: usize) -> Result<Option<(Vec<Vec<u32>>, Candidates)>, ModelError> {
        let _ = (asks, b, count);
        Ok(None)
    }
}

fn nan_row(n: usize) -> RowOutput {
    RowOutput { ids: (0..n as u32).collect(), values: vec![f32::NAN; n] }
}

fn row_of(c: &Candidates, r: usize, n: usize) -> Result<RowOutput, ModelError> {
    if r >= c.rows || c.count < n || c.ids.len() < (r + 1) * c.count || c.vals.len() < (r + 1) * c.count {
        return Err(ModelError::Request(format!("candidates of {} rows of {}: row {r}, {n} asked", c.rows, c.count)));
    }
    let lo = r * c.count;
    Ok(RowOutput { ids: c.ids[lo..lo + n].iter().map(|&x| x as u32).collect(), values: c.vals[lo..lo + n].to_vec() })
}

/// The backend of an Inkling 2 Mini engine.
pub struct Inkling2LoopBackend<R: LoopRank> {
    pub rank: R,
    chunk: usize,
    slots: usize,
    window_rows: usize,
    deadline_rows: Option<usize>,
    live: BTreeSet<usize>,
    windows: BTreeMap<usize, usize>,
    error: Option<BackendError>,
    fatal: Option<BackendError>,
    /// The prefix cache the rank reserved ([`Inkling2LoopBackend::with_prefix_cache`]).
    prefix: Option<PrefixCaps>,
    /// Whether a drafted round runs as one chain ([`Backend::chained_round`]); `REXL3_INKLING2_LOOP_CHAIN=0` turns it off (read once).
    chain: bool,
    /// The drafter each slot proposed with last (`SPEC=auto` with both): a change prints one line, so a record can say which drafter a
    /// category actually took instead of inferring it from tokens a step.
    last_pick: BTreeMap<usize, super::model::Pick>,
    /// `REXL3_DRAFT_DEPTH`: every stream is offered at most this many drafts, whatever the budget chose (`None`: the budget's own depth).
    /// Read once, clamped to `1..=DRAFTS`; a lab control for the depth study, not a served setting.
    draft_depth: Option<usize>,
}

impl<R: LoopRank> Inkling2LoopBackend<R> {
    /// `prefill_chunk` rows per slice (the grid), `slots` slots, windows of up to `window_rows` rows.
    pub fn new(rank: R, prefill_chunk: usize, slots: usize, window_rows: usize) -> Result<Self, ModelError> {
        if prefill_chunk == 0 {
            return Err(ModelError::Config("the prefill chunk must be at least 1 row".into()));
        }
        Ok(Self {
            rank,
            chunk: prefill_chunk,
            slots,
            window_rows,
            deadline_rows: None,
            live: BTreeSet::new(),
            windows: BTreeMap::new(),
            error: None,
            fatal: None,
            prefix: None,
            chain: std::env::var(ENV_CHAIN).map_or(true, |v| v.is_empty() || v != "0"),
            last_pick: BTreeMap::new(),
            draft_depth: std::env::var("REXL3_DRAFT_DEPTH")
                .ok()
                .filter(|v| !v.is_empty())
                .and_then(|v| v.trim().parse::<usize>().ok())
                .map(|d| d.clamp(1, gb_cuda::inkling2::dspark::DRAFTS)),
        })
    }

    /// Enables the prefix cache: `budget.snapshot_slots` snapshot slots on the rank (which must hold the bytes the plan priced), the
    /// pages already in its pool. `namespace` binds the keys to the pack and the KV format.
    pub fn with_prefix_cache(mut self, namespace: u64, budget: CacheBudget) -> Result<Self, ModelError> {
        let bytes = self.rank.enable_snapshots(budget.snapshot_slots)?;
        if bytes != budget.snapshot_bytes {
            return Err(ModelError::Config(format!(
                "inkling2_loop: a snapshot slot holds {bytes} bytes, the plan priced {}",
                budget.snapshot_bytes
            )));
        }
        self.prefix = Some(PrefixCaps { namespace, budget });
        Ok(self)
    }

    fn record(&mut self, context: &str, e: &ModelError) {
        let message = format!("{context}: {e}");
        eprintln!("rexl3 level={} event=backend_error {message}", if e.is_fatal() { "fatal" } else { "error" });
        if e.is_fatal() {
            self.fatal.get_or_insert_with(|| BackendError::fatal(message));
        } else {
            self.error.get_or_insert_with(|| BackendError::retryable(message));
        }
    }

    fn dead(&self) -> bool {
        self.fatal.is_some()
    }

    fn drop_slot(&mut self, slot: usize) {
        self.windows.remove(&slot);
        if self.live.remove(&slot) && !self.dead() {
            self.rank.end_slot(slot);
        }
    }

    fn check_slot(&self, slot: usize) -> Result<(), ModelError> {
        if slot >= self.slots {
            return Err(ModelError::Request(format!("slot {slot} is out of range: the model has {} slots", self.slots)));
        }
        Ok(())
    }

    fn check_count(candidates: usize) -> Result<(), ModelError> {
        if candidates == 0 || candidates > MAX_CANDIDATES {
            return Err(ModelError::Request(format!("candidate count must be 1..={MAX_CANDIDATES}, got {candidates}")));
        }
        Ok(())
    }

    fn effective_chunk(&self) -> usize {
        self.chunk.min(self.deadline_rows.unwrap_or(usize::MAX)).max(1)
    }

    /// Starts `slot` over (a live slot is ended first, once).
    fn begin(&mut self, slot: usize) -> Result<(), ModelError> {
        self.check_slot(slot)?;
        self.drop_slot(slot);
        self.rank.begin_slot(slot)?;
        self.live.insert(slot);
        Ok(())
    }

    fn resume(&self, slot: usize, at: usize) -> Result<(), ModelError> {
        self.check_slot(slot)?;
        if !self.live.contains(&slot) {
            return Err(ModelError::Request(format!("slot {slot} has no prefill in progress (resumed at position {at})")));
        }
        Ok(())
    }

    /// One chunk of `slot` at `first` (the prompt rows `tokens`); the candidates of its last row when `candidates` is asked.
    fn run_chunk(
        &mut self,
        slot: usize,
        first: usize,
        tokens: &[u32],
        images: &[ImageSpan],
        candidates: Option<usize>,
    ) -> Result<Option<RowOutput>, ModelError> {
        let b = RowBatch::from_requests(&[RowRequest { slot, first_position: first as u64, tokens: tokens.to_vec() }]);
        let want = candidates.map(|_| b.rows - 1);
        let end = first + tokens.len();
        let mut splices: Vec<LoopSplice> = Vec::new();
        for im in images {
            if let Some(s) = LoopSplice::from_span(im)?.clip(first, end) {
                splices.push(s);
            }
        }
        let c = if splices.is_empty() { self.rank.prefill_chunk(&b, want)? } else { self.rank.prefill_chunk_mm(&b, want, &splices)? };
        let Some(n) = candidates else { return Ok(None) };
        let c = c.ok_or_else(|| ModelError::Request("no candidates for the final prefill slice".into()))?;
        row_of(&c, 0, n).map(Some)
    }

    fn start(&mut self, slot: usize, done: usize, total: usize, candidates: usize) -> Result<(), ModelError> {
        Self::check_count(candidates)?;
        if total > i32::MAX as usize {
            return Err(ModelError::Request(format!("a prompt of {total} tokens does not fit 32-bit positions")));
        }
        if done == 0 {
            self.begin(slot)?;
        } else {
            self.resume(slot, done)?;
        }
        self.rank.flush()
    }

    fn prefill_inner(
        &mut self,
        slot: usize,
        start: u64,
        tokens: &[u32],
        images: &[ImageSpan],
        total: usize,
        candidates: usize,
    ) -> Result<RowOutput, ModelError> {
        let first = start as usize;
        let piece_end = match first.checked_add(tokens.len()) {
            Some(n) if !tokens.is_empty() && n <= total => n,
            _ => return Err(ModelError::Request("empty prefill piece or piece past the prompt".into())),
        };
        self.start(slot, first, total, candidates)?;
        let mut at = first;
        let mut last = None;
        while at < piece_end {
            let end = next_chunk_end(at, piece_end, self.effective_chunk());
            let want = (end == piece_end).then_some(candidates);
            last = self.run_chunk(slot, at, &tokens[at - first..end - first], images, want)?;
            at = end;
        }
        last.ok_or_else(|| ModelError::Request("prefill produced no candidates".into()))
    }

    /// One slice of `prompt` from `done`, ending at the first of `cuts` it would pass; the snapshot at its end when that is a cut. A
    /// snapshot that cannot be taken (no free slot, a recoverable error) is skipped: the slice's state is intact and the prompt goes on.
    fn slice_inner(
        &mut self,
        slot: usize,
        prompt: &[u32],
        images: &[ImageSpan],
        done: usize,
        candidates: usize,
        cuts: &[usize],
    ) -> Result<CutStep, ModelError> {
        if done >= prompt.len() {
            return Err(ModelError::Request("empty or completed prefill slice".into()));
        }
        self.start(slot, done, prompt.len(), candidates)?;
        let end = slice_end(done, prompt.len(), self.effective_chunk(), cuts);
        let want = (end == prompt.len()).then_some(candidates);
        let row = self.run_chunk(slot, done, &prompt[done..end], images, want)?;
        let mut captured = Vec::new();
        if cuts.contains(&end) {
            match self.rank.take_snapshot(slot, end) {
                Ok(Some((snap, pages))) => captured.push(Captured { len: end, handle: PrefixHandle { snap, pages } }),
                Ok(None) => {}
                Err(e) if e.is_fatal() => return Err(e),
                Err(e) => eprintln!("rexl3 level=warn event=inkling2_loop_snapshot_failed slot={slot} len={end} error=\"{e}\""),
            }
        }
        Ok(CutStep { step: PrefillStep { done: end, row }, captured })
    }

    /// A chained round that failed: the error is the round's (as a failed window step), the answer is no drafts and a NaN row a request.
    fn chain_failed(&mut self, e: &ModelError, reqs: &[RowRequest], candidates: usize) -> ChainedRound {
        for r in reqs {
            self.windows.remove(&r.slot);
        }
        self.record("chained round", e);
        ChainedRound { drafts: vec![Vec::new(); reqs.len()], rows: reqs.iter().map(|_| vec![nan_row(candidates)]).collect() }
    }

    fn check_window(&self, reqs: &[RowRequest], candidates: usize) -> Result<(), ModelError> {
        Self::check_count(candidates)?;
        let rows: usize = reqs.iter().map(|r| r.tokens.len()).sum();
        if rows == 0 || rows > self.window_rows {
            return Err(ModelError::Request(format!("a window takes 1..={} rows, got {rows}", self.window_rows)));
        }
        let mut seen = BTreeSet::new();
        for r in reqs {
            self.check_slot(r.slot)?;
            if r.tokens.is_empty() || r.tokens.len() > SLOT_WINDOW_ROWS {
                return Err(ModelError::Request(format!(
                    "slot {}: a window of {} rows (1..={SLOT_WINDOW_ROWS})",
                    r.slot,
                    r.tokens.len()
                )));
            }
            if !self.live.contains(&r.slot) {
                return Err(ModelError::Request(format!("slot {} has no prefilled sequence to run a window on", r.slot)));
            }
            if !seen.insert(r.slot) {
                return Err(ModelError::Request(format!("slot {} appears twice in one window", r.slot)));
            }
        }
        Ok(())
    }
}

impl<R: LoopRank> Backend for Inkling2LoopBackend<R> {
    fn set_prefill_row_limit(&mut self, rows: Option<usize>) -> bool {
        self.deadline_rows = rows.map(|r| r.max(1));
        true
    }

    fn quiesce(&mut self) -> Result<(), String> {
        self.rank.flush().map_err(|e| e.to_string())
    }

    fn vocab_size(&self) -> usize {
        self.rank.vocab_size()
    }

    fn graph_counters(&self) -> Option<gb_engine::GraphCounters> {
        self.rank.graph_counters()
    }

    fn take_error(&mut self) -> Option<BackendError> {
        self.fatal.clone().or_else(|| self.error.take())
    }

    fn prefill(&mut self, slot: usize, start: u64, tokens: &[u32], candidates: usize) -> RowOutput {
        self.prefill_piece(slot, start, tokens, (start as usize).saturating_add(tokens.len()), candidates)
    }

    fn prefill_piece(&mut self, slot: usize, start: u64, tokens: &[u32], total: usize, candidates: usize) -> RowOutput {
        if self.dead() {
            return nan_row(candidates);
        }
        match self.prefill_inner(slot, start, tokens, &[], total, candidates) {
            Ok(row) => row,
            Err(e) => {
                self.record(&format!("prefill of slot {slot}"), &e);
                self.drop_slot(slot);
                nan_row(candidates)
            }
        }
    }

    fn prefill_mm(&mut self, slot: usize, start: u64, tokens: &[u32], images: &[ImageSpan], candidates: usize) -> RowOutput {
        if self.dead() {
            return nan_row(candidates);
        }
        let total = (start as usize).saturating_add(tokens.len());
        match self.prefill_inner(slot, start, tokens, images, total, candidates) {
            Ok(row) => row,
            Err(e) => {
                self.record(&format!("multimodal prefill of slot {slot}"), &e);
                self.drop_slot(slot);
                nan_row(candidates)
            }
        }
    }

    fn prefill_slice(
        &mut self,
        slot: usize,
        prompt: &[u32],
        images: &[ImageSpan],
        done: usize,
        candidates: usize,
    ) -> PrefillStep {
        self.prefill_slice_cuts(slot, prompt, images, done, candidates, &[]).step
    }

    fn prefill_slice_cuts(
        &mut self,
        slot: usize,
        prompt: &[u32],
        images: &[ImageSpan],
        done: usize,
        candidates: usize,
        cuts: &[usize],
    ) -> CutStep {
        let fail = |n| CutStep { step: PrefillStep { done: prompt.len(), row: Some(nan_row(n)) }, captured: Vec::new() };
        if self.dead() {
            return fail(candidates);
        }
        let cuts = if self.prefix.is_some() { cuts } else { &[] };
        match self.slice_inner(slot, prompt, images, done, candidates, cuts) {
            Ok(step) => step,
            Err(e) => {
                self.record(&format!("prefill slice of slot {slot}"), &e);
                self.drop_slot(slot);
                fail(candidates)
            }
        }
    }

    fn step(&mut self, reqs: &[RowRequest], candidates: usize) -> Vec<Vec<RowOutput>> {
        let nans = || reqs.iter().map(|r| r.tokens.iter().map(|_| nan_row(candidates)).collect()).collect();
        if self.dead() {
            return nans();
        }
        if reqs.is_empty() {
            return Vec::new();
        }
        let run = (|| -> Result<Vec<Vec<RowOutput>>, ModelError> {
            self.check_window(reqs, candidates)?;
            self.rank.flush()?;
            let b = RowBatch::from_requests(reqs);
            let c = self.rank.window_candidates(&b, candidates)?;
            if c.rows != b.rows {
                return Err(ModelError::Request(format!("{} candidate rows for a window of {}", c.rows, b.rows)));
            }
            (0..reqs.len()).map(|i| b.seq_rows(i).map(|r| row_of(&c, r, candidates)).collect()).collect()
        })();
        match run {
            Ok(rows) => {
                for r in reqs {
                    self.windows.insert(r.slot, r.tokens.len());
                }
                rows
            }
            Err(e) => {
                for r in reqs {
                    self.windows.remove(&r.slot);
                }
                self.record("window step", &e);
                nans()
            }
        }
    }

    fn chained_round(&mut self, reqs: &[RowRequest], draft_max: &[usize], candidates: usize, _greedy: &[bool]) -> Option<ChainedRound> {
        if !self.chain || self.dead() || !self.rank.has_drafter() || reqs.len() != draft_max.len() || draft_max.iter().all(|&k| k == 0) {
            return None;
        }
        // the window as it will run, a placeholder token in every draft row (the chain writes the drafts into them on the device)
        let ext: Vec<RowRequest> = reqs
            .iter()
            .zip(draft_max)
            .map(|(r, &k)| {
                let mut tokens = r.tokens.clone();
                tokens.extend(std::iter::repeat_n(0u32, k));
                RowRequest { slot: r.slot, tokens, first_position: r.first_position }
            })
            .collect();
        // a window the regular path would refuse is the regular path's to refuse (it says why)
        // (a stream that is not asked has the drafts the host holds for it, whatever their number: the window runs them as they are)
        if reqs.iter().zip(draft_max).any(|(r, &k)| r.tokens.is_empty() || (k > 0 && r.tokens.len() != 1))
            || self.check_window(&ext, candidates).is_err()
        {
            return None;
        }
        let asks: Vec<(usize, u32, usize, usize)> = reqs
            .iter()
            .zip(draft_max)
            .filter(|(_, &k)| k > 0)
            .map(|(r, &k)| (r.slot, r.tokens[0], r.first_position as usize, k))
            .collect();
        let b = RowBatch::from_requests(&ext);
        let run = (|| -> Result<Option<(Vec<Vec<u32>>, Candidates)>, ModelError> {
            self.rank.flush()?;
            self.rank.chain(&asks, &b, candidates)
        })();
        match run {
            Ok(None) => None,
            Ok(Some((by_ask, c))) => {
                let rows: Result<Vec<Vec<RowOutput>>, ModelError> = if c.rows != b.rows {
                    Err(ModelError::Request(format!("{} candidate rows for a window of {}", c.rows, b.rows)))
                } else {
                    (0..ext.len()).map(|i| b.seq_rows(i).map(|r| row_of(&c, r, candidates)).collect()).collect()
                };
                match rows {
                    Ok(rows) => {
                        for r in &ext {
                            self.windows.insert(r.slot, r.tokens.len());
                        }
                        let mut by_ask = by_ask.into_iter();
                        let drafts = draft_max.iter().map(|&k| if k > 0 { by_ask.next().unwrap_or_default() } else { Vec::new() }).collect();
                        Some(ChainedRound { drafts, rows })
                    }
                    Err(e) => Some(self.chain_failed(&e, reqs, candidates)),
                }
            }
            Err(e) => Some(self.chain_failed(&e, reqs, candidates)),
        }
    }

    fn commit(&mut self, slot: usize, keep: usize) {
        if self.dead() {
            return;
        }
        match self.windows.get(&slot).copied() {
            Some(rows) if keep >= 1 && keep <= rows => {
                self.windows.remove(&slot);
                self.rank.commit(slot, keep);
            }
            other => {
                let e = ModelError::Request(format!("commit of {keep} rows of slot {slot} (its last window: {other:?} rows)"));
                self.record(&format!("commit of slot {slot}"), &e);
            }
        }
    }

    /// The block drafter's drafts for each stream whose drafter context ends at its anchor (the token not yet fed, at `tokens.len() - 1`),
    /// one rank call for all of them; a stream the drafter cannot serve now gets `None` (the engine goes on without drafts for it). Every
    /// block is cut to the stream's `max`. A drafting error costs this round its drafts, never a reply.
    fn propose_batch_scored(&mut self, reqs: &[ProposeRequest]) -> Vec<Option<Proposal>> {
        let mut out: Vec<Option<Proposal>> = vec![None; reqs.len()];
        if self.dead() || reqs.is_empty() || !self.rank.has_drafter() {
            return out;
        }
        let asks: Vec<(usize, u32, usize)> =
            reqs.iter().map(|r| (r.slot, r.tokens.last().copied().unwrap_or(0), r.tokens.len().saturating_sub(1))).collect();
        // which drafter each stream's own text picks (one drafter attached: it is that one for every stream)
        let have = (self.rank.has_drafter(), self.rank.has_dflash());
        let picks: Vec<super::model::Pick> = reqs
            .iter()
            .map(|r| {
                // prompt unknown (a stream's first round, before its first window closes the prompt): it has generated NOTHING yet, so
                // only the length gate decides -- the markup test must not read the chat template's own punctuation
                let plen = self.rank.prompt_len(r.slot);
                let generated: &[u32] = if plen == 0 { &[] } else { &r.tokens[plen.min(r.tokens.len())..] };
                let p = super::model::Pick::of_stream(generated, r.tokens.len(), have);
                if self.last_pick.insert(r.slot, p) != Some(p) {
                    eprintln!(
                        "rexl3 event=inkling2_loop_pick slot={} pick={:?} generated={} total={}",
                        r.slot,
                        p,
                        generated.len(),
                        r.tokens.len()
                    );
                }
                p
            })
            .collect();
        match self.rank.propose_picked(&asks, &picks) {
            Ok(blocks) if blocks.len() == reqs.len() => {
                for ((o, b), r) in out.iter_mut().zip(blocks).zip(reqs) {
                    if let Some(tokens) = b {
                        let want = self.draft_depth.map_or(r.max, |d| r.max.min(d));
                        let n = want.min(tokens.len());
                        *o = Some(Proposal { tokens: tokens[..n].to_vec(), ..Default::default() });
                    }
                }
            }
            Ok(blocks) => {
                let e = ModelError::Request(format!("{} drafted blocks for {} requests", blocks.len(), reqs.len()));
                self.record("drafting", &e);
            }
            Err(e) => self.record("drafting", &e),
        }
        out
    }

    fn release(&mut self, slot: usize) {
        self.drop_slot(slot);
    }

    fn prefix_caps(&self) -> Option<PrefixCaps> {
        self.prefix
    }

    fn prefix_path(&self, _total: usize) -> Option<u32> {
        self.prefix.map(|_| PREFIX_PATH)
    }

    fn prefix_free_snapshots(&self) -> usize {
        self.rank.free_snapshots()
    }

    fn prefix_restore(&mut self, slot: usize, handle: &PrefixHandle, len: usize) -> Result<(), String> {
        if self.dead() {
            return Err("the backend has failed".into());
        }
        let run = (|| -> Result<(), ModelError> {
            self.check_slot(slot)?;
            self.windows.remove(&slot);
            self.live.remove(&slot);
            self.rank.restore_prefix(slot, handle.snap, &handle.pages, len)?;
            self.live.insert(slot);
            Ok(())
        })();
        run.map_err(|e| {
            // the slot holds nothing usable: end it, the engine prefills cold
            if !self.dead() {
                self.rank.end_slot(slot);
            }
            if e.is_fatal() {
                self.record(&format!("prefix restore into slot {slot}"), &e);
            }
            e.to_string()
        })
    }

    fn prefix_release(&mut self, handle: PrefixHandle) {
        if self.prefix.is_some() && !self.dead() {
            self.rank.release_prefix(handle.snap, &handle.pages);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A rank that records its calls and answers every wanted row with candidates `[row position, 0]`.
    #[derive(Default)]
    struct Recorder {
        calls: Vec<String>,
        fail_begin: bool,
        /// The snapshot slots: `None` free, `Some(len)` held.
        snaps: Vec<Option<usize>>,
        /// `Some(fatal)`: a snapshot fails (recoverably, or fatally).
        fail_snapshot: Option<bool>,
        fail_restore: bool,
        /// A restore that fails AFTER it took pages for the slot (as the real one does after `adopt_shared` / `alloc_block`): the pages the
        /// slot holds are in `slot_pages` until `end_slot` returns them.
        fail_restore_late: bool,
        slot_pages: std::collections::BTreeMap<usize, usize>,
        /// `Some(fatal)`: the prefill chunk fails after the slot began.
        fail_prefill: Option<bool>,
        /// `Some(fatal)`: the verify window fails.
        fail_window: Option<bool>,
        /// A window answered with one candidate row too few.
        short_window: bool,
        /// The counters the rank reports (a rank without a graph cache reports none).
        graphs: Option<gb_engine::GraphCounters>,
    }

    /// The bytes the test budgets price a snapshot slot at (the plan's 170,835,968).
    const SNAP_BYTES: u64 = 170_835_968;

    impl LoopRank for Recorder {
        fn vocab_size(&self) -> usize {
            200_064
        }
        fn begin_slot(&mut self, slot: usize) -> Result<(), ModelError> {
            self.calls.push(format!("begin {slot}"));
            if self.fail_begin {
                return Err(ModelError::Request("no".into()));
            }
            Ok(())
        }
        fn end_slot(&mut self, slot: usize) {
            self.calls.push(format!("end {slot}"));
            self.slot_pages.remove(&slot);
        }
        fn enable_snapshots(&mut self, slots: usize) -> Result<u64, ModelError> {
            self.calls.push(format!("enable {slots}"));
            self.snaps = vec![None; slots];
            Ok(SNAP_BYTES)
        }
        fn free_snapshots(&self) -> usize {
            self.snaps.iter().filter(|s| s.is_none()).count()
        }
        fn take_snapshot(&mut self, slot: usize, len: usize) -> Result<Option<(u32, Vec<u32>)>, ModelError> {
            if let Some(fatal) = self.fail_snapshot {
                return Err(if fatal { ModelError::StateLost("a copy failed".into()) } else { ModelError::Request("a copy failed".into()) });
            }
            let Some(i) = self.snaps.iter().position(|s| s.is_none()) else { return Ok(None) };
            self.snaps[i] = Some(len);
            self.calls.push(format!("snapshot {slot} {len} -> {i}"));
            Ok(Some((i as u32, (0..len.div_ceil(256) as u32).collect())))
        }
        fn restore_prefix(&mut self, slot: usize, snap: u32, pages: &[u32], len: usize) -> Result<(), ModelError> {
            self.calls.push(format!("restore {slot} snap={snap} pages={} len={len}", pages.len()));
            if self.fail_restore_late {
                self.slot_pages.insert(slot, pages.len());
                return Err(ModelError::Request("the copy of the last page failed".into()));
            }
            if self.fail_restore {
                return Err(ModelError::Request("the snapshot is not held".into()));
            }
            Ok(())
        }
        fn release_prefix(&mut self, snap: u32, pages: &[u32]) {
            self.calls.push(format!("release {snap} pages={}", pages.len()));
            self.snaps[snap as usize] = None;
        }
        fn prefill_chunk(&mut self, b: &RowBatch, want: Option<usize>) -> Result<Option<Candidates>, ModelError> {
            self.calls.push(format!("prefill rows={} want={want:?}", b.rows));
            if let Some(fatal) = self.fail_prefill {
                return Err(if fatal { ModelError::StateLost("a launch failed".into()) } else { ModelError::Request("a launch failed".into()) });
            }
            Ok(want.map(|_| Candidates { rows: 1, count: 2, ids: vec![b.rows as i32, 0], vals: vec![1.0, 0.5] }))
        }
        fn prefill_chunk_mm(&mut self, b: &RowBatch, want: Option<usize>, sp: &[LoopSplice]) -> Result<Option<Candidates>, ModelError> {
            let cuts: Vec<String> = sp.iter().map(|s| format!("{}+{}@{}", s.src, s.n, s.dst)).collect();
            self.calls.push(format!("prefill_mm rows={} want={want:?} splices={cuts:?}", b.rows));
            Ok(want.map(|_| Candidates { rows: 1, count: 2, ids: vec![b.rows as i32, 0], vals: vec![1.0, 0.5] }))
        }
        fn graph_counters(&self) -> Option<gb_engine::GraphCounters> {
            self.graphs
        }
        fn window_candidates(&mut self, b: &RowBatch, count: usize) -> Result<Candidates, ModelError> {
            self.calls.push(format!("window rows={}", b.rows));
            if let Some(fatal) = self.fail_window {
                return Err(if fatal { ModelError::StateLost("a launch failed".into()) } else { ModelError::Request("a launch failed".into()) });
            }
            let rows = if self.short_window { b.rows - 1 } else { b.rows };
            Ok(Candidates {
                rows,
                count,
                ids: (0..rows * count).map(|i| i as i32).collect(),
                vals: vec![0.0; rows * count],
            })
        }
        fn commit(&mut self, slot: usize, keep: usize) {
            self.calls.push(format!("commit {slot} {keep}"));
        }
        fn flush(&mut self) -> Result<(), ModelError> {
            Ok(())
        }
    }

    /// `r` is the NaN answer to a request for `n` candidates: `n` ids and `n` values, every one NaN (an empty row would pass `all`).
    fn assert_nan_row(r: &RowOutput, n: usize) {
        assert_eq!((r.ids.len(), r.values.len()), (n, n), "{r:?}");
        assert!(r.values.iter().all(|v| v.is_nan()), "{r:?}");
    }

    fn backend() -> Inkling2LoopBackend<Recorder> {
        Inkling2LoopBackend::new(Recorder::default(), 4096, 4, 64).unwrap()
    }

    #[test]
    fn a_slice_ends_on_the_absolute_grid() {
        assert_eq!(next_chunk_end(0, 10_000, 4096), 4096);
        assert_eq!(next_chunk_end(4096, 10_000, 4096), 8192);
        assert_eq!(next_chunk_end(8192, 10_000, 4096), 10_000);
        // a piece that resumes off the grid ends on it
        assert_eq!(next_chunk_end(1500, 10_000, 4096), 4096);
        assert_eq!(next_chunk_end(0, 100, 4096), 100);
    }

    #[test]
    fn a_prompt_prefills_in_grid_chunks_and_only_the_last_asks_for_candidates() {
        let mut b = backend();
        let prompt: Vec<u32> = (0..9000).collect();
        let mut done = 0;
        let mut steps = 0;
        let row = loop {
            let s = b.prefill_slice(1, &prompt, &[], done, 2);
            done = s.done;
            steps += 1;
            if let Some(r) = s.row {
                break r;
            }
        };
        assert_eq!((steps, done), (3, 9000));
        assert_eq!(row.ids.len(), 2);
        assert_eq!(
            b.rank.calls,
            ["begin 1", "prefill rows=4096 want=None", "prefill rows=4096 want=None", "prefill rows=808 want=Some(807)"]
        );
        // a one-call prefill takes the same grid
        let mut b = backend();
        let r = b.prefill(0, 0, &prompt, 2);
        assert_eq!(r.ids.len(), 2);
        assert_eq!(b.rank.calls, ["begin 0", "prefill rows=4096 want=None", "prefill rows=4096 want=None", "prefill rows=808 want=Some(807)"]);
        assert!(b.take_error().is_none());
    }

    #[test]
    fn the_deadline_limit_shrinks_the_slice() {
        let mut b = backend();
        assert!(b.set_prefill_row_limit(Some(1000)));
        let prompt: Vec<u32> = (0..2500).collect();
        let s = b.prefill_slice(0, &prompt, &[], 0, 2);
        assert_eq!((s.done, s.row.is_none()), (1000, true));
    }

    #[test]
    fn a_window_commits_only_what_it_ran_and_a_wrong_commit_is_an_error() {
        let mut b = backend();
        let prompt: Vec<u32> = (0..10).collect();
        b.prefill(2, 0, &prompt, 2);
        let reqs = [RowRequest { slot: 2, first_position: 10, tokens: vec![7] }];
        let out = b.step(&reqs, 2);
        assert_eq!((out.len(), out[0].len()), (1, 1));
        b.commit(2, 1);
        assert!(b.take_error().is_none());
        // a second commit of the same window has no window to keep
        b.commit(2, 1);
        assert!(b.take_error().unwrap().to_string().contains("commit of 1 rows of slot 2"));
        // a window on a slot that was never prefilled is answered with NaN rows and an error
        let out = b.step(&[RowRequest { slot: 3, first_position: 0, tokens: vec![1] }], 2);
        assert_nan_row(&out[0][0], 2);
        assert!(b.take_error().unwrap().to_string().contains("no prefilled sequence"));
    }

    #[test]
    fn a_failed_begin_answers_nan_and_a_bad_request_never_reaches_the_rank() {
        let mut b = backend();
        b.rank.fail_begin = true;
        let r = b.prefill(0, 0, &[1, 2, 3], 2);
        assert_nan_row(&r, 2);
        assert!(b.take_error().unwrap().to_string().contains("prefill of slot 0"));
        // out of range slot and a bad candidate count are refused before the rank is touched
        let mut b = backend();
        b.prefill(9, 0, &[1], 2);
        assert!(b.take_error().unwrap().to_string().contains("slot 9 is out of range"));
        b.prefill(0, 0, &[1], 0);
        assert!(b.take_error().unwrap().to_string().contains("candidate count"));
        b.prefill(0, 0, &[1], 65);
        assert!(b.take_error().unwrap().to_string().contains("1..=64"));
        assert!(b.rank.calls.is_empty());
    }

    /// A prefill that fails once the slot has begun ends the slot on the rank, exactly once, and the slot is not live afterwards: a window
    /// on it is refused; without the `drop_slot` in the error arm the rank would still hold it.
    #[test]
    fn a_prefill_that_fails_after_the_slot_began_ends_it_once_and_leaves_it_not_live() {
        let mut b = backend();
        b.rank.fail_prefill = Some(false);
        let r = b.prefill(0, 0, &[1, 2, 3], 2);
        assert_nan_row(&r, 2);
        assert!(b.take_error().unwrap().to_string().contains("prefill of slot 0"));
        assert_eq!(b.rank.calls, ["begin 0", "prefill rows=3 want=Some(2)", "end 0"]);
        b.rank.fail_prefill = None;
        let out = b.step(&[RowRequest { slot: 0, first_position: 3, tokens: vec![7] }], 2);
        assert_nan_row(&out[0][0], 2);
        assert!(b.take_error().unwrap().to_string().contains("no prefilled sequence"));
        // the slice path does the same
        let mut b = backend();
        b.rank.fail_prefill = Some(false);
        let s = b.prefill_slice(1, &[1, 2, 3], &[], 0, 2);
        assert_nan_row(&s.row.unwrap(), 2);
        assert_eq!(b.rank.calls.iter().filter(|c| *c == "end 1").count(), 1);
    }

    /// The window checks: rows over the backend's window, a slot over its 8 rows, an empty slot, a duplicate, an unknown slot; each answers
    /// NaN rows, names the reason, and never reaches the rank's window.
    #[test]
    fn a_window_that_breaks_its_limits_is_refused_by_name_before_the_rank() {
        let mut b = Inkling2LoopBackend::new(Recorder::default(), 4096, 4, 4).unwrap();
        for s in 0..3 {
            b.prefill(s, 0, &[1, 2, 3], 2);
        }
        let req = |slot: usize, n: usize| RowRequest { slot, first_position: 3, tokens: vec![5; n] };
        let cases: [(Vec<RowRequest>, &str); 5] = [
            (vec![req(0, 3), req(1, 3)], "a window takes 1..=4 rows, got 6"),
            (vec![req(0, 9)], "a window takes 1..=4 rows, got 9"),
            (vec![req(0, 0)], "a window takes 1..=4 rows, got 0"),
            (vec![req(0, 1), req(0, 1)], "slot 0 appears twice in one window"),
            (vec![req(7, 1)], "slot 7 is out of range"),
        ];
        for (reqs, want) in cases {
            let out = b.step(&reqs, 2);
            assert_eq!(out.len(), reqs.len());
            for (o, r) in out.iter().zip(&reqs) {
                assert_eq!(o.len(), r.tokens.len());
                o.iter().for_each(|x| assert_nan_row(x, 2));
            }
            let e = b.take_error().unwrap().to_string();
            assert!(e.contains(want), "{want}: {e}");
        }
        // a slot over its own 8 rows, inside a window wide enough for it
        let mut wide = backend();
        wide.prefill(0, 0, &[1, 2, 3], 2);
        wide.step(&[req(0, 9)], 2);
        assert!(wide.take_error().unwrap().to_string().contains("slot 0: a window of 9 rows (1..=8)"));
        assert!(!b.rank.calls.iter().any(|c| c.starts_with("window")) && !wide.rank.calls.iter().any(|c| c.starts_with("window")));
    }

    /// `commit` keeps 1..=rows of the slot's last window, once; a commit the backend cannot match to a window is an error on the backend and
    /// never reaches the rank; a failed step leaves no window to commit.
    #[test]
    fn a_commit_that_matches_no_window_is_an_error_and_never_reaches_the_rank() {
        let mut b = backend();
        b.prefill(0, 0, &[1, 2, 3], 2);
        let w = |n: usize| RowRequest { slot: 0, first_position: 3, tokens: vec![7; n] };
        b.step(&[w(3)], 2);
        for keep in [0, 4] {
            b.commit(0, keep);
            let e = b.take_error().unwrap().to_string();
            assert!(e.contains(&format!("commit of {keep} rows of slot 0 (its last window: Some(3) rows)")), "{e}");
        }
        assert!(!b.rank.calls.iter().any(|c| c.starts_with("commit")));
        b.commit(0, 3);
        assert_eq!(b.rank.calls.last().unwrap(), "commit 0 3");
        assert!(b.take_error().is_none());
        // a step the rank failed leaves no window: the commit that follows is refused, and the rank saw no commit
        b.rank.fail_window = Some(false);
        let out = b.step(&[w(2)], 2);
        assert_nan_row(&out[0][0], 2);
        assert!(b.take_error().unwrap().to_string().contains("window step"));
        b.commit(0, 1);
        assert!(b.take_error().unwrap().to_string().contains("commit of 1 rows of slot 0 (its last window: None rows)"));
        assert_eq!(b.rank.calls.iter().filter(|c| c.starts_with("commit")).count(), 1);
    }

    #[test]
    fn a_window_answered_with_the_wrong_row_count_is_an_error_not_a_reply() {
        let mut b = backend();
        b.prefill(0, 0, &[1, 2, 3], 2);
        b.rank.short_window = true;
        let out = b.step(&[RowRequest { slot: 0, first_position: 3, tokens: vec![7, 8] }], 2);
        assert_eq!(out[0].len(), 2);
        out[0].iter().for_each(|x| assert_nan_row(x, 2));
        assert!(b.take_error().unwrap().to_string().contains("1 candidate rows for a window of 2"));
    }

    /// A fatal error stops the backend: the error stays on `take_error`, every later call answers NaN without touching the rank. A second
    /// recoverable error while the first is untaken keeps the first.
    #[test]
    fn a_fatal_step_error_stops_the_backend_and_a_second_recoverable_error_does_not_replace_the_first() {
        let mut b = backend();
        b.prefill(0, 0, &[1, 2, 3], 2);
        b.rank.fail_window = Some(true);
        let w = [RowRequest { slot: 0, first_position: 3, tokens: vec![7] }];
        assert_nan_row(&b.step(&w, 2)[0][0], 2);
        let n = b.rank.calls.len();
        assert_nan_row(&b.step(&w, 2)[0][0], 2);
        b.commit(0, 1);
        assert_nan_row(&b.prefill(1, 0, &[1], 2), 2);
        assert_eq!(b.rank.calls.len(), n, "a dead backend does not call the rank");
        let e = b.take_error().unwrap();
        assert!(e.to_string().contains("window step") && e.to_string().contains("device state lost"), "{e}");
        assert!(b.take_error().is_some(), "a fatal error is not cleared by being read");
        // two recoverable errors before one take: the first
        let mut b = backend();
        b.prefill(8, 0, &[1], 2);
        b.prefill(9, 0, &[1], 2);
        let e = b.take_error().unwrap().to_string();
        assert!(e.contains("slot 8 is out of range"), "{e}");
        assert!(b.take_error().is_none());
    }

    #[test]
    fn the_backend_passes_the_ranks_graph_counters_through() {
        assert!(backend().graph_counters().is_none(), "a rank without a graph cache reports none");
        let c = gb_engine::GraphCounters { replays: 5, captures: 2, eager_windows: 3, ..Default::default() };
        let b = Inkling2LoopBackend::new(Recorder { graphs: Some(c), ..Default::default() }, 4096, 4, 64).unwrap();
        let got = b.graph_counters().expect("the rank's counters");
        assert_eq!((got.replays, got.captures, got.eager_windows), (5, 2, 3));
    }

    fn image(start: usize, merged: (usize, usize)) -> ImageSpan {
        let tokens = merged.0 * merged.1;
        let rows = vec![0u16; tokens * 2304];
        let f = super::super::vision::LoopImageFeatures::from_rows(rows, merged, 2304, 9).unwrap();
        ImageSpan { start, tokens, merged, features: std::sync::Arc::new(f), key: 9 }
    }

    #[test]
    fn an_image_span_is_clipped_to_each_chunk_it_meets() {
        // chunk grid of 4: an image of 6 placeholders at rows 2..8 meets chunks [0,4), [4,8)
        let mut b = Inkling2LoopBackend::new(Recorder::default(), 4, 4, 64).unwrap();
        let prompt: Vec<u32> = (0..10).collect();
        let im = [image(2, (2, 3))];
        let mut done = 0;
        while done < prompt.len() {
            done = b.prefill_slice(0, &prompt, &im, done, 2).done;
        }
        assert!(b.take_error().is_none());
        assert_eq!(
            b.rank.calls[1..],
            [
                "prefill_mm rows=4 want=None splices=[\"0+2@2\"]",
                "prefill_mm rows=4 want=None splices=[\"2+4@0\"]",
                "prefill rows=2 want=Some(1)"
            ]
        );
    }

    #[test]
    fn an_image_span_with_the_wrong_features_fails_the_slot_by_name() {
        let mut b = backend();
        let mut im = image(0, (1, 2));
        im.features = std::sync::Arc::new(5u8);
        let r = b.prefill_mm(0, 0, &[1, 2, 3], &[im], 2);
        assert_nan_row(&r, 2);
        assert!(b.take_error().unwrap().to_string().contains("not Inkling 2 Mini's"));
    }

    #[test]
    fn release_ends_a_live_slot_once() {
        let mut b = backend();
        b.prefill(1, 0, &[1, 2], 2);
        b.release(1);
        b.release(1);
        assert_eq!(b.rank.calls.iter().filter(|c| *c == "end 1").count(), 1);
    }

    fn cached(slots: usize) -> Inkling2LoopBackend<Recorder> {
        let budget = CacheBudget { snapshot_slots: slots, page_blocks: slots * 8, snapshot_bytes: SNAP_BYTES, page_bytes: 4_227_072 };
        backend().with_prefix_cache(7, budget).unwrap()
    }

    #[test]
    fn the_backend_reports_a_cache_only_once_one_is_enabled_and_then_for_every_length() {
        let mut b = backend();
        assert!(b.prefix_caps().is_none() && b.prefix_path(5000).is_none());
        // cuts are ignored without a cache: one slice to the chunk end, no snapshot call
        let prompt: Vec<u32> = (0..1000).collect();
        let s = b.prefill_slice_cuts(0, &prompt, &[], 0, 2, &[300]);
        assert_eq!((s.step.done, s.captured.len()), (1000, 0));
        assert!(!b.rank.calls.iter().any(|c| c.starts_with("snapshot")));
        let b = cached(3);
        let caps = b.prefix_caps().unwrap();
        assert_eq!((caps.namespace, caps.budget.snapshot_slots, caps.budget.snapshot_bytes), (7, 3, SNAP_BYTES));
        // one arithmetic for every length: the GEMV path of the Small's siblings does not exist here
        assert_eq!((b.prefix_path(1), b.prefix_path(129), b.prefix_path(1 << 20)), (Some(1), Some(1), Some(1)));
        assert_eq!(b.prefix_free_snapshots(), 3);
    }

    #[test]
    fn a_plan_that_priced_other_bytes_than_the_rank_holds_is_refused() {
        let budget = CacheBudget { snapshot_slots: 2, page_blocks: 16, snapshot_bytes: SNAP_BYTES + 1, page_bytes: 4_227_072 };
        let e = backend().with_prefix_cache(7, budget).err().expect("refused").to_string();
        assert!(e.contains("170835968") && e.contains("170835969"), "{e}");
    }

    #[test]
    fn a_slice_ends_at_the_first_cut_it_would_pass_and_snapshots_there() {
        assert_eq!(slice_end(0, 1000, 4096, &[300, 700]), 300);
        assert_eq!(slice_end(300, 1000, 4096, &[300, 700]), 700);
        assert_eq!(slice_end(700, 1000, 4096, &[300, 700]), 1000);
        // a cut on the grid's end is taken at the end; one past it waits for the next slice
        assert_eq!(slice_end(0, 10_000, 4096, &[4096]), 4096);
        assert_eq!(slice_end(0, 10_000, 4096, &[5000]), 4096);
        let mut b = cached(4);
        let prompt: Vec<u32> = (0..1000).collect();
        let (mut done, mut taken) = (0, Vec::new());
        let row = loop {
            let s = b.prefill_slice_cuts(1, &prompt, &[], done, 2, &[300, 700]);
            taken.extend(s.captured.iter().map(|c| (c.len, c.handle.snap, c.handle.pages.len())));
            done = s.step.done;
            if let Some(r) = s.step.row {
                break r;
            }
        };
        assert_eq!((done, row.ids.len()), (1000, 2));
        assert_eq!(taken, [(300, 0, 2), (700, 1, 3)]);
        assert_eq!(
            b.rank.calls[1..],
            [
                "begin 1",
                "prefill rows=300 want=None",
                "snapshot 1 300 -> 0",
                "prefill rows=400 want=None",
                "snapshot 1 700 -> 1",
                "prefill rows=300 want=Some(299)"
            ]
        );
        assert_eq!(b.prefix_free_snapshots(), 2);
        assert!(b.take_error().is_none());
    }

    #[test]
    fn a_snapshot_with_no_free_slot_or_a_recoverable_error_is_skipped_and_a_fatal_one_fails_the_slot() {
        let prompt: Vec<u32> = (0..1000).collect();
        // one slot, two cuts: the second is skipped, the prompt completes
        let mut b = cached(1);
        let (mut done, mut n) = (0, 0);
        while done < 1000 {
            let s = b.prefill_slice_cuts(0, &prompt, &[], done, 2, &[300, 700]);
            n += s.captured.len();
            done = s.step.done;
        }
        assert_eq!(n, 1);
        assert!(b.take_error().is_none());
        // a recoverable error: nothing is captured, the prefill goes on
        let mut b = cached(2);
        b.rank.fail_snapshot = Some(false);
        let s = b.prefill_slice_cuts(0, &prompt, &[], 0, 2, &[300]);
        assert_eq!((s.step.done, s.captured.len(), s.step.row.is_none()), (300, 0, true));
        assert!(b.take_error().is_none());
        // a fatal one: the engine is told, the slot ends, the row is NaN
        let mut b = cached(2);
        b.rank.fail_snapshot = Some(true);
        let s = b.prefill_slice_cuts(0, &prompt, &[], 0, 2, &[300]);
        assert!(s.captured.is_empty());
        assert_nan_row(&s.step.row.unwrap(), 2);
        assert!(b.take_error().unwrap().to_string().contains("device state lost"));
        // the backend is dead: every later slice answers NaN without touching the rank
        let n = b.rank.calls.len();
        assert_nan_row(&b.prefill_slice(1, &prompt, &[], 0, 2).row.unwrap(), 2);
        assert_eq!(b.rank.calls.len(), n);
    }

    #[test]
    fn a_restore_starts_the_slot_at_the_prefix_and_a_failed_one_ends_it() {
        let prompt: Vec<u32> = (0..1000).collect();
        let mut b = cached(2);
        let s = b.prefill_slice_cuts(0, &prompt, &[], 0, 2, &[300]);
        let handle = s.captured[0].handle.clone();
        // into a slot that is not begun: the next slice resumes at 300 without a begin
        b.rank.calls.clear();
        b.prefix_restore(2, &handle, 300).unwrap();
        let s = b.prefill_slice(2, &prompt, &[], 300, 2);
        assert_eq!((s.done, s.row.is_some()), (1000, true));
        assert_eq!(b.rank.calls, ["restore 2 snap=0 pages=2 len=300", "prefill rows=700 want=Some(699)"]);
        assert!(b.take_error().is_none());
        // a restore into a slot that is mid-prefill starts it over
        let mut b = cached(2);
        let s = b.prefill_slice_cuts(1, &prompt, &[], 0, 2, &[300]);
        let handle = s.captured[0].handle.clone();
        b.prefix_restore(1, &handle, 300).unwrap();
        assert_eq!(b.prefill_slice(1, &prompt, &[], 300, 2).done, 1000);
        // a failed restore: the error is the rank's, the slot is ended, a slice that resumes on it fails by name and the engine prefills cold
        b.rank.fail_restore = true;
        b.rank.calls.clear();
        let e = b.prefix_restore(3, &handle, 300).unwrap_err();
        assert!(e.contains("not held"), "{e}");
        assert_eq!(b.rank.calls, ["restore 3 snap=0 pages=2 len=300", "end 3"]);
        let s = b.prefill_slice(3, &prompt, &[], 300, 2);
        assert_nan_row(&s.row.unwrap(), 2);
        assert!(b.take_error().unwrap().to_string().contains("no prefill in progress"));
        // a slot out of range is refused before the rank is touched
        b.rank.calls.clear();
        assert!(b.prefix_restore(9, &handle, 300).unwrap_err().contains("out of range"));
        assert!(b.rank.calls.iter().all(|c| !c.starts_with("restore")));
    }

    /// A restore that fails after it took pages for the slot (the real one fails in the copy of the last page, after `adopt_shared` and
    /// `alloc_block`): the backend ends the slot, which is what returns the pages; the snapshot stays held for the next request.
    #[test]
    fn a_restore_that_fails_after_taking_pages_returns_them_by_ending_the_slot() {
        let prompt: Vec<u32> = (0..1000).collect();
        let mut b = cached(2);
        let s = b.prefill_slice_cuts(0, &prompt, &[], 0, 2, &[300]);
        let handle = s.captured[0].handle.clone();
        b.rank.fail_restore_late = true;
        let e = b.prefix_restore(2, &handle, 300).unwrap_err();
        assert!(e.contains("copy of the last page failed"), "{e}");
        assert!(b.rank.slot_pages.is_empty(), "the pages the failed restore took are back: {:?}", b.rank.slot_pages);
        assert!(b.rank.calls.iter().any(|c| c == "end 2"));
        // the snapshot is still there: a restore that works takes it again
        b.rank.fail_restore_late = false;
        b.prefix_restore(2, &handle, 300).unwrap();
        assert_eq!(b.prefix_free_snapshots(), 1);
        // and the slot that failed is not live: a slice that resumes on another slot by name fails
        let s = b.prefill_slice(3, &prompt, &[], 300, 2);
        assert_nan_row(&s.row.unwrap(), 2);
    }

    #[test]
    fn a_released_handle_reaches_the_rank_once_and_a_cacheless_backend_ignores_it() {
        let prompt: Vec<u32> = (0..1000).collect();
        let mut b = cached(2);
        let s = b.prefill_slice_cuts(0, &prompt, &[], 0, 2, &[300]);
        assert_eq!(b.prefix_free_snapshots(), 1);
        b.prefix_release(s.captured[0].handle.clone());
        assert_eq!((b.prefix_free_snapshots(), b.rank.calls.last().unwrap().as_str()), (2, "release 0 pages=2"));
        let mut plain = backend();
        plain.prefix_release(s.captured[0].handle.clone());
        assert!(plain.rank.calls.is_empty());
    }
}

#[cfg(test)]
#[path = "backend_cache_tests.rs"]
mod cache_tests;

#[cfg(test)]
#[path = "backend_spec_tests.rs"]
mod spec_tests;
