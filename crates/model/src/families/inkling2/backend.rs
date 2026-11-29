//! The engine's backend over the group's leader (`TpLeader<Inkling2Rank>`): it slices prompts on an absolute grid of the prefill
//! chunk (so "chunked equals whole" is a row-invariance property, not a bookkeeping one), keeps each slot's bookkeeping (begun
//! slots, the rows of the last window a commit may keep) and latches errors for `take_error` (the trait's methods cannot fail: an
//! error is answered with NaN rows, a fatal one stops the engine).
//!
//! * **Images.** A chunk that meets an image span carries its rows (rank 0's tower made them) in the family call
//!   [`I2Call::PrefillImage`]; every rank splices the same bits. A chunk without one is the core prefill call.
//! * **DSpark.** [`Backend::propose_batch_scored`] asks every rank's drafter for the blocks of the streams whose drafter context ends
//!   at their anchor ([`Inkling2Rank::draft_refusal`]), one [`I2Call::Propose`] for all of them; the drafts are verified by the
//!   ordinary window and the kept rows feed the drafter in `commit` (`model.rs`). The drafts never decide a committed token.
//! * **Prefix cache.** A slice ends at the first of the engine's cuts it would pass, so a snapshot is the state between two chunks
//!   (the chunking moves no bit); snapshot, restore and release are cache calls ([`I2Call::Snapshot`], [`I2Call::Restore`],
//!   [`I2Call::Release`]): every rank answers with its digest and rank 0 uses a snapshot or a restore only when every rank's digest is
//!   its own. A restore that is not verified ends the slot on every rank; the engine then prefills cold.

use super::memory::{MAX_CANDIDATES, SLOT_WINDOW_ROWS};
use super::model::{Inkling2Rank, ModelOptions};
use super::tp::{drafts_digest, I2Call, SpliceWire};
use super::vision::Inkling2Splice;
use crate::error::ModelError;
use crate::forward::Candidates;
use crate::lockstep::{self, RankAnswer, TpLeader};
use crate::rows::RowBatch;
use gb_engine::{
    Backend, BackendError, CacheBudget, Captured, CutStep, ImageSpan, PrefillStep, PrefixCaps, PrefixHandle, Proposal,
    ProposeRequest, RowOutput, RowRequest,
};
use std::collections::{BTreeMap, BTreeSet};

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

/// Whether every follower answered a cache call with `want`.
fn all_answered(followers: &[RankAnswer], want: u64) -> Result<(), String> {
    for (i, a) in followers.iter().enumerate() {
        if *a != RankAnswer::Ok(want) {
            return Err(format!("rank {} answered {a} (rank 0: {want:#x})", i + 1));
        }
    }
    Ok(())
}

/// The backend of an Inkling 2 group (rank 0).
pub struct Inkling2Backend {
    pub m: TpLeader<Inkling2Rank>,
    chunk: usize,
    slots: usize,
    window_rows: usize,
    deadline_rows: Option<usize>,
    live: BTreeSet<usize>,
    windows: BTreeMap<usize, usize>,
    error: Option<BackendError>,
    fatal: Option<BackendError>,
    /// Whether the group's DSpark drafter proposes (`--spec dspark|auto`).
    dspark: bool,
    /// The prefix cache every rank reserved ([`Inkling2Backend::with_prefix_cache`]).
    prefix: Option<PrefixCaps>,
}

impl Inkling2Backend {
    pub fn new(m: TpLeader<Inkling2Rank>, prefill_chunk: usize, o: &ModelOptions) -> Result<Self, ModelError> {
        if prefill_chunk == 0 {
            return Err(ModelError::Config("the prefill chunk must be at least 1 row".into()));
        }
        let dspark = o.drafter && m.inner().has_drafter();
        Ok(Self {
            m,
            chunk: prefill_chunk.min(o.prefill_rows),
            slots: o.slots,
            window_rows: o.window_rows,
            deadline_rows: None,
            live: BTreeSet::new(),
            windows: BTreeMap::new(),
            error: None,
            fatal: None,
            dspark,
            prefix: None,
        })
    }

    /// Enables the prefix cache on every rank: `budget.snapshot_slots` snapshot slots each (every rank answers with its snapshot
    /// slot's bytes, which must be rank 0's), the pages already in every rank's pool. `namespace` binds the keys to the pack, the KV
    /// format and the drafter.
    pub fn with_prefix_cache(mut self, namespace: u64, budget: CacheBudget) -> Result<Self, ModelError> {
        let n = budget.snapshot_slots;
        let slots = u32::try_from(n).map_err(|_| ModelError::Config(format!("{n} snapshot slots")))?;
        let bytes = self.m.forward_call(
            I2Call::EnableSnapshots { slots },
            |r, _| r.enable_snapshots(n).map(|()| r.snapshot_bytes() as u64),
            |b| *b,
        )?;
        if bytes != budget.snapshot_bytes {
            return Err(ModelError::Config(format!(
                "inkling2: a snapshot slot holds {bytes} bytes, the plan priced {}",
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
            self.m.end_slot(slot);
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
        self.windows.remove(&slot);
        if self.live.remove(&slot) && !self.dead() {
            self.m.end_slot(slot);
        }
        self.m.begin_slot(slot)?;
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

    /// One chunk of `slot` at `first` (the prompt rows `tokens`), with the parts of `images` (absolute prompt rows) inside it
    /// spliced on every rank; the candidates of its last row when `candidates` is asked.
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
        let mut splices: Vec<Inkling2Splice> = Vec::new();
        for im in images {
            if let Some(s) = Inkling2Splice::from_span(im)?.clip(first, end) {
                splices.push(s);
            }
        }
        let c = if splices.is_empty() {
            self.m.prefill_chunk(&b, want)?
        } else {
            let call = I2Call::PrefillImage {
                batch: b.clone(),
                want: want.map(|w| w as u32),
                splices: splices.iter().map(SpliceWire::of).collect(),
            };
            self.m.forward_call(
                call,
                |r, _| r.prefill_chunk_mm(&b, want, &splices),
                |c| c.as_ref().map_or(0, lockstep::candidates_digest),
            )?
        };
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
        self.m.flush()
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

    /// One slice of `prompt` from `done`, ending at the first of `cuts` it would pass; the snapshot at its end when that is a cut.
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
            if let Some(handle) = self.snapshot(slot, end)? {
                captured.push(Captured { len: end, handle });
            }
        }
        Ok(CutStep { step: PrefillStep { done: end, row }, captured })
    }

    /// A snapshot of `slot` at `len` on every rank (a cache call). `None`: not every rank holds it the same (no free snapshot slot,
    /// or a digest that differs: what was taken is let go on every rank).
    fn snapshot(&mut self, slot: usize, len: usize) -> Result<Option<PrefixHandle>, ModelError> {
        let call = I2Call::Snapshot {
            slot: slot as u32,
            len: u32::try_from(len).map_err(|_| ModelError::Request(format!("a snapshot of {len} tokens")))?,
        };
        let out = self.m.forward_cache_call(call, |r, _| r.take_snapshot(slot, len), true)?;
        let taken = match out.local {
            Ok(Some((snap, pages, d))) => (PrefixHandle { snap, pages }, d),
            Ok(None) => return Ok(None),
            Err(e) => {
                eprintln!("rexl3 level=warn event=inkling2_snapshot_failed slot={slot} len={len} error=\"{e}\"");
                return Ok(None);
            }
        };
        match all_answered(&out.followers, lockstep::taken_digest(taken.1)) {
            Ok(()) => Ok(Some(taken.0)),
            Err(why) => {
                eprintln!("rexl3 level=warn event=inkling2_snapshot_refused slot={slot} len={len} reason=\"{why}\"");
                self.prefix_release(taken.0);
                Ok(None)
            }
        }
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

impl Backend for Inkling2Backend {
    fn set_prefill_row_limit(&mut self, rows: Option<usize>) -> bool {
        self.deadline_rows = rows.map(|r| r.max(1));
        true
    }

    fn quiesce(&mut self) -> Result<(), String> {
        self.m.flush().map_err(|e| e.to_string())
    }

    fn vocab_size(&self) -> usize {
        self.m.inner().vocab_size()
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
        // the spans' rows are absolute prompt rows; a piece that starts at 0 is the prompt's own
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
            self.m.flush()?;
            let b = RowBatch::from_requests(reqs);
            let c = self.m.window_candidates(&b, candidates)?;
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

    fn commit(&mut self, slot: usize, keep: usize) {
        if self.dead() {
            return;
        }
        match self.windows.get(&slot).copied() {
            Some(rows) if keep >= 1 && keep <= rows => {
                self.windows.remove(&slot);
                self.m.commit(slot, keep);
            }
            other => {
                let e = ModelError::Request(format!("commit of {keep} rows of slot {slot} (its last window: {other:?} rows)"));
                self.record(&format!("commit of slot {slot}"), &e);
            }
        }
    }

    fn release(&mut self, slot: usize) {
        self.drop_slot(slot);
    }

    /// The DSpark blocks of the streams whose drafter context ends at their anchor (the token not yet fed, at `tokens.len() - 1`),
    /// one family call for all of them; a stream the drafter cannot serve now gets `None` (its own drafter, the copy drafter under
    /// `--spec auto`, fills in). Every block is cut to the stream's `max`.
    fn propose_batch_scored(&mut self, reqs: &[ProposeRequest]) -> Vec<Option<Proposal>> {
        let mut out: Vec<Option<Proposal>> = vec![None; reqs.len()];
        if self.dead() || !self.dspark {
            return out;
        }
        let mut asks: Vec<(usize, (u32, u32))> = Vec::new();
        for (i, r) in reqs.iter().enumerate() {
            let (Some(&anchor), true) = (r.tokens.last(), r.max > 0) else { continue };
            if self.live.contains(&r.slot) && self.m.inner().draft_refusal(r.slot, r.tokens.len() - 1).is_none() {
                asks.push((i, (r.slot as u32, anchor)));
            }
        }
        if asks.is_empty() {
            return out;
        }
        let call_reqs: Vec<(u32, u32)> = asks.iter().map(|a| a.1).collect();
        let local: Vec<(usize, u32)> = call_reqs.iter().map(|&(s, a)| (s as usize, a)).collect();
        match self.m.forward_call(I2Call::Propose { reqs: call_reqs }, |r, _| r.propose(&local), |d| drafts_digest(d)) {
            Ok(drafts) => {
                for ((i, _), d) in asks.iter().zip(drafts) {
                    let n = reqs[*i].max.min(d.len());
                    out[*i] = Some(Proposal { tokens: d[..n].to_vec(), ..Default::default() });
                }
            }
            Err(e) => self.record("DSpark proposal", &e),
        }
        out
    }

    fn prefix_caps(&self) -> Option<PrefixCaps> {
        self.prefix
    }

    fn prefix_path(&self, _total: usize) -> Option<u32> {
        self.prefix.map(|_| PREFIX_PATH)
    }

    /// Rank 0's free snapshot slots: every follower's pool moves by the same calls, so it has as many.
    fn prefix_free_snapshots(&self) -> usize {
        self.m.inner().free_snapshots()
    }

    fn prefix_restore(&mut self, slot: usize, handle: &PrefixHandle, len: usize) -> Result<(), String> {
        if self.dead() {
            return Err("the backend has failed".into());
        }
        let run = (|| -> Result<(), ModelError> {
            self.check_slot(slot)?;
            self.windows.remove(&slot);
            self.live.remove(&slot);
            let call = I2Call::Restore {
                slot: slot as u32,
                snap: handle.snap,
                len: u32::try_from(len).map_err(|_| ModelError::Request(format!("a restore of {len} tokens")))?,
                pages: handle.pages.clone(),
            };
            let (snap, pages) = (handle.snap, handle.pages.clone());
            let out = self.m.forward_cache_call(call, |r, _| r.restore_prefix(slot, snap, &pages, len), true)?;
            let d = out.local?;
            all_answered(&out.followers, lockstep::taken_digest(d)).map_err(|why| {
                ModelError::Request(format!("the restore of slot {slot} at {len} was not verified on every rank: {why}"))
            })?;
            self.live.insert(slot);
            Ok(())
        })();
        run.map_err(|e| {
            // the slot holds nothing usable on any rank: end it everywhere, the engine prefills cold
            if !self.dead() {
                self.m.end_slot(slot);
            }
            if e.is_fatal() {
                self.record(&format!("prefix restore into slot {slot}"), &e);
            }
            e.to_string()
        })
    }

    fn prefix_release(&mut self, handle: PrefixHandle) {
        if self.prefix.is_none() || self.dead() {
            return;
        }
        let (snap, pages) = (handle.snap, handle.pages);
        let call = I2Call::Release { snap, pages: pages.clone() };
        if let Err(e) = self.m.forward_cache_call(
            call,
            |r, _| {
                r.release_prefix(snap, &pages);
                Ok(())
            },
            false,
        ) {
            self.record(&format!("prefix release of snapshot {snap}"), &e);
        }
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
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_slice_ends_on_the_grid_or_at_the_first_cut_it_would_pass() {
        assert_eq!(slice_end(0, 10_000, 4096, &[]), 4096);
        assert_eq!(slice_end(4096, 10_000, 4096, &[]), 8192);
        assert_eq!(slice_end(8192, 10_000, 4096, &[]), 10_000);
        // a cut inside the chunk ends the slice there; the grid resumes after it
        assert_eq!(slice_end(0, 10_000, 4096, &[1500, 6000]), 1500);
        assert_eq!(slice_end(1500, 10_000, 4096, &[1500, 6000]), 4096);
        assert_eq!(slice_end(4096, 10_000, 4096, &[1500, 6000]), 6000);
        // a cut on the grid or at the prompt's end is the chunk's own end
        assert_eq!(slice_end(0, 10_000, 4096, &[4096]), 4096);
        assert_eq!(slice_end(8192, 10_000, 4096, &[10_000]), 10_000);
    }
}
