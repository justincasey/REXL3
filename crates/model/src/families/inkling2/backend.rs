//! The engine's backend over the group's leader (`TpLeader<Inkling2Rank>`): it slices prompts on an absolute grid of the prefill
//! chunk (so "chunked equals whole" is a row-invariance property, not a bookkeeping one), keeps each slot's bookkeeping (begun
//! slots, the rows of the last window a commit may keep) and latches errors for `take_error` (the trait's methods cannot fail: an
//! error is answered with NaN rows, a fatal one stops the engine).

use super::memory::{MAX_CANDIDATES, SLOT_WINDOW_ROWS};
use super::model::{Inkling2Rank, ModelOptions};
use crate::error::ModelError;
use crate::forward::Candidates;
use crate::lockstep::TpLeader;
use crate::rows::RowBatch;
use gb_engine::{Backend, BackendError, ImageSpan, PrefillStep, RowOutput, RowRequest};
use std::collections::{BTreeMap, BTreeSet};

/// A slice that resumes at `done` ends at the next multiple of `chunk` (one absolute grid whatever the pieces).
pub fn next_chunk_end(done: usize, total: usize, chunk: usize) -> usize {
    done.saturating_add(chunk - done % chunk).min(total)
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
}

impl Inkling2Backend {
    pub fn new(m: TpLeader<Inkling2Rank>, prefill_chunk: usize, o: &ModelOptions) -> Result<Self, ModelError> {
        if prefill_chunk == 0 {
            return Err(ModelError::Config("the prefill chunk must be at least 1 row".into()));
        }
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
        })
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

    fn run_chunk(
        &mut self,
        slot: usize,
        first: usize,
        tokens: &[u32],
        candidates: Option<usize>,
    ) -> Result<Option<RowOutput>, ModelError> {
        let b = RowBatch::from_requests(&[RowRequest { slot, first_position: first as u64, tokens: tokens.to_vec() }]);
        let want = candidates.map(|_| b.rows - 1);
        let c = self.m.prefill_chunk(&b, want)?;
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
            last = self.run_chunk(slot, at, &tokens[at - first..end - first], (end == piece_end).then_some(candidates))?;
            at = end;
        }
        last.ok_or_else(|| ModelError::Request("prefill produced no candidates".into()))
    }

    fn slice_inner(&mut self, slot: usize, prompt: &[u32], done: usize, candidates: usize) -> Result<PrefillStep, ModelError> {
        if done >= prompt.len() {
            return Err(ModelError::Request("empty or completed prefill slice".into()));
        }
        self.start(slot, done, prompt.len(), candidates)?;
        let end = next_chunk_end(done, prompt.len(), self.effective_chunk());
        let row = self.run_chunk(slot, done, &prompt[done..end], (end == prompt.len()).then_some(candidates))?;
        Ok(PrefillStep { done: end, row })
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
        match self.prefill_inner(slot, start, tokens, total, candidates) {
            Ok(row) => row,
            Err(e) => {
                self.record(&format!("prefill of slot {slot}"), &e);
                self.drop_slot(slot);
                nan_row(candidates)
            }
        }
    }

    fn prefill_mm(&mut self, slot: usize, start: u64, tokens: &[u32], images: &[ImageSpan], candidates: usize) -> RowOutput {
        if images.is_empty() {
            return self.prefill(slot, start, tokens, candidates);
        }
        let e = ModelError::NotBuilt("images: this engine serves Inkling 2 text (start with --no-vision)".into());
        self.record("multimodal prefill", &e);
        self.drop_slot(slot);
        nan_row(candidates)
    }

    fn prefill_slice(
        &mut self,
        slot: usize,
        prompt: &[u32],
        images: &[ImageSpan],
        done: usize,
        candidates: usize,
    ) -> PrefillStep {
        if self.dead() {
            return PrefillStep { done: prompt.len(), row: Some(nan_row(candidates)) };
        }
        let r = if images.is_empty() {
            self.slice_inner(slot, prompt, done, candidates)
        } else {
            Err(ModelError::NotBuilt("images: this engine serves Inkling 2 text (start with --no-vision)".into()))
        };
        match r {
            Ok(step) => step,
            Err(e) => {
                self.record(&format!("prefill slice of slot {slot}"), &e);
                self.drop_slot(slot);
                PrefillStep { done: prompt.len(), row: Some(nan_row(candidates)) }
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
}
