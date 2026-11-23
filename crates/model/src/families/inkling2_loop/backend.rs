//! The engine's backend over the Mini's one rank: it slices prompts on an absolute grid of the prefill chunk (so "chunked equals
//! whole" is a row-invariance property of the kernels, not a bookkeeping one), keeps each slot's bookkeeping (begun slots, the rows
//! of the last window a commit may keep) and latches errors for `take_error` (the trait's methods cannot fail: an error is answered
//! with NaN rows, a fatal one stops the engine).
//!
//! **Images.** A chunk that meets an image span carries the span's feature rows (the tower made them) in [`LoopRank::prefill_chunk_mm`]
//! as splices clipped to the chunk; a chunk without one is the plain prefill call.
//!
//! The Mini serves without drafts and without a prefix cache: the backend reports none of them (`prefix_caps` is `None`, no
//! proposals), and `engine::build` refuses each by name when it is asked for. The rank is reached through [`LoopRank`], the calls
//! this backend makes of it, so the slicing and the bookkeeping are tested on the host against a recording rank.

use super::memory::{MAX_CANDIDATES, SLOT_WINDOW_ROWS};
use super::vision::LoopSplice;
use crate::error::ModelError;
use crate::forward::Candidates;
use crate::rows::RowBatch;
use gb_engine::{Backend, BackendError, ImageSpan, PrefillStep, RowOutput, RowRequest};
use std::collections::{BTreeMap, BTreeSet};

/// A slice that resumes at `done` ends at the next multiple of `chunk` (one absolute grid whatever the pieces).
pub fn next_chunk_end(done: usize, total: usize, chunk: usize) -> usize {
    done.saturating_add(chunk - done % chunk).min(total)
}

/// What the backend asks of the rank.
pub trait LoopRank {
    fn vocab_size(&self) -> usize;
    fn begin_slot(&mut self, slot: usize) -> Result<(), ModelError>;
    fn end_slot(&mut self, slot: usize);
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

    fn slice_inner(
        &mut self,
        slot: usize,
        prompt: &[u32],
        images: &[ImageSpan],
        done: usize,
        candidates: usize,
    ) -> Result<PrefillStep, ModelError> {
        if done >= prompt.len() {
            return Err(ModelError::Request("empty or completed prefill slice".into()));
        }
        self.start(slot, done, prompt.len(), candidates)?;
        let end = next_chunk_end(done, prompt.len(), self.effective_chunk());
        let want = (end == prompt.len()).then_some(candidates);
        let row = self.run_chunk(slot, done, &prompt[done..end], images, want)?;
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
        let fail = |n| PrefillStep { done: prompt.len(), row: Some(nan_row(n)) };
        if self.dead() {
            return fail(candidates);
        }
        match self.slice_inner(slot, prompt, images, done, candidates) {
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

    fn release(&mut self, slot: usize) {
        self.drop_slot(slot);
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
    }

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
        }
        fn prefill_chunk(&mut self, b: &RowBatch, want: Option<usize>) -> Result<Option<Candidates>, ModelError> {
            self.calls.push(format!("prefill rows={} want={want:?}", b.rows));
            Ok(want.map(|_| Candidates { rows: 1, count: 2, ids: vec![b.rows as i32, 0], vals: vec![1.0, 0.5] }))
        }
        fn prefill_chunk_mm(&mut self, b: &RowBatch, want: Option<usize>, sp: &[LoopSplice]) -> Result<Option<Candidates>, ModelError> {
            let cuts: Vec<String> = sp.iter().map(|s| format!("{}+{}@{}", s.src, s.n, s.dst)).collect();
            self.calls.push(format!("prefill_mm rows={} want={want:?} splices={cuts:?}", b.rows));
            Ok(want.map(|_| Candidates { rows: 1, count: 2, ids: vec![b.rows as i32, 0], vals: vec![1.0, 0.5] }))
        }
        fn window_candidates(&mut self, b: &RowBatch, count: usize) -> Result<Candidates, ModelError> {
            self.calls.push(format!("window rows={}", b.rows));
            Ok(Candidates {
                rows: b.rows,
                count,
                ids: (0..b.rows * count).map(|i| i as i32).collect(),
                vals: vec![0.0; b.rows * count],
            })
        }
        fn commit(&mut self, slot: usize, keep: usize) {
            self.calls.push(format!("commit {slot} {keep}"));
        }
        fn flush(&mut self) -> Result<(), ModelError> {
            Ok(())
        }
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
        assert_eq!(b.rank.calls.len(), 4);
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
        assert!(out[0][0].values.iter().all(|v| v.is_nan()));
        assert!(b.take_error().unwrap().to_string().contains("no prefilled sequence"));
    }

    #[test]
    fn a_failed_prefill_answers_nan_ends_the_slot_and_names_the_error() {
        let mut b = backend();
        b.rank.fail_begin = true;
        let r = b.prefill(0, 0, &[1, 2, 3], 2);
        assert!(r.values.iter().all(|v| v.is_nan()));
        assert!(b.take_error().unwrap().to_string().contains("prefill of slot 0"));
        // out of range slot and a bad candidate count are refused before the rank is touched
        let mut b = backend();
        b.prefill(9, 0, &[1], 2);
        assert!(b.take_error().unwrap().to_string().contains("slot 9 is out of range"));
        b.prefill(0, 0, &[1], 0);
        assert!(b.take_error().unwrap().to_string().contains("candidate count"));
        assert!(b.rank.calls.is_empty());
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
        assert!(r.values.iter().all(|v| v.is_nan()));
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

    #[test]
    fn the_backend_reports_no_prefix_cache_and_no_drafts() {
        let b = backend();
        assert!(b.prefix_caps().is_none());
        assert_eq!(b.vocab_size(), 200_064);
    }
}
