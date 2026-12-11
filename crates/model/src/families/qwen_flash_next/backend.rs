//! The engine's text-only Flash-Next backend. The model owns all device state; this layer
//! chooses prompt-wide arithmetic, slices on an absolute grid and translates errors.
use super::dflash::ctx_from;
use super::graph_cache::GraphStats;
use super::model::{ChunkSplice, DflashAsk, FlashNextModel, MtpAsk};
use super::vision::FlashNextFeatures;
use crate::mrope;
use super::prefix::{self, SliceRequest, SliceResult, SnapshotArena};
use super::spec::{DraftSpec, Pick};
use crate::error::ModelError;
use crate::forward::{Candidates, PrefillPath};
use crate::serve::feature_ref;
use crate::rows::RowBatch;
use gb_engine::prefix::{PrefixCaps, PrefixHandle};
use gb_engine::score::RowRecords;
use gb_engine::{Backend, BackendError, CutStep, ImageSpan, PrefillStep, Proposal, ProposeRequest, RowOutput, RowRequest};
use std::collections::BTreeMap;

/// Narrow adapter so the host scheduling contract can run without a GPU or a model pack.
pub trait FlashNextRuntime {
    fn vocab_size(&self) -> usize;
    fn has_mtp(&self) -> bool;
    fn begin_slot(&mut self, slot: usize) -> Result<(), ModelError>;
    fn end_slot(&mut self, slot: usize);
    fn prefill_chunk(&mut self, b: &RowBatch, path: PrefillPath, want: Option<usize>) -> Result<Option<Candidates>, ModelError>;
    fn mtp_after_prefill(
        &mut self,
        slot: usize,
        first: usize,
        chunk: &[u32],
        next: Option<u32>,
        path: PrefillPath,
    ) -> Result<(), ModelError>;
    /// [`FlashNextRuntime::prefill_chunk`] for a chunk that carries images: `b.rope3` holds its rows' interleaved M-RoPE triples and
    /// `splice` replaces the image tokens' embedding rows with the tower's features. The default refuses by naming the tower.
    fn prefill_chunk_mm(
        &mut self,
        b: &RowBatch,
        path: PrefillPath,
        want: Option<usize>,
        splice: &[ChunkSplice<'_>],
    ) -> Result<Option<Candidates>, ModelError> {
        if !splice.is_empty() || b.rope3.is_some() {
            return Err(ModelError::NotBuilt("this Flash-Next runtime has no vision_flash_next splice".into()));
        }
        self.prefill_chunk(b, path, want)
    }
    /// The rope offset of every later text row of `slot` (rope position minus cache index, all three streams).
    fn set_rope_delta(&mut self, _slot: usize, delta: i32) -> Result<(), ModelError> {
        if delta == 0 {
            Ok(())
        } else {
            Err(ModelError::NotBuilt("this Flash-Next runtime has no rope delta".into()))
        }
    }
    /// The most rows one prefill chunk may take.
    fn prefill_rows(&self) -> usize {
        usize::MAX
    }
    /// The pack's image and video pad ids, when it carries a vision tower (every token of a span must be one of them).
    fn vision_pad_ids(&self) -> Option<[u32; 2]> {
        None
    }
    /// [`FlashNextRuntime::mtp_after_prefill`] for a chunk with images: `rope` is the (rope triples, block triples) of the head's rows,
    /// three i32 a row (the rows are one position ahead of the chunk's). The default drops the triples: a runtime without vision.
    fn mtp_after_prefill_mm(
        &mut self,
        slot: usize,
        first: usize,
        chunk: &[u32],
        next: Option<u32>,
        path: PrefillPath,
        _rope: (&[i32], &[i32]),
    ) -> Result<(), ModelError> {
        self.mtp_after_prefill(slot, first, chunk, next, path)
    }
    fn window_candidates(&mut self, b: &RowBatch, count: usize) -> Result<Candidates, ModelError>;
    /// Like [`FlashNextRuntime::window_candidates`], but with the device-side greedy gather: the same
    /// graph runs, and the returned candidates (when `Some`) carry one candidate per row — the greedy
    /// argmax. `None` means the runtime does not support the gather: the caller falls back to the full
    /// `window_candidates` readback. A runtime that supports the gather always returns `Some` — there
    /// is no switch.
    fn window_candidates_dv(&mut self, _b: &RowBatch, _count: usize) -> Result<Option<Candidates>, ModelError> {
        Ok(None)
    }
    fn commit(&mut self, slot: usize, keep: usize);
    fn flush(&mut self) -> Result<(), ModelError>;
    /// Drafts for each ask with the head's probability of each (see `FlashNextModel::mtp_propose_batch`); `None` for an ask the
    /// runtime does not carry in its chain.
    fn mtp_propose_batch(&mut self, asks: &[MtpAsk<'_>]) -> Result<Vec<Option<(Vec<u32>, Vec<f32>)>>, ModelError>;
    fn cached_slice(&mut self, _arena: &mut SnapshotArena, _req: SliceRequest<'_>) -> Result<SliceResult, ModelError> {
        Err(ModelError::Config("prefix snapshots need the device model".into()))
    }
    fn restore_snapshot(
        &mut self,
        _arena: &SnapshotArena,
        _slot: usize,
        _handle: &PrefixHandle,
        _len: usize,
    ) -> Result<(), ModelError> {
        Err(ModelError::Config("prefix snapshots need the device model".into()))
    }
    fn release_snapshot(&mut self, _arena: &mut SnapshotArena, _handle: PrefixHandle) -> Result<(), ModelError> {
        Err(ModelError::Config("prefix snapshots need the device model".into()))
    }
    /// Whether the runtime drafts with a DFlash2 draft (`--draft`) instead of the MTP head.
    fn has_dflash(&self) -> bool {
        false
    }
    /// The tokens of the chunk after the one about to be prefilled (two context tokens, then its positions): a runtime with an
    /// n-gram table reads their pages ahead while the chunk runs. The default does nothing.
    fn ple_readahead(&mut self, _history: &[u32]) {}
    /// The first prompt position of `slot`'s prompt the draft must absorb (`dflash::ctx_from`), before each prefill slice.
    fn set_dflash_from(&mut self, _slot: usize, _from: usize) {}
    /// Whether `slot` may draft for a sequence of `tokens` tokens (the last one not yet fed).
    fn dflash_ready(&self, _slot: usize, _tokens: usize) -> bool {
        false
    }
    /// One DFlash2 round for these sequences (each [`FlashNextRuntime::dflash_ready`]): their drafts, in ask order.
    fn dflash_draft(&mut self, _asks: &[DflashAsk<'_>]) -> Result<Vec<Vec<u32>>, ModelError> {
        Err(ModelError::Config("this runtime has no DFlash2 draft".into()))
    }
    /// Whether this runtime reads out the log-probability records of a prefill chunk ([`FlashNextRuntime::chunk_row_records`]),
    /// which is what the `prompt_logprobs` readout needs. The single-node model does; a runtime that does not say so (a
    /// tensor-parallel group) has the readout refused by name.
    fn row_records_supported(&self) -> bool {
        false
    }
    /// [`FlashNextModel::chunk_row_records`]: the records of the rows of the prefill chunk that just ran.
    fn chunk_row_records(&mut self, _chosen: &[i32], _out: &mut RowRecords) -> Result<(), ModelError> {
        Err(ModelError::Request("this Flash-Next runtime does not read out prompt log-probabilities".into()))
    }
    /// The full-vocabulary logits of the last row of the prefill chunk that just ran.
    fn chunk_last_row_logits(&mut self) -> Result<Vec<f32>, ModelError> {
        Err(ModelError::Request("this Flash-Next runtime does not read out prompt log-probabilities".into()))
    }
    /// The counters of the runtime's window and chain graph caches; `None` for a runtime that keeps none.
    fn graph_stats(&self) -> Option<GraphStats> {
        None
    }
}

impl FlashNextRuntime for FlashNextModel {
    fn vocab_size(&self) -> usize {
        self.vocab_size()
    }
    fn has_mtp(&self) -> bool {
        self.has_mtp()
    }
    fn begin_slot(&mut self, slot: usize) -> Result<(), ModelError> {
        self.begin_slot(slot)
    }
    fn end_slot(&mut self, slot: usize) {
        self.end_slot(slot)
    }
    fn ple_readahead(&mut self, history: &[u32]) {
        self.ple_readahead(history)
    }
    fn prefill_chunk(&mut self, b: &RowBatch, path: PrefillPath, want: Option<usize>) -> Result<Option<Candidates>, ModelError> {
        self.prefill_chunk(b, path, want)
    }
    fn mtp_after_prefill(
        &mut self,
        slot: usize,
        first: usize,
        chunk: &[u32],
        next: Option<u32>,
        path: PrefillPath,
    ) -> Result<(), ModelError> {
        self.mtp_after_prefill(slot, first, chunk, next, path)
    }
    fn prefill_chunk_mm(
        &mut self,
        b: &RowBatch,
        path: PrefillPath,
        want: Option<usize>,
        splice: &[ChunkSplice<'_>],
    ) -> Result<Option<Candidates>, ModelError> {
        self.prefill_chunk_mm(b, path, want, splice)
    }
    fn set_rope_delta(&mut self, slot: usize, delta: i32) -> Result<(), ModelError> {
        self.set_rope_delta(slot, delta)
    }
    fn prefill_rows(&self) -> usize {
        self.opts.prefill_rows
    }
    fn vision_pad_ids(&self) -> Option<[u32; 2]> {
        self.cfg.vision.as_ref().map(|v| [v.image_token_id, v.video_token_id])
    }
    fn mtp_after_prefill_mm(
        &mut self,
        slot: usize,
        first: usize,
        chunk: &[u32],
        next: Option<u32>,
        path: PrefillPath,
        rope: (&[i32], &[i32]),
    ) -> Result<(), ModelError> {
        self.mtp_after_prefill_mm(slot, first, chunk, next, path, rope)
    }
    fn window_candidates(&mut self, b: &RowBatch, count: usize) -> Result<Candidates, ModelError> {
        self.window_candidates(b, count)
    }
    fn window_candidates_dv(&mut self, b: &RowBatch, count: usize) -> Result<Option<Candidates>, ModelError> {
        self.window_candidates_dv(b, count)
    }
    fn commit(&mut self, slot: usize, keep: usize) {
        self.commit(slot, keep)
    }
    fn flush(&mut self) -> Result<(), ModelError> {
        self.flush()
    }
    fn mtp_propose_batch(&mut self, asks: &[MtpAsk<'_>]) -> Result<Vec<Option<(Vec<u32>, Vec<f32>)>>, ModelError> {
        self.mtp_propose_batch(asks)
    }
    fn cached_slice(&mut self, arena: &mut SnapshotArena, req: SliceRequest<'_>) -> Result<SliceResult, ModelError> {
        prefix::slice_with_cuts(self, arena, req)
    }
    fn restore_snapshot(
        &mut self,
        arena: &SnapshotArena,
        slot: usize,
        handle: &PrefixHandle,
        len: usize,
    ) -> Result<(), ModelError> {
        prefix::restore(self, arena, slot, handle, len)
    }
    fn release_snapshot(&mut self, arena: &mut SnapshotArena, handle: PrefixHandle) -> Result<(), ModelError> {
        prefix::release(self, arena, handle)
    }
    fn has_dflash(&self) -> bool {
        self.has_dflash()
    }
    fn set_dflash_from(&mut self, slot: usize, from: usize) {
        self.set_dflash_from(slot, from)
    }
    fn dflash_ready(&self, slot: usize, tokens: usize) -> bool {
        self.dflash_ready(slot, tokens)
    }
    fn dflash_draft(&mut self, asks: &[DflashAsk<'_>]) -> Result<Vec<Vec<u32>>, ModelError> {
        self.dflash_draft(asks)
    }
    fn row_records_supported(&self) -> bool {
        true
    }
    fn chunk_row_records(&mut self, chosen: &[i32], out: &mut RowRecords) -> Result<(), ModelError> {
        self.chunk_row_records(chosen, out)
    }
    fn chunk_last_row_logits(&mut self) -> Result<Vec<f32>, ModelError> {
        self.chunk_last_row_logits()
    }
    fn graph_stats(&self) -> Option<GraphStats> {
        Some(self.graph_stats())
    }
}

/// One run of a chunk's rows that hold a span's feature rows instead of their token embeddings.
struct RowSplice {
    /// Index into the request's spans.
    span: usize,
    dst_row: usize,
    src_row: usize,
    n: usize,
}

/// One image (or video frame) of a prompt: its placeholder run and the features that fill it.
struct Span<'a> {
    start: usize,
    end: usize,
    im: &'a ImageSpan,
    feats: &'a FlashNextFeatures,
}

/// A prompt with spans, laid out: the interleaved M-RoPE triples of every token (`mrope::positions` over the whole prompt, so a chunk's
/// triples do not depend on where the chunks are cut) and where each span's placeholder rows are.
struct Geometry<'a> {
    pos3: Vec<[i32; 3]>,
    /// The rope position of the first generated token.
    next: i32,
    spans: Vec<Span<'a>>,
}

impl<'a> Geometry<'a> {
    /// The geometry of `prompt` with `images`: every span inside the prompt and ascending, its placeholders all the pack's image or
    /// video pad id, its features this pack's tower rows of the promised count, and the merged grid the count came from.
    fn new(prompt: &[u32], images: &'a [ImageSpan], pad: [u32; 2]) -> Result<Self, ModelError> {
        let mut spans = Vec::with_capacity(images.len());
        let mut at = 0usize;
        for (i, im) in images.iter().enumerate() {
            let end = im.start.checked_add(im.tokens).filter(|&e| im.tokens > 0 && e <= prompt.len()).ok_or_else(|| {
                ModelError::Request(format!("image {i}: span {} + {} leaves the prompt of {}", im.start, im.tokens, prompt.len()))
            })?;
            if im.start < at {
                return Err(ModelError::Request(format!("image {i}: span at {} overlaps the one before it (ends at {at})", im.start)));
            }
            at = end;
            if im.merged.0 * im.merged.1 != im.tokens {
                return Err(ModelError::Request(format!(
                    "image {i}: {} tokens on a {}x{} merged grid",
                    im.tokens, im.merged.0, im.merged.1
                )));
            }
            if let Some((k, &t)) = prompt[im.start..end].iter().enumerate().find(|(_, &t)| !pad.contains(&t)) {
                return Err(ModelError::Request(format!(
                    "image {i}: token {} of the span is {t}, not an image pad ({}/{})",
                    im.start + k,
                    pad[0],
                    pad[1]
                )));
            }
            let f = feature_ref::<FlashNextFeatures>(&*im.features).ok_or_else(|| {
                ModelError::Request(format!("image {i}: the span's features are not vision_flash_next rows"))
            })?;
            if f.tokens != im.tokens || f.merged != im.merged {
                return Err(ModelError::Request(format!(
                    "image {i}: the tower encoded {} rows on a {}x{} grid, the span holds {} on {}x{}",
                    f.tokens, f.merged.0, f.merged.1, im.tokens, im.merged.0, im.merged.1
                )));
            }
            spans.push(Span { start: im.start, end, im, feats: f });
        }
        let runs: Vec<mrope::Run> =
            spans.iter().map(|s| mrope::Run { start: s.start, tokens: s.im.tokens, rows: s.im.merged.0, cols: s.im.merged.1 }).collect();
        let (pos3, next) = mrope::positions(prompt.len(), &runs);
        Ok(Self { pos3, next, spans })
    }

    /// Whether the chunk `[a, b)` holds any span's rows (then its rope triples are the prompt's, not a text offset).
    fn is_explicit(&self, a: usize, b: usize) -> bool {
        self.spans.iter().any(|s| s.start < b && s.end > a)
    }

    /// The chunk's triples, three i32 a row.
    fn rope3(&self, a: usize, b: usize) -> Vec<i32> {
        self.pos3[a..b].iter().flatten().copied().collect()
    }

    /// The block triples of the rows at positions `a..b`: the triple of the row three back, which is the first token of the block each row
    /// completes (the indexer's pool ropes a block at its start). Rows at positions 0..3 rope from position 0.
    fn blk3(&self, a: usize, b: usize) -> Vec<i32> {
        let n = self.pos3.len();
        let mut v = Vec::with_capacity((b - a) * 3);
        for p in a..b.min(n) {
            v.extend(self.pos3[p.saturating_sub(3)]);
        }
        v
    }

    /// The splice runs of the chunk `[a, b)`: the spans' placeholder rows inside it, as (span, dst row, src row, n).
    fn splice(&self, a: usize, b: usize) -> Vec<RowSplice> {
        let mut v = Vec::new();
        for (i, s) in self.spans.iter().enumerate() {
            let (lo, hi) = (s.start.max(a), s.end.min(b));
            if lo < hi {
                v.push(RowSplice { span: i, dst_row: lo - a, src_row: lo - s.start, n: hi - lo });
            }
        }
        v
    }

    /// The rope delta of the rows after the prompt (`next - total`), for the slot when the prompt completes.
    fn rope_delta(&self, total: usize) -> i32 {
        self.next - total as i32
    }

    /// The uniform text offset of the rows from `at` on (their rope position minus their cache index).
    fn text_offset(&self, at: usize) -> i32 {
        self.pos3[at][0] - at as i32
    }

    /// The end of the prefill chunk that starts at `done`: whole spans while they fit one chunk, and every non-final end on a multiple of
    /// 4, because the indexer pools four rows and ropes the block at its first token, which must then be inside the chunk that completes it.
    fn chunk_end(&self, done: usize, total: usize, chunk: usize, rows_cap: usize) -> usize {
        let cap = rows_cap.max(4);
        let mut end = (done + chunk.max(1)).min(total).min(done + cap);
        if let Some(s) = self.spans.iter().find(|s| s.start < end && s.end > end) {
            if s.end - done <= cap {
                end = s.end;
            } else {
                end = s.start.max(done + 1);
            }
        }
        if end >= total {
            return total;
        }
        let mut aligned = end.div_ceil(4) * 4;
        if aligned - done > cap {
            aligned = done + (cap / 4) * 4;
        }
        if aligned <= done {
            aligned = (done + 4).min(total);
        }
        aligned.min(total)
    }
}

pub struct FlashNextBackend<M: FlashNextRuntime = FlashNextModel> {
    pub m: M,
    pub chunk: usize,
    pub mtp_k: usize,
    /// The engine's row limit for a prefill slice while a deadline is near (`Backend::set_prefill_row_limit`): the slices go on the
    /// absolute grid of `min(chunk, limit)` rows, which the chunk-invariant forward makes the same bits (`effective_chunk`).
    deadline_rows: Option<usize>,
    adaptive: bool,
    last_acc: BTreeMap<usize, usize>,
    error: Option<BackendError>,
    fatal: Option<BackendError>,
    prefix: Option<(SnapshotArena, String)>,
    /// The DFlash2 draft's arbiter (`spec.rs`), made at the first draft round of a runtime that drafts with one.
    spec: Option<DraftSpec>,
    /// The `prompt_logprobs` readouts in flight, by slot (`Backend::score_begin`): the records of the rows scored so far.
    records: BTreeMap<usize, RowRecords>,
}

fn nan_row(n: usize) -> RowOutput {
    RowOutput { ids: (0..n as u32).collect(), values: vec![f32::NAN; n] }
}

fn row_of(c: &Candidates, r: usize, n: usize) -> RowOutput {
    RowOutput {
        ids: c.ids[r * c.count..r * c.count + n].iter().map(|&x| x as u32).collect(),
        values: c.vals[r * c.count..r * c.count + n].to_vec(),
    }
}

/// A resumed slice ends at the next absolute chunk boundary, not `done + chunk`.
fn next_chunk_end(done: usize, total: usize, chunk: usize) -> usize {
    done.saturating_add(chunk - done % chunk).min(total)
}

impl FlashNextBackend<FlashNextModel> {
    pub fn new(m: FlashNextModel, chunk: usize, mtp_k: usize) -> Self {
        let adaptive = std::env::var("REXL3_MTP_ADAPT").map_or(true, |v| v != "0");
        Self::with_runtime(m, chunk, mtp_k, adaptive)
    }

    pub fn with_prefix_cache(mut self, budget: gb_sched::prefix::CacheBudget, fingerprint: String) -> Result<Self, ModelError> {
        self.prefix = Some((SnapshotArena::new(&self.m, budget)?, fingerprint));
        Ok(self)
    }
}

impl<M: FlashNextRuntime> FlashNextBackend<M> {
    pub fn with_runtime(m: M, chunk: usize, mtp_k: usize, adaptive: bool) -> Self {
        assert!(chunk > 0, "prefill chunk is nonzero");
        Self {
            m,
            chunk,
            mtp_k,
            deadline_rows: None,
            adaptive,
            last_acc: BTreeMap::new(),
            error: None,
            fatal: None,
            prefix: None,
            spec: None,
            records: BTreeMap::new(),
        }
    }

    /// The rows of the grid the engine-driven slices are cut on: the chunk, or the engine's row limit when it is smaller. Only the
    /// slices of `prefill_slice` / `prefill_slice_cuts` take it (the whole-prompt `prefill_piece` keeps the chunk).
    fn effective_chunk(&self) -> usize {
        self.chunk.min(self.deadline_rows.unwrap_or(usize::MAX)).max(1)
    }

    fn record(&mut self, context: &str, e: &ModelError) {
        let message = format!("{context}: {e}");
        if e.is_fatal() {
            self.fatal.get_or_insert_with(|| BackendError::fatal(message));
        } else {
            self.error.get_or_insert_with(|| BackendError::retryable(message));
        }
    }

    fn dead(&self) -> bool {
        self.fatal.is_some()
    }

    fn run_chunk(
        &mut self,
        slot: usize,
        first: usize,
        tokens: &[u32],
        next: Option<u32>,
        total: usize,
        want: Option<usize>,
    ) -> Result<Option<Candidates>, ModelError> {
        let b = RowBatch::from_requests(&[RowRequest { slot, first_position: first as u64, tokens: tokens.to_vec() }]);
        let path = PrefillPath::for_prompt(total);
        let c = self.m.prefill_chunk(&b, path, want)?;
        if self.mtp_k > 0 {
            self.m.mtp_after_prefill(slot, first, tokens, next, path)?;
        }
        Ok(c)
    }

    /// [`FlashNextBackend::run_chunk`] for a chunk with images: the head runs one position ahead, on the prompt's own triples.
    #[allow(clippy::too_many_arguments)]
    fn run_chunk_mm(
        &mut self,
        slot: usize,
        first: usize,
        tokens: &[u32],
        next: Option<u32>,
        total: usize,
        want: Option<usize>,
        geo: &Geometry<'_>,
    ) -> Result<Option<Candidates>, ModelError> {
        let mut b = RowBatch::from_requests(&[RowRequest { slot, first_position: first as u64, tokens: tokens.to_vec() }]);
        let end = first + tokens.len();
        if geo.is_explicit(first, end) {
            b.rope3 = Some(geo.rope3(first, end));
        } else {
            self.m.set_rope_delta(slot, geo.text_offset(first))?;
        }
        let ops = geo.splice(first, end);
        let splice: Vec<ChunkSplice<'_>> = ops
            .iter()
            .map(|o| ChunkSplice {
                features: geo.spans[o.span].feats as &(dyn std::any::Any + Send + Sync),
                dst_row: o.dst_row,
                src_row: o.src_row,
                n: o.n,
            })
            .collect();
        let path = PrefillPath::for_prompt(total);
        let c = self.m.prefill_chunk_mm(&b, path, want, &splice)?;
        if self.mtp_k > 0 {
            // the head's rows: the chunk's tokens from the second on, then the chunk's own `next`
            let rows = tokens.len() - 1 + next.is_some() as usize;
            if rows > 0 {
                let (a, e) = (first + 1, first + 1 + rows);
                let rope3 = geo.rope3(a, e);
                let blk3 = geo.blk3(a, e);
                self.m.mtp_after_prefill_mm(slot, first, tokens, next, path, (&rope3, &blk3))?;
            }
        }
        if end == total {
            self.m.set_rope_delta(slot, geo.rope_delta(total))?;
        }
        Ok(c)
    }

    fn cached_slice_inner(
        &mut self,
        slot: usize,
        prompt: &[u32],
        images: &[ImageSpan],
        done: usize,
        candidates: usize,
        cuts: &[usize],
    ) -> Result<CutStep, ModelError> {
        if !images.is_empty() {
            // a prompt with images is prefilled uncached (`Backend::prefix_caches_images` false): nothing to look up, nothing to cut
            let step = self.prefill_slice_mm(slot, prompt, images, done, candidates)?;
            return Ok(CutStep { step, captured: Vec::new() });
        }
        let chunk = self.effective_chunk();
        if done == 0 {
            self.spec_begin(slot);
        }
        let (arena, _) = self.prefix.as_mut().ok_or_else(|| ModelError::Config("prefix arena unavailable".into()))?;
        let result = self.m.cached_slice(arena, SliceRequest { slot, prompt, done, candidates, cuts, chunk })?;
        Ok(CutStep {
            step: PrefillStep { done: result.end, row: result.row.map(|c| row_of(&c, 0, candidates)) },
            captured: result.captured,
        })
    }

    fn prefill_slice_inner(
        &mut self,
        slot: usize,
        prompt: &[u32],
        images: &[ImageSpan],
        done: usize,
        candidates: usize,
    ) -> Result<PrefillStep, ModelError> {
        if !images.is_empty() {
            return self.prefill_slice_mm(slot, prompt, images, done, candidates);
        }
        if done >= prompt.len() {
            return Err(ModelError::Request("empty or completed prefill slice".into()));
        }
        if done == 0 {
            self.m.begin_slot(slot)?;
            self.spec_begin(slot);
        }
        self.m.flush()?;
        self.m.set_dflash_from(slot, ctx_from(prompt.len(), &[], done));
        let end = next_chunk_end(done, prompt.len(), self.effective_chunk());
        if end < prompt.len() && end >= 2 {
            let after = next_chunk_end(end, prompt.len(), self.effective_chunk());
            self.m.ple_readahead(&prompt[end - 2..after]);
        }
        let c = self.run_chunk(
            slot,
            done,
            &prompt[done..end],
            prompt.get(end).copied(),
            prompt.len(),
            (end == prompt.len()).then_some(candidates),
        )?;
        Ok(PrefillStep { done: end, row: c.map(|c| row_of(&c, 0, candidates)) })
    }
}

impl<M: FlashNextRuntime> FlashNextBackend<M> {
    /// One slice of a prompt with image spans: the chunk ends where [`Geometry::chunk_end`] says, its rows carry the prompt's own triples
    /// when it touches an image (a text offset otherwise), the spans' feature rows replace the placeholders, and the slot's rope delta is
    /// set when the prompt completes. Everything that can be refused is refused before the first launch of the slice.
    fn prefill_slice_mm(
        &mut self,
        slot: usize,
        prompt: &[u32],
        images: &[ImageSpan],
        done: usize,
        candidates: usize,
    ) -> Result<PrefillStep, ModelError> {
        let total = prompt.len();
        if done >= total {
            return Err(ModelError::Request("empty or completed prefill slice".into()));
        }
        let pad = self.m.vision_pad_ids().ok_or_else(|| ModelError::Request("this pack has no vision tower".into()))?;
        let geo = Geometry::new(prompt, images, pad)?;
        let end = geo.chunk_end(done, total, self.effective_chunk(), self.m.prefill_rows());
        if done == 0 {
            self.m.begin_slot(slot)?;
            self.spec_begin(slot);
        }
        self.m.flush()?;
        self.m.set_dflash_from(slot, ctx_from(total, &[], done));
        let c = self.run_chunk_mm(slot, done, &prompt[done..end], prompt.get(end).copied(), total, (end == total).then_some(candidates), &geo)?;
        Ok(PrefillStep { done: end, row: c.map(|c| row_of(&c, 0, candidates)) })
    }

    /// One slice of a `prompt_logprobs` readout: the chunk a plain prefill would run next (the same absolute grid, the same
    /// forward), then the records of its rows, read out while the collapsed trunk rows are still on the device. No snapshot
    /// is taken or restored (the readout is submitted without the prefix cache) and the MTP head does not run: nothing is
    /// generated from this slot, and the head would overwrite the rows.
    fn score_slice_inner(&mut self, slot: usize, prompt: &[u32], done: usize) -> Result<gb_engine::score::ScoreStep, ModelError> {
        let n = prompt.len();
        if done >= n {
            return Err(ModelError::Request("empty or completed score slice".into()));
        }
        if done == 0 {
            self.m.begin_slot(slot)?;
            self.spec_begin(slot);
        }
        self.m.flush()?;
        self.m.set_dflash_from(slot, ctx_from(n, &[], done));
        let end = next_chunk_end(done, n, self.effective_chunk());
        let b = RowBatch::from_requests(&[RowRequest { slot, first_position: done as u64, tokens: prompt[done..end].to_vec() }]);
        self.m.prefill_chunk(&b, PrefillPath::for_prompt(n), None)?;
        // row `i` predicts token `i + 1`; the prompt's last row has none
        let chosen: Vec<i32> = (done..end).map(|i| prompt.get(i + 1).map_or(-1, |&t| t as i32)).collect();
        let rec = self.records.get_mut(&slot).ok_or_else(|| ModelError::Request("no readout was begun in this slot".into()))?;
        self.m.chunk_row_records(&chosen, rec)?;
        let row = if end == n { Some(self.m.chunk_last_row_logits()?) } else { None };
        Ok(gb_engine::score::ScoreStep { done: end, row, captured: Vec::new() })
    }

    /// A new sequence in `slot`: the draft arbiter's estimates for it start again.
    fn spec_begin(&mut self, slot: usize) {
        if let Some(s) = self.spec.as_mut() {
            s.begin(slot);
        }
    }

    /// The window just verified: each sequence's rows and the window's time (the arbiter's verify cost tracks it).
    fn spec_window(&mut self, reqs: &[RowRequest], ms: f64) {
        if let Some(s) = self.spec.as_mut() {
            let rows: usize = reqs.iter().map(|r| r.tokens.len()).sum();
            for r in reqs {
                s.on_step(r.slot, r.tokens.len());
            }
            s.cost.observe_window(reqs.len(), rows, ms);
        }
    }

    /// The DFlash2 round: the arbiter (`spec.rs`, `--spec auto`) picks each sequence's draft depth, the copy drafter's proposal or no drafts
    /// from its measured acceptance and the round's cost; the sequences picked for the draft are drafted in one batched call (the block runs
    /// its 8 rows whatever the depth). A sampled request's walk draws with its sampler. Drafts only decide how many rows the verify window
    /// carries, never which token is committed.
    fn propose_dflash(&mut self, reqs: &[ProposeRequest<'_>]) -> Vec<Option<Proposal>> {
        let mut out: Vec<Option<Proposal>> = vec![None; reqs.len()];
        let ready: Vec<bool> = reqs.iter().map(|r| r.max > 0 && self.m.dflash_ready(r.slot, r.tokens.len())).collect();
        let FlashNextBackend { spec, .. } = self;
        let spec = spec.get_or_insert_with(|| DraftSpec::new(super::engine::step_grid()));
        let picks = spec.choose(&reqs.iter().zip(&ready).map(|(r, &ok)| (r.slot, r.tokens, r.max, ok)).collect::<Vec<_>>());
        let asked: Vec<usize> = (0..reqs.len()).filter(|&i| matches!(picks[i], Pick::Draft(_))).collect();
        let mut drafted: Vec<Vec<u32>> = vec![Vec::new(); reqs.len()];
        if !asked.is_empty() {
            let asks: Vec<DflashAsk<'_>> = asked
                .iter()
                .map(|&i| {
                    let r = &reqs[i];
                    let Pick::Draft(depth) = picks[i] else { unreachable!() };
                    DflashAsk {
                        slot: r.slot,
                        tokens: r.tokens,
                        depth: depth.min(r.max).min(crate::draft::DRAFTS),
                        sampling: (r.sampling.temperature > 0.0).then(|| r.sampling.clone()),
                    }
                })
                .collect();
            let t = std::time::Instant::now();
            match self.m.dflash_draft(&asks) {
                Ok(drafts) => {
                    if let Some(s) = self.spec.as_mut() {
                        s.cost.observe_draft(asks.len(), t.elapsed().as_secs_f64() * 1e3);
                    }
                    for (&i, mut tokens) in asked.iter().zip(drafts) {
                        tokens.truncate(reqs[i].max);
                        drafted[i] = tokens;
                    }
                }
                Err(e) => {
                    // A draft that cannot run leaves the round serial: say so once (the engine retries, so an unbroken silence here
                    // looked exactly like "the arbiter prefers no drafts" for a whole build)
                    static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                    if !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                        eprintln!("rexl3 level=warn event=draft_error reason=\"DFlash2 draft round: {e}\" once=true");
                    }
                    self.record("DFlash2 draft round", &e)
                }
            }
        }
        let spec = self.spec.as_mut().expect("made above");
        for (i, r) in reqs.iter().enumerate() {
            // the arbiter's pick, final: a serial round is no drafts at all (not the engine's copy drafter, which it already weighed)
            let tokens = match &picks[i] {
                Pick::Draft(_) => std::mem::take(&mut drafted[i]),
                Pick::Copy(c) => c.clone(),
                Pick::Serial => Vec::new(),
            };
            spec.offered(r.slot, &picks[i], tokens.len());
            out[i] = Some(Proposal { tokens, ..Default::default() });
        }
        out
    }
}

impl<M: FlashNextRuntime> Backend for FlashNextBackend<M> {
    /// Row-invariant slicing: the GDN prefill is chunk-invariant (`gb_cuda::gdn::prefill`), the pinned prefill GEMM row invariant and the
    /// prefill path keyed on the prompt's total, so the engine's slices go on the absolute grid of the limit with the same bits (the
    /// off-grid cuts of the prefix cache rely on the same property).
    /// The teacher-forced readout only: last-row scoring (`score_supported`) is not served by this family.
    fn score_rows_supported(&self) -> bool {
        self.m.row_records_supported()
    }
    fn score_begin(&mut self, slot: usize, all_rows: bool) {
        self.records.remove(&slot);
        if all_rows && self.m.row_records_supported() {
            self.records.insert(slot, RowRecords::new(gb_engine::score::RECORD_TOP.min(self.m.vocab_size())));
        }
    }
    fn take_score_records(&mut self, slot: usize) -> Option<RowRecords> {
        self.records.remove(&slot)
    }
    fn score_slice(
        &mut self,
        slot: usize,
        prompt: &[u32],
        done: usize,
        _cuts: &[usize],
    ) -> Result<gb_engine::score::ScoreStep, BackendError> {
        if let Some(e) = self.fatal.clone() {
            return Err(e);
        }
        if !self.records.contains_key(&slot) {
            return Err(gb_engine::score::unsupported_backend());
        }
        self.score_slice_inner(slot, prompt, done).map_err(|e| {
            self.records.remove(&slot);
            if e.is_fatal() {
                self.record(&format!("prompt readout of slot {slot}"), &e);
            } else {
                self.m.end_slot(slot);
            }
            // a recoverable error fails this request alone, through the returned value (not `take_error`)
            self.fatal.clone().unwrap_or_else(|| BackendError::retryable(format!("prompt readout of slot {slot}: {e}")))
        })
    }
    fn set_prefill_row_limit(&mut self, rows: Option<usize>) -> bool {
        self.deadline_rows = rows.map(|r| r.max(1));
        true
    }
    fn prefix_caps(&self) -> Option<PrefixCaps> {
        self.prefix
            .as_ref()
            .map(|(arena, fingerprint)| prefix::caps(arena, fingerprint, &gb_cuda::exl3_linear::prefill_pin_name()))
    }
    /// A prompt with images prefills uncached: its rows are roped from the whole prompt's canvas (M-RoPE), and this family's snapshot does
    /// not carry the canvas offsets a restore would need. Text-only prompts keep the cache.
    fn prefix_caches_images(&self) -> bool {
        self.m.vision_pad_ids().is_none()
    }
    /// The indexer pools four rows and ropes a block at its first token: a cut on a multiple of 4 keeps that token in the chunk that
    /// completes its block. Only a pack with a tower needs the rule (a text-only pack ropes at one position).
    fn prefix_cut_align(&self) -> usize {
        if self.m.vision_pad_ids().is_some() {
            4
        } else {
            0
        }
    }
    fn prefix_path(&self, total: usize) -> Option<u32> {
        self.prefix.as_ref().and_then(|_| prefix::path(total))
    }
    fn prefix_free_snapshots(&self) -> usize {
        self.prefix.as_ref().map_or(0, |(arena, _)| arena.free_count())
    }
    fn prefix_restore(&mut self, slot: usize, handle: &PrefixHandle, len: usize) -> Result<(), String> {
        self.spec_begin(slot);
        let result = match self.prefix.as_ref() {
            Some((arena, _)) => self.m.restore_snapshot(arena, slot, handle, len),
            None => Err(ModelError::Config("prefix arena unavailable".into())),
        };
        if result.is_err() {
            self.m.end_slot(slot);
        }
        result.map_err(|e| e.to_string())
    }
    fn prefix_release(&mut self, handle: PrefixHandle) {
        if let Some((arena, _)) = self.prefix.as_mut() {
            if let Err(e) = self.m.release_snapshot(arena, handle) {
                self.record("prefix release", &e);
            }
        } else {
            self.record("prefix release", &ModelError::Config("prefix arena unavailable".into()));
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
        if self.dead() {
            return CutStep { step: PrefillStep { done: prompt.len(), row: Some(nan_row(candidates)) }, captured: Vec::new() };
        }
        match self.cached_slice_inner(slot, prompt, images, done, candidates, cuts) {
            Ok(cut) => cut,
            Err(e) => {
                self.record(&format!("prefill slice with cuts of slot {slot}"), &e);
                if !self.dead() {
                    self.m.end_slot(slot);
                }
                CutStep { step: PrefillStep { done: prompt.len(), row: Some(nan_row(candidates)) }, captured: Vec::new() }
            }
        }
    }

    fn vocab_size(&self) -> usize {
        self.m.vocab_size()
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
        let run = (|| -> Result<RowOutput, ModelError> {
            let first = usize::try_from(start).map_err(|_| ModelError::Request("prefill position overflows usize".into()))?;
            if tokens.is_empty() || first.checked_add(tokens.len()).is_none_or(|n| n > total) {
                return Err(ModelError::Request("empty prefill piece or piece past prompt total".into()));
            }
            if first == 0 {
                self.m.begin_slot(slot)?;
                self.spec_begin(slot);
            }
            self.m.flush()?;
            self.m.set_dflash_from(slot, ctx_from(total, &[], first));
            let mut at = first;
            let mut last = None;
            while at < first + tokens.len() {
                let end = next_chunk_end(at, first + tokens.len(), self.chunk);
                let c = self.run_chunk(
                    slot,
                    at,
                    &tokens[at - first..end - first],
                    tokens.get(end - first).copied(),
                    total,
                    (end == first + tokens.len()).then_some(candidates),
                )?;
                last = c;
                at = end;
            }
            let c = last.ok_or_else(|| ModelError::Request("prefill produced no candidates".into()))?;
            Ok(row_of(&c, 0, candidates))
        })();
        match run {
            Ok(row) => row,
            Err(e) => {
                self.record(&format!("prefill of slot {slot}"), &e);
                if !self.dead() {
                    self.m.end_slot(slot);
                }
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
        if self.dead() {
            return PrefillStep { done: prompt.len(), row: Some(nan_row(candidates)) };
        }
        let result = if self.prefix.is_some() {
            self.cached_slice_inner(slot, prompt, images, done, candidates, &[]).map(|cut| cut.step)
        } else {
            self.prefill_slice_inner(slot, prompt, images, done, candidates)
        };
        match result {
            Ok(step) => step,
            Err(e) => {
                self.record(&format!("prefill slice of slot {slot}"), &e);
                if !self.dead() {
                    self.m.end_slot(slot);
                }
                PrefillStep { done: prompt.len(), row: Some(nan_row(candidates)) }
            }
        }
    }

    fn prefill_mm(&mut self, slot: usize, _: u64, prompt: &[u32], images: &[ImageSpan], candidates: usize) -> RowOutput {
        if self.dead() {
            return nan_row(candidates);
        }
        let mut done = 0usize;
        let mut row = None;
        let result = (|| -> Result<(), ModelError> {
            while done < prompt.len() {
                let step = self.prefill_slice_mm(slot, prompt, images, done, candidates)?;
                done = step.done;
                row = step.row;
            }
            Ok(())
        })();
        match result {
            Ok(()) => row.unwrap_or_else(|| nan_row(candidates)),
            Err(e) => {
                self.record(&format!("multimodal prefill of slot {slot}"), &e);
                if !self.dead() {
                    self.m.end_slot(slot);
                }
                nan_row(candidates)
            }
        }
    }

    fn step(&mut self, reqs: &[RowRequest], candidates: usize) -> Vec<Vec<RowOutput>> {
        let nans = || reqs.iter().map(|r| r.tokens.iter().map(|_| nan_row(candidates)).collect()).collect();
        if self.dead() {
            return nans();
        }
        let t = std::time::Instant::now();
        let run = (|| -> Result<_, ModelError> {
            let b = RowBatch::from_requests(reqs);
            let c = self.m.window_candidates(&b, candidates)?;
            Ok((0..reqs.len()).map(|i| b.seq_rows(i).map(|r| row_of(&c, r, candidates)).collect()).collect())
        })();
        match run {
            Ok(rows) => {
                self.spec_window(reqs, t.elapsed().as_secs_f64() * 1e3);
                rows
            }
            Err(e) => {
                self.record("window step", &e);
                nans()
            }
        }
    }

    /// [`Backend::step`] with the device-side greedy gather: when every request is greedy, the window
    /// runs as usual but the candidate table is packed to its argmax column on the device
    /// (`FlashNextRuntime::window_candidates_dv`), so the round reads back `rows * 4` bytes instead of
    /// `rows * count * 8`. The gathered rows are the same candidates the full download would give a
    /// greedy sampler (column 0 of the sorted table), so the engine's accept/counters are untouched.
    /// When the runtime does not gather and for any batch with a sampled request, this is exactly
    /// [`Backend::step`].
    fn step_verified(&mut self, reqs: &[RowRequest], candidates: usize, greedy: &[bool]) -> Vec<Vec<RowOutput>> {
        let nans = || reqs.iter().map(|r| r.tokens.iter().map(|_| nan_row(candidates)).collect()).collect();
        if self.dead() {
            return nans();
        }
        let all_greedy = greedy.len() == reqs.len() && greedy.iter().all(|&g| g);
        if !all_greedy {
            return self.step(reqs, candidates);
        }
        let t = std::time::Instant::now();
        let run = (|| -> Result<_, ModelError> {
            let b = RowBatch::from_requests(reqs);
            if let Some(c) = self.m.window_candidates_dv(&b, candidates)? {
                debug_assert_eq!(c.count, 1, "the gather returns one candidate per row");
                return Ok((0..reqs.len())
                    .map(|i| b.seq_rows(i).map(|r| RowOutput { ids: vec![c.ids[r] as u32], values: vec![c.vals[r]] }).collect())
                    .collect());
            }
            // fallback: the full readback, exactly like `step`
            let c = self.m.window_candidates(&b, candidates)?;
            Ok((0..reqs.len()).map(|i| b.seq_rows(i).map(|r| row_of(&c, r, candidates)).collect()).collect())
        })();
        match run {
            Ok(rows) => {
                self.spec_window(reqs, t.elapsed().as_secs_f64() * 1e3);
                rows
            }
            Err(e) => {
                self.record("window step", &e);
                nans()
            }
        }
    }

    fn commit(&mut self, slot: usize, keep: usize) {
        if self.dead() {
            return;
        }
        self.last_acc.insert(slot, keep.saturating_sub(1));
        if let Some(s) = self.spec.as_mut() {
            s.on_commit(slot, keep);
        }
        self.m.commit(slot, keep);
    }
    fn release(&mut self, slot: usize) {
        self.records.remove(&slot); // a readout that was cancelled or failed leaves its records behind
        self.last_acc.remove(&slot);
        self.spec_begin(slot);
        if !self.dead() {
            self.m.end_slot(slot);
        }
    }

    fn propose_batch(&mut self, reqs: &[ProposeRequest<'_>]) -> Vec<Option<Vec<u32>>> {
        self.propose_batch_scored(reqs).into_iter().map(|p| p.map(|p| p.tokens)).collect()
    }

    fn graph_counters(&self) -> Option<gb_engine::GraphCounters> {
        self.m.graph_stats().map(|s| s.counters())
    }

    fn propose_batch_scored(&mut self, reqs: &[ProposeRequest<'_>]) -> Vec<Option<Proposal>> {
        if !self.dead() && self.m.has_dflash() {
            return self.propose_dflash(reqs);
        }
        if self.dead() || self.mtp_k == 0 || reqs.is_empty() {
            return vec![None; reqs.len()];
        }
        // one chain for every stream asked: each keeps its own first `k` drafts (the depth its last round earned, plus two)
        let asks: Vec<MtpAsk<'_>> = reqs
            .iter()
            .map(|r| {
                let k = if self.adaptive {
                    self.last_acc.get(&r.slot).copied().unwrap_or(2).saturating_add(2).min(self.mtp_k)
                } else {
                    self.mtp_k
                };
                MtpAsk { slot: r.slot, tokens: r.tokens, k: k.min(r.max) }
            })
            .collect();
        match self.m.mtp_propose_batch(&asks) {
            Ok(drafts) => drafts
                .into_iter()
                .zip(&asks)
                .map(|(d, a)| {
                    let (mut tokens, mut accept) = d.filter(|d| !d.0.is_empty())?;
                    tokens.truncate(a.k);
                    accept.truncate(tokens.len());
                    // the head's own probability for each pick is what the budget's `Margin`/`Scored` policies spend rows by (the
                    // engine keeps it honest per stream with its calibration factor); the score histogram (`rexl3_spec_conf_*`, bins
                    // 2.0 wide from -8) reads it on the logit scale, which spreads probabilities near 1 over several bins
                    let conf = accept.iter().map(|&p| logit(p)).collect();
                    Some(Proposal { tokens, conf, accept, ..Default::default() })
                })
                .collect(),
            Err(e) => {
                self.record(&format!("draft of slots {:?}", reqs.iter().map(|r| r.slot).collect::<Vec<_>>()), &e);
                vec![None; reqs.len()]
            }
        }
    }
}

/// `ln(p / (1 - p))`, with `p` held inside `1e-6..=1 - 1e-6` (and NaN taken as 0.5).
fn logit(p: f32) -> f32 {
    let p = if p.is_nan() { 0.5 } else { p.clamp(1e-6, 1.0 - 1e-6) };
    (p / (1.0 - p)).ln()
}

#[cfg(test)]
#[path = "backend_tests.rs"]
mod tests;
