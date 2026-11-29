//! Inkling 2's vision path on the serving side (the port spec §5): the preprocessing the server runs ([`image_preprocessor`],
//! `gb_vision::inkling2`), the tower as the server's image encoder ([`Inkling2Encoder`] over `gb_cuda::inkling2::vision`, loaded from the
//! pack on **rank 0 only**), what an encoded image is ([`Inkling2ImageFeatures`]) and the splice that puts it into a prefill chunk
//! ([`Inkling2Splice`]).
//!
//! # The token stream
//!
//! The chat template renders an image part as `<|content_image|><|unused_200054|>`; the server's expansion (`ChatFormat::expand_images`)
//! repeats the placeholder to `rows x cols` = [`ImagePlan::tokens`](gb_vision::preprocessor::ImagePlan) copies of
//! [`IMAGE_PAD_ID`] (200054). The marker `<|content_image|>` (200005) stays a text token. The engine's `ImageSpan` for the image starts at
//! the first 200054 and is `tokens` long; its `features` are an [`Inkling2ImageFeatures`].
//!
//! # The splice contract (what the forward calls)
//!
//! The 200054 rows take the projector's rows **in place of their normed text embeddings**: the forward computes `embed_norm(embed(ids))`
//! for every row of the chunk as usual (bf16 `[rows, 4608]`, the hidden stream's first value), then, for each span overlapping the
//! chunk, calls
//!
//! ```text
//! Inkling2Splice::from_span(&span)?            // once per ImageSpan (downcasts its features, checks the count)
//!     .clip(chunk_start, chunk_end)            // the part of the span inside prompt rows [chunk_start, chunk_end), or None
//!     .map(|s| s.write(&mut emb, &st))         // H2D copy of s.n bf16 rows over emb rows s.dst .. s.dst + s.n (row stride 4608)
//! ```
//!
//! `s.dst` is chunk-relative, the rows are contiguous (`s.rows()`: feature rows `s.src .. s.src + s.n` in raster order of the image's
//! 40-pixel cells), and nothing else of the chunk changes. The values are bf16 exactly as the tower produced them; the residual stream,
//! the AttnRes block sources and everything downstream see them like any other embedding row. [`Inkling2Splice::check_ids`] verifies
//! the chunk's ids carry 200054 where the splice writes.
//!
//! # Under tensor parallelism
//!
//! Only rank 0 loads the tower (`bind` gives it `model.visual.*`; the memory model prices it on rank 0 only) and encodes. The hidden
//! stream is replicated, so every rank must splice the **same bits**: rank 0 sends each image's rows — the bf16 `[tokens, 4608]` of
//! [`Inkling2ImageFeatures::rows`] with `(tokens, merged, key)`, `tokens * 9216` bytes — in the prefill call that carries the span, and
//! a follower rebuilds them with [`Inkling2ImageFeatures::from_rows`] and runs the same splice. A follower never sees pixels, never
//! loads the tower, and never encodes.

use crate::error::ModelError;
use crate::families::inkling2::config::{Inkling2Config, IMAGE_PAD_ID};
use crate::pack::Pack;
use crate::serve::{EncodedImage, FeatureBudget, FeaturePermit, ImageEncoder, ServeOptions};
use gb_cuda::inkling2::vision::{self as tv, Inkling2VisionTower, TowerImage, OUT_HIDDEN};
use gb_cuda::{DevBuf, Stream};
use gb_vision::inkling2::Inkling2Preprocessing;
use gb_vision::preprocessor::ImagePreprocessor;
use std::sync::Arc;

/// The `<|content_image|>` marker the template renders before each image's placeholders; it stays a text token.
pub const IMAGE_MARKER_ID: u32 = 200_005;

/// The server's preprocessing for these options: no resize, an image of more than `o.max_image_tokens` cells refused.
pub fn image_preprocessor(o: &ServeOptions) -> Arc<dyn ImagePreprocessor> {
    Arc::new(Inkling2Preprocessing::new(o.max_image_tokens))
}

/// Refuse a pack whose `vision_config` is not the tower the kernels are built for, naming the first difference.
pub fn check_config(cfg: &Inkling2Config) -> Result<(), ModelError> {
    let v = &cfg.vision;
    let want = [
        ("hidden_size", v.hidden, tv::WIDTH),
        ("num_attention_heads", v.heads, tv::HEADS),
        ("mlp width", v.mlp, tv::MLP),
        ("native_patch_size", v.native_patch_size, tv::PATCH),
        ("adapter_merge_size", v.merge_size, tv::MERGE),
        ("projection_hidden_dim", v.projection_hidden, tv::PROJ_HIDDEN),
        ("posemb_grid_size", v.posemb_grid, tv::POS_GRID),
        ("text hidden_size", cfg.hidden, OUT_HIDDEN),
    ];
    for (name, got, built) in want {
        if got != built {
            return Err(ModelError::Config(format!("vision_inkling2 is built for {name} = {built}, the pack has {got}")));
        }
    }
    if v.layer_norm_eps != tv::LN_EPS {
        return Err(ModelError::Config(format!(
            "vision_inkling2 is built for layer_norm_eps 1e-5, the pack has {}",
            v.layer_norm_eps
        )));
    }
    Ok(())
}

/// Load the tower from the pack (rank 0) with scratch for one image of `max_tokens` tokens.
pub fn load_tower(pack: &Pack, cfg: &Inkling2Config, max_tokens: usize) -> Result<Inkling2VisionTower, ModelError> {
    check_config(cfg)?;
    let mut load = |name: &str, shape: &[usize]| pack.bf16(name, shape).map_err(|e| e.to_string());
    Inkling2VisionTower::load(&mut load, cfg.vision.layers, Inkling2VisionTower::rows_for(max_tokens, 1))
        .map_err(ModelError::Config)
}

/// One encoded image: bf16 `[tokens, OUT_HIDDEN]` rows in raster order of its cells, and the budget permit that holds their bytes on
/// rank 0 (a follower's copy holds none).
pub struct Inkling2ImageFeatures {
    pub rows: Vec<u16>,
    pub tokens: usize,
    /// The LM grid (rows, columns) of 40-pixel cells; `tokens == merged.0 * merged.1`.
    pub merged: (usize, usize),
    /// The image's cache-key material (`sched::image_content_hash`), what the engine's `ImageSpan::key` carries.
    pub key: u64,
    pub permit: Option<FeaturePermit>,
}

impl std::fmt::Debug for Inkling2ImageFeatures {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Inkling2ImageFeatures {{ tokens: {}, merged: {:?} }}", self.tokens, self.merged)
    }
}

impl Inkling2ImageFeatures {
    /// The features a follower rebuilds from the bytes rank 0 sent: checked against the grid.
    pub fn from_rows(rows: Vec<u16>, merged: (usize, usize), key: u64) -> Result<Self, ModelError> {
        let tokens = merged.0 * merged.1;
        if tokens == 0 || rows.len() != tokens * OUT_HIDDEN {
            return Err(ModelError::Request(format!(
                "{} feature values for a {} x {} grid of {OUT_HIDDEN}-wide rows",
                rows.len(),
                merged.0,
                merged.1
            )));
        }
        Ok(Self { rows, tokens, merged, key, permit: None })
    }
}

/// The part of one image span inside one prefill chunk: feature rows `src .. src + n` land on chunk rows `dst .. dst + n`.
#[derive(Clone, Debug)]
pub struct Inkling2Splice {
    pub feats: Arc<Inkling2ImageFeatures>,
    pub src: usize,
    pub dst: usize,
    pub n: usize,
}

impl Inkling2Splice {
    /// The whole span of an engine `ImageSpan` (prompt rows `span.start .. span.start + span.tokens`).
    pub fn from_span(span: &gb_engine::ImageSpan) -> Result<Self, ModelError> {
        let feats = Arc::clone(&span.features)
            .downcast::<Inkling2ImageFeatures>()
            .map_err(|_| ModelError::Request("an image span whose features are not Inkling 2's".into()))?;
        if feats.tokens != span.tokens || feats.merged != span.merged {
            return Err(ModelError::Request(format!(
                "an image span of {} tokens ({:?}) carries {} feature rows ({:?})",
                span.tokens, span.merged, feats.tokens, feats.merged
            )));
        }
        Ok(Self::whole(feats, span.start))
    }

    /// The whole span of `feats` starting at prompt row `start`.
    pub fn whole(feats: Arc<Inkling2ImageFeatures>, start: usize) -> Self {
        let n = feats.tokens;
        Self { feats, src: 0, dst: start, n }
    }

    /// The part of this splice inside rows `at .. end` (prompt rows for a whole span), with `dst` made relative to `at`; `None` when they
    /// do not meet.
    pub fn clip(&self, at: usize, end: usize) -> Option<Self> {
        let (lo, hi) = (self.dst.max(at), (self.dst + self.n).min(end));
        (lo < hi).then(|| Self { feats: Arc::clone(&self.feats), src: self.src + (lo - self.dst), dst: lo - at, n: hi - lo })
    }

    /// The bf16 rows this splice writes, `[n, OUT_HIDDEN]`.
    pub fn rows(&self) -> &[u16] {
        &self.feats.rows[self.src * OUT_HIDDEN..(self.src + self.n) * OUT_HIDDEN]
    }

    /// Whether `ids` (the chunk's tokens) hold the image placeholder on every row this splice writes.
    pub fn check_ids(&self, ids: &[u32]) -> Result<(), ModelError> {
        match ids.get(self.dst..self.dst + self.n) {
            Some(run) if run.iter().all(|&t| t == IMAGE_PAD_ID) => Ok(()),
            _ => Err(ModelError::Request(format!(
                "chunk rows {}..{} are not all <|unused_200054|> image placeholders",
                self.dst,
                self.dst + self.n
            ))),
        }
    }

    /// Write [`Self::rows`] over rows `dst .. dst + n` of `emb` (device bf16 `[rows, OUT_HIDDEN]`, the normed embeddings), queued on
    /// `st`: one host-to-device copy. The source is the features' host rows, which the span keeps alive until its request ends.
    pub fn write(&self, emb: &mut DevBuf, st: &Stream) -> Result<(), ModelError> {
        let (off, bytes) = (self.dst * OUT_HIDDEN * 2, self.n * OUT_HIDDEN * 2);
        if off + bytes > emb.bytes() {
            return Err(ModelError::Request(format!(
                "a splice of rows {}..{} past a {}-byte embedding buffer",
                self.dst,
                self.dst + self.n,
                emb.bytes()
            )));
        }
        let rows = self.rows();
        // SAFETY: `emb` has `off + bytes` bytes (checked) and `rows` is `bytes` readable bytes
        unsafe { st.memcpy_h2d_async(emb.ptr_at(off), rows.as_ptr().cast::<u8>(), bytes) }.map_err(ModelError::Cuda)
    }
}

/// The preprocessing's identity as a key: FNV-1a of `ImagePreprocessor::id()`.
pub fn preprocessing_key(id: &str) -> u64 {
    id.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ b as u64).wrapping_mul(0x0100_0000_01b3))
}

/// The tower as the server's image encoder (rank 0): one image at a time on its own stream, the rows back to the host.
pub struct Inkling2Encoder {
    tower: Inkling2VisionTower,
    st: Stream,
    budget: Arc<FeatureBudget>,
    preprocessing_key: u64,
    max_tokens: usize,
}

impl Inkling2Encoder {
    pub fn new(
        tower: Inkling2VisionTower,
        budget: Arc<FeatureBudget>,
        preprocessing_id: &str,
        max_tokens: usize,
    ) -> Result<Self, ModelError> {
        if Inkling2VisionTower::rows_for(max_tokens, 1) > tower.max_rows() {
            return Err(ModelError::Config(format!(
                "the tower's scratch holds {} rows, an image of {max_tokens} tokens needs more",
                tower.max_rows()
            )));
        }
        Ok(Self { tower, st: Stream::new()?, budget, preprocessing_key: preprocessing_key(preprocessing_id), max_tokens })
    }

    /// The most tokens one image may take.
    pub fn max_tokens(&self) -> usize {
        self.max_tokens
    }
}

impl ImageEncoder for Inkling2Encoder {
    fn encode(&mut self, pre: &gb_vision::Preprocessed) -> Result<EncodedImage, ModelError> {
        let (t, gh, gw) = pre.grid;
        let merge = tv::MERGE;
        if t != 1 || gh == 0 || gw == 0 || gh % merge != 0 || gw % merge != 0 || pre.patch_dim != tv::PATCH_K {
            return Err(ModelError::Request(format!(
                "an Inkling 2 image is a still of whole 2 x 2 patch cells of {} features, not grid {:?} of {}",
                tv::PATCH_K,
                pre.grid,
                pre.patch_dim
            )));
        }
        let merged = (gh / merge, gw / merge);
        let tokens = merged.0 * merged.1;
        if tokens > self.max_tokens {
            return Err(ModelError::Request(format!("the image is {tokens} tokens, over the cap of {}", self.max_tokens)));
        }
        let bytes = (tokens * OUT_HIDDEN * 2) as u64;
        let permit = self.budget.acquire(bytes).ok_or_else(|| {
            ModelError::Busy(format!(
                "the memory for image features is in use ({:.0} MiB free of {:.0} MiB, this image needs {:.0} MiB); retry shortly",
                self.budget.free() as f64 / 1048576.0,
                self.budget.total() as f64 / 1048576.0,
                bytes as f64 / 1048576.0
            ))
        })?;
        let rows = self.tower.encode_host(&[TowerImage { patches: &pre.patches, rows: merged.0, cols: merged.1 }], &self.st)?;
        let key = gb_sched::image_content_hash(pre.pixel_hash, pre.size.0 as u32, pre.size.1 as u32, self.preprocessing_key);
        Ok(EncodedImage {
            tokens,
            merged,
            features: Arc::new(Inkling2ImageFeatures { rows, tokens, merged, key, permit: Some(permit) }),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn feats(merged: (usize, usize)) -> Arc<Inkling2ImageFeatures> {
        let tokens = merged.0 * merged.1;
        let rows = (0..tokens * OUT_HIDDEN).map(|i| (i / OUT_HIDDEN) as u16).collect();
        Arc::new(Inkling2ImageFeatures::from_rows(rows, merged, 7).unwrap())
    }

    #[test]
    fn a_splice_clipped_to_chunks_covers_the_span_once_in_order() {
        let f = feats((2, 3));
        let whole = Inkling2Splice::whole(f, 10);
        // chunks of 4 prompt rows: rows 10..16 meet chunks [8,12), [12,16)
        let a = whole.clip(8, 12).unwrap();
        let b = whole.clip(12, 16).unwrap();
        assert!(whole.clip(0, 10).is_none() && whole.clip(16, 20).is_none());
        assert_eq!((a.src, a.dst, a.n, b.src, b.dst, b.n), (0, 2, 2, 2, 0, 4));
        let firsts: Vec<u16> = [a.rows(), b.rows()].iter().flat_map(|r| r.chunks_exact(OUT_HIDDEN).map(|row| row[0])).collect();
        assert_eq!(firsts, vec![0, 1, 2, 3, 4, 5]);
        let mut ids = vec![1u32; 4];
        ids[2..].fill(IMAGE_PAD_ID);
        assert!(a.check_ids(&ids).is_ok());
        ids[3] = IMAGE_MARKER_ID;
        assert!(a.check_ids(&ids).is_err());
    }

    #[test]
    fn a_follower_s_rows_are_checked_against_the_grid_and_a_span_against_its_features() {
        assert!(Inkling2ImageFeatures::from_rows(vec![0; 5 * OUT_HIDDEN], (2, 3), 0).is_err());
        let f = feats((1, 2));
        let span = gb_engine::ImageSpan { start: 3, tokens: 2, merged: (1, 2), features: f.clone(), key: 7 };
        let s = Inkling2Splice::from_span(&span).unwrap();
        assert_eq!((s.src, s.dst, s.n), (0, 3, 2));
        let wrong = gb_engine::ImageSpan { tokens: 3, merged: (1, 3), ..span.clone() };
        assert!(Inkling2Splice::from_span(&wrong).is_err());
        let alien = gb_engine::ImageSpan { features: Arc::new(5u8), ..span };
        assert!(Inkling2Splice::from_span(&alien).is_err());
    }
}
