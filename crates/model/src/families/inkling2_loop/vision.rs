//! The Mini's vision path on the serving side (the port spec section 5): the image preprocessing the server runs ([`image_preprocessor`],
//! `gb_vision::inkling2`: the same patch tensor as the Small's, a 40-pixel cell is one language-model token), the tower as the server's
//! image encoder ([`LoopEncoder`] over `gb_cuda::inkling2::vision`, its 6-bit EXL3 linears loaded from the pack), what an encoded image
//! is ([`LoopImageFeatures`]) and the splice that puts it into a prefill chunk ([`LoopSplice`]).
//!
//! The tower is the Small's unchanged except that its linears are dense EXL3 groups and its projector ends at the text width
//! ([`gb_cuda::inkling2::vision::Inkling2VisionTower::load_exl3`]): a feature row is 2,304 wide here, 4,608 there.
//!
//! # The token stream
//!
//! The chat template renders an image part as `<|content_image|><|unused_200054|>`; the server's expansion repeats the placeholder to
//! `rows x cols` = [`ImagePlan::tokens`](gb_vision::preprocessor::ImagePlan) copies of [`IMAGE_PAD_ID`] (200054), where `rows = ceil(H / 40)` and
//! `cols = ceil(W / 40)` of the image as decoded (no resize: the processor pads to whole cells, `processor_config.json` `size` 40 x 40).
//! The marker `<|content_image|>` (200005) stays a text token. The engine's `ImageSpan` for the image starts at the first 200054 and is
//! `tokens` long; its `features` are a [`LoopImageFeatures`]. A request's image-token count is planned from the preprocessor alone
//! (`ImagePreprocessor::plan`, from the image's size) and equals HF's `image_grid_thw.prod()` (tested against the reference on the
//! fixture images).
//!
//! # The splice contract (what the forward calls)
//!
//! The 200054 rows take the projector's rows **in place of their normed text embeddings** (spec 5, [HFL] `modeling:1591-1610, 1694`):
//! the forward computes `embed_norm(embed(ids))` for every row of the chunk as usual (bf16 `[rows, 2304]`, the hidden stream's first
//! value), then, for each span overlapping the chunk, calls
//!
//! ```text
//! LoopSplice::from_span(&span)?                // once per ImageSpan (downcasts its features, checks the count)
//!     .clip(chunk_start, chunk_end)            // the part of the span inside prompt rows [chunk_start, chunk_end), or None
//!     .map(|s| s.write(&mut emb, &st))         // H2D copy of s.n bf16 rows over emb rows s.dst .. s.dst + s.n (row stride 2304)
//! ```
//!
//! `s.dst` is chunk-relative, the rows are contiguous ([`LoopSplice::rows`]: feature rows `s.src .. s.src + s.n` in raster order of the
//! image's 40-pixel cells), and nothing else of the chunk changes. The values are bf16 exactly as the tower produced them; the AttnRes
//! partial of the first visit, the block sources and everything downstream see them like any other embedding row.
//! [`LoopSplice::check_ids`] verifies the chunk's ids carry 200054 where the splice writes.
//!
//! One rank (TP1): the encoder runs on the same device as the engine, on its own stream, and the rows come back to the host (the span keeps
//! them until its request ends, so a prefix-cache hit or a chunked prefill re-splices the same bits).

use super::config::{Inkling2LoopConfig, IMAGE_PAD_ID};
use crate::error::ModelError;
use crate::families::inkling2::vision::preprocessing_key;
use crate::pack::Pack;
use crate::serve::{EncodedImage, FeatureBudget, FeaturePermit, ImageEncoder, ServeOptions};
use gb_cuda::inkling2::vision::{self as tv, BiasMode, Inkling2VisionTower, TowerImage};
use gb_cuda::{DevBuf, Stream};
use gb_vision::inkling2::Inkling2Preprocessing;
use gb_vision::preprocessor::ImagePreprocessor;
use std::sync::Arc;

/// The `<|content_image|>` marker the template renders before each image's placeholders; it stays a text token.
pub const IMAGE_MARKER_ID: u32 = 200_005;

/// How the tower's BF16 biases reach the activations: exactly as stored, added in fp32 by the post kernels (see the `kernels-vision`
/// record: of the pack's 211,968 bias values 3 are not exact in fp16, and the exact path costs nothing).
pub const BIAS_MODE: BiasMode = BiasMode::Exact;

/// The server's preprocessing for these options: no resize, an image of more than `o.max_image_tokens` cells refused.
pub fn image_preprocessor(o: &ServeOptions) -> Arc<dyn ImagePreprocessor> {
    Arc::new(Inkling2Preprocessing::new(o.max_image_tokens))
}

/// Refuse a pack whose `vision_config` is not the tower the kernels are built for, naming the first difference.
pub fn check_config(cfg: &Inkling2LoopConfig) -> Result<(), ModelError> {
    let v = &cfg.vision;
    let want = [
        ("hidden_size", v.hidden, tv::WIDTH),
        ("num_attention_heads", v.heads, tv::HEADS),
        ("mlp width", v.mlp, tv::MLP),
        ("native_patch_size", v.native_patch_size, tv::PATCH),
        ("adapter_merge_size", v.merge_size, tv::MERGE),
        ("projection_hidden_dim", v.projection_hidden, tv::PROJ_HIDDEN),
        ("posemb_grid_size", v.posemb_grid, tv::POS_GRID),
        ("patch features", v.patch_features(), tv::PATCH_K),
        ("text_hidden_size", v.text_hidden, cfg.hidden),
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
    if v.layers == 0 {
        return Err(ModelError::Config("vision_config.num_hidden_layers is 0".into()));
    }
    Ok(())
}

/// Load the tower from the pack with scratch for one image of `max_tokens` tokens: the plain tensors (patch embedding, positions, CLS,
/// norms, layer scales) as stored and every linear as its EXL3 group (`bias`: [`BIAS_MODE`] unless a test asks otherwise).
pub fn load_tower(
    pack: &Pack,
    cfg: &Inkling2LoopConfig,
    max_tokens: usize,
    bias: BiasMode,
) -> Result<Inkling2VisionTower, ModelError> {
    check_config(cfg)?;
    let mut plain = |name: &str, shape: &[usize]| pack.bf16(name, shape).map_err(|e| e.to_string());
    let mut group = |name: &str| pack.group(name).map_err(|e| e.to_string());
    Inkling2VisionTower::load_exl3(
        &mut plain,
        &mut group,
        cfg.vision.layers,
        Inkling2VisionTower::rows_for(max_tokens, 1),
        cfg.vision.text_hidden,
        bias,
    )
    .map_err(ModelError::Config)
}

/// One encoded image: bf16 `[tokens, hidden]` rows in raster order of its cells, and the budget permit that holds their bytes (a
/// rebuilt copy holds none).
pub struct LoopImageFeatures {
    pub rows: Vec<u16>,
    pub tokens: usize,
    /// Width of a row (the text hidden size, 2,304).
    pub hidden: usize,
    /// The LM grid (rows, columns) of 40-pixel cells; `tokens == merged.0 * merged.1`.
    pub merged: (usize, usize),
    /// The image's cache-key material (`sched::image_content_hash`), what the engine's `ImageSpan::key` carries.
    pub key: u64,
    pub permit: Option<FeaturePermit>,
}

impl std::fmt::Debug for LoopImageFeatures {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "LoopImageFeatures {{ tokens: {}, merged: {:?}, hidden: {} }}", self.tokens, self.merged, self.hidden)
    }
}

impl LoopImageFeatures {
    /// Features from host rows, checked against the grid and the width.
    pub fn from_rows(rows: Vec<u16>, merged: (usize, usize), hidden: usize, key: u64) -> Result<Self, ModelError> {
        let tokens = merged.0 * merged.1;
        if tokens == 0 || rows.len() != tokens * hidden {
            return Err(ModelError::Request(format!(
                "{} feature values for a {} x {} grid of {hidden}-wide rows",
                rows.len(),
                merged.0,
                merged.1
            )));
        }
        Ok(Self { rows, tokens, hidden, merged, key, permit: None })
    }
}

/// The part of one image span inside one prefill chunk: feature rows `src .. src + n` land on chunk rows `dst .. dst + n`.
#[derive(Clone, Debug)]
pub struct LoopSplice {
    pub feats: Arc<LoopImageFeatures>,
    pub src: usize,
    pub dst: usize,
    pub n: usize,
}

impl LoopSplice {
    /// The whole span of an engine `ImageSpan` (prompt rows `span.start .. span.start + span.tokens`).
    pub fn from_span(span: &gb_engine::ImageSpan) -> Result<Self, ModelError> {
        let feats = Arc::clone(&span.features)
            .downcast::<LoopImageFeatures>()
            .map_err(|_| ModelError::Request("an image span whose features are not Inkling 2 Mini's".into()))?;
        if feats.tokens != span.tokens || feats.merged != span.merged {
            return Err(ModelError::Request(format!(
                "an image span of {} tokens ({:?}) carries {} feature rows ({:?})",
                span.tokens, span.merged, feats.tokens, feats.merged
            )));
        }
        Ok(Self::whole(feats, span.start))
    }

    /// The whole span of `feats` starting at prompt row `start`.
    pub fn whole(feats: Arc<LoopImageFeatures>, start: usize) -> Self {
        let n = feats.tokens;
        Self { feats, src: 0, dst: start, n }
    }

    /// The part of this splice inside rows `at .. end` (prompt rows for a whole span), with `dst` made relative to `at`; `None` when they
    /// do not meet.
    pub fn clip(&self, at: usize, end: usize) -> Option<Self> {
        let (lo, hi) = (self.dst.max(at), (self.dst + self.n).min(end));
        (lo < hi).then(|| Self { feats: Arc::clone(&self.feats), src: self.src + (lo - self.dst), dst: lo - at, n: hi - lo })
    }

    /// The bf16 rows this splice writes, `[n, hidden]`.
    pub fn rows(&self) -> &[u16] {
        let h = self.feats.hidden;
        &self.feats.rows[self.src * h..(self.src + self.n) * h]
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

    /// Write [`Self::rows`] over rows `dst .. dst + n` of `emb` (device bf16 `[rows, hidden]`, the normed embeddings), queued on `st`: one
    /// host-to-device copy. The source is the features' host rows, which the span keeps alive until its request ends.
    pub fn write(&self, emb: &mut DevBuf, st: &Stream) -> Result<(), ModelError> {
        let h = self.feats.hidden;
        let (off, bytes) = (self.dst * h * 2, self.n * h * 2);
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

/// The tower as the server's image encoder: one image at a time on its own stream, the rows back to the host.
pub struct LoopEncoder {
    tower: Inkling2VisionTower,
    st: Stream,
    budget: Arc<FeatureBudget>,
    preprocessing_key: u64,
    max_tokens: usize,
}

impl LoopEncoder {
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
        // non-blocking: the tower's copies are stream-ordered (never the legacy default stream), so an encode on a blocking-pool thread cannot stall the
        // engine thread's decode windows (inkling2_loop_stall.rs: 2.9 s of one window during a 3.2 s encode with a blocking stream)
        Ok(Self { tower, st: Stream::new_nonblocking()?, budget, preprocessing_key: preprocessing_key(preprocessing_id), max_tokens })
    }

    /// Load the tower from the pack and wrap it: the preprocessing of `o` names the cache key, `o.max_image_tokens` sizes the scratch.
    pub fn from_pack(
        pack: &Pack,
        cfg: &Inkling2LoopConfig,
        o: &ServeOptions,
        budget: Arc<FeatureBudget>,
    ) -> Result<Self, ModelError> {
        let tower = load_tower(pack, cfg, o.max_image_tokens, BIAS_MODE)?;
        let id = Inkling2Preprocessing::new(o.max_image_tokens).id();
        Self::new(tower, budget, &id, o.max_image_tokens)
    }

    /// The most tokens one image may take.
    pub fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    /// Bytes of scratch the tower allocated (for the memory plan's check against its estimate).
    pub fn scratch_allocated(&self) -> usize {
        self.tower.scratch_allocated()
    }
}

impl ImageEncoder for LoopEncoder {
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
        let hidden = self.tower.out_hidden();
        let bytes = (tokens * hidden * 2) as u64;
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
            features: Arc::new(LoopImageFeatures { rows, tokens, hidden, merged, key, permit: Some(permit) }),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::families::inkling2_loop::config::tests::cfg;

    const H: usize = 2304;

    fn feats(merged: (usize, usize)) -> Arc<LoopImageFeatures> {
        let tokens = merged.0 * merged.1;
        let rows = (0..tokens * H).map(|i| (i / H) as u16).collect();
        Arc::new(LoopImageFeatures::from_rows(rows, merged, H, 7).unwrap())
    }

    #[test]
    fn a_splice_clipped_to_chunks_covers_the_span_once_in_order() {
        let f = feats((2, 3));
        let whole = LoopSplice::whole(f, 10);
        // chunks of 4 prompt rows: rows 10..16 meet chunks [8,12), [12,16)
        let a = whole.clip(8, 12).unwrap();
        let b = whole.clip(12, 16).unwrap();
        assert!(whole.clip(0, 10).is_none() && whole.clip(16, 20).is_none());
        assert_eq!((a.src, a.dst, a.n, b.src, b.dst, b.n), (0, 2, 2, 2, 0, 4));
        let firsts: Vec<u16> = [a.rows(), b.rows()].iter().flat_map(|r| r.chunks_exact(H).map(|row| row[0])).collect();
        assert_eq!(firsts, vec![0, 1, 2, 3, 4, 5]);
        assert_eq!(a.rows().len(), 2 * H);
        let mut ids = vec![1u32; 4];
        ids[2..].fill(IMAGE_PAD_ID);
        assert!(a.check_ids(&ids).is_ok());
        ids[3] = IMAGE_MARKER_ID;
        assert!(a.check_ids(&ids).is_err());
    }

    #[test]
    fn rows_are_checked_against_the_grid_and_a_span_against_its_features() {
        assert!(LoopImageFeatures::from_rows(vec![0; 5 * H], (2, 3), H, 0).is_err());
        // a Small-width row (4,608) is not a Mini row
        assert!(LoopImageFeatures::from_rows(vec![0; 6 * 4608], (2, 3), H, 0).is_err());
        let f = feats((1, 2));
        let span = gb_engine::ImageSpan { start: 3, tokens: 2, merged: (1, 2), features: f.clone(), key: 7 };
        let s = LoopSplice::from_span(&span).unwrap();
        assert_eq!((s.src, s.dst, s.n), (0, 3, 2));
        let wrong = gb_engine::ImageSpan { tokens: 3, merged: (1, 3), ..span.clone() };
        assert!(LoopSplice::from_span(&wrong).is_err());
        let alien = gb_engine::ImageSpan { features: Arc::new(5u8), ..span };
        assert!(LoopSplice::from_span(&alien).is_err());
    }

    #[test]
    fn the_pack_s_config_is_the_tower_the_kernels_are_built_for() {
        let c = cfg();
        check_config(&c).unwrap();
        assert_eq!((c.vision.text_hidden, c.vision.layers, c.vision.hidden), (2304, 23, 1024));
        let mut bad = c.clone();
        bad.vision.mlp = 2048;
        assert!(check_config(&bad).unwrap_err().to_string().contains("mlp width = 4096"));
        let mut bad = c.clone();
        bad.vision.layer_norm_eps = 1e-6;
        assert!(check_config(&bad).is_err());
        let mut bad = c;
        bad.vision.text_hidden = 4608;
        assert!(check_config(&bad).is_err());
    }

    #[test]
    fn a_request_s_image_tokens_are_planned_from_the_preprocessor() {
        let pre = Inkling2Preprocessing::new(4096);
        // the fixture sizes: ceil(H / 40) x ceil(W / 40)
        for ((w, h), (rows, cols)) in [((333, 517), (13, 9)), ((480, 320), (8, 12)), ((300, 220), (6, 8)), ((150, 1000), (25, 4))]
        {
            let p = pre.plan(w, h).unwrap();
            assert_eq!((p.tokens, p.grid), (rows * cols, (1, 2 * rows, 2 * cols)), "{w}x{h}");
        }
    }
}
