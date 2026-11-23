//! Inkling 2 Mini (`Inkling2LoopForConditionalGeneration`, model type `inkling2_loop`): the pack's `config.json`, read into typed
//! fields with strict validation.
//!
//! The text model, as far as the engine is concerned (the port spec in the lab notes, sections 1-3):
//!
//! * **24 layers of weights, 48 layer visits.** Layers `core_start..core_end` (6..18, `loop_config`) run `num_passes` (3) times
//!   with the same weights; the visit order and each visit's KV, ring and conv state are [`super::schedule`]'s. Every layer is
//!   grouped-query attention (24 query / 8 KV heads at head dim 128) followed by a 128-expert top-8 MoE with no shared expert.
//!   20 layers (`local_layer_ids`) attend over a 1,024-token sliding window; the other 4 (5, 11, 17, 23) are global, which is
//!   8 global visits. **No RoPE** in the target: position enters through a learned relative-distance bias (`d_rel` 16 over
//!   `rel_extent` 1,024), log-scaling of q and r, and the masks.
//! * The residual stream is a block attention residual ("AttnRes") whose blocks close at the layers `l % n_layers_per_attn_res_block
//!   == 0`: a property of the 24 layers, not of the visits ([`AttnResConfig`]).
//! * A 3-layer block drafter (`mtp_config`, `mtp.safetensors`) whose `target_layer_ids` are **visit** indices: each id below the
//!   visit count taps the partial block entering that visit, the last one (the visit count) is the final norm's output.
//! * A 23-block PE-style vision tower (`vision_config`) whose projector emits the text width.
//! * `quantization_config` names only the method: every EXL3 tensor's width and codebook is read from its own trellis shape and
//!   marker (the pack mixes 4, 5 and 6 bits), never from the config.
//!
//! Every key of every section is read: a key this parser does not know is refused by name (a future pack with a new switch must be
//! looked at, not silently served), and every switch whose other value changes the arithmetic (`q_bias`, `use_value_norm_no_gamma`,
//! `is_varloop`, ...) is refused by name at any value but the one the family implements.

use crate::family::{Ffn, LayerSpec, Mixer, Residual};
use serde_json::{Map, Value};
use std::path::Path;

/// The `architectures[0]` this family accepts.
pub const ARCH: &str = "Inkling2LoopForConditionalGeneration";
/// The `model_type` this family accepts when a config has no `architectures`.
pub const MODEL_TYPE: &str = "inkling2_loop";
/// `text_config.model_type`.
pub const TEXT_MODEL_TYPE: &str = "inkling2_loop_text";
/// `vision_config.model_type`.
pub const VISION_MODEL_TYPE: &str = "inkling2_vision";

/// Top-level keys of `config.json`.
pub const KNOWN_TOP_KEYS: &[&str] =
    &["architectures", "model_type", "eos_token_id", "text_config", "vision_config", "mtp_config", "quantization_config"];

/// Every key of `text_config`.
pub const KNOWN_TEXT_KEYS: &[&str] = &[
    "model_type",
    "model_max_length",
    "torch_dtype",
    "hidden_size",
    "num_hidden_layers",
    "vocab_size",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "d_rel",
    "rel_extent",
    "q_bias",
    "o_bias",
    "log_scaling_n_floor",
    "log_scaling_alpha",
    "rms_norm_eps",
    "use_value_norm_no_gamma",
    "qk_l2_clip_threshold",
    "rel_l2_clip_threshold",
    "local_layer_ids",
    "sconv_kernel_size",
    "unpadded_vocab_size",
    "final_logit_softcapping",
    "swa_head_dim",
    "swa_num_attention_heads",
    "swa_num_key_value_heads",
    "sliding_window_size",
    "n_layers_per_attn_res_block",
    "attn_res_normalize_values",
    "n_routed_experts",
    "num_experts_per_tok",
    "n_shared_experts",
    "intermediate_size",
    "mlp_gate_softcap",
    "mlp_up_softcap",
    "route_scale",
    "use_gate_bias",
    "loop_config",
];

/// Every key of `text_config.loop_config`.
pub const KNOWN_LOOP_KEYS: &[&str] = &["core_start", "core_end", "num_passes", "gate_rank", "is_varloop"];

/// Every key of `vision_config`.
pub const KNOWN_VISION_KEYS: &[&str] = &[
    "model_type",
    "text_hidden_size",
    "temporal_patch_size",
    "native_patch_size",
    "adapter_merge_size",
    "projection_hidden_dim",
    "projector_bias",
    "hidden_size",
    "num_hidden_layers",
    "num_attention_heads",
    "mlp_ratio",
    "posemb_grid_size",
    "layer_norm_eps",
];

/// Every key of `mtp_config`.
pub const KNOWN_MTP_KEYS: &[&str] = &[
    "hidden_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "intermediate_size",
    "max_position_embeddings",
    "torch_dtype",
    "q_bias",
    "o_bias",
    "rms_norm_eps",
    "rope_theta",
    "local_layer_ids",
    "sliding_window_size",
    "block_size",
    "markov_rank",
    "markov_head_type",
    "target_layer_ids",
];

/// Every key of `quantization_config`: the method only (each tensor carries its own width and codebook).
pub const KNOWN_QUANT_KEYS: &[&str] = &["quant_method"];

/// The image placeholder the processor expands `<|content_image|>` into, one per language-model token
/// (`processor_config.json` `image_token` = `<|unused_200054|>`, id 200054 in `tokenizer_config.json`).
pub const IMAGE_PAD_ID: u32 = 200_054;

/// The block attention residual.
#[derive(Clone, Debug, PartialEq)]
pub struct AttnResConfig {
    /// Layers per completed block (`n_layers_per_attn_res_block`): a block closes at every layer `l` with `l % block == 0`.
    pub block: usize,
}

/// The loop over the middle layers (`text_config.loop_config`).
#[derive(Clone, Debug, PartialEq)]
pub struct LoopConfig {
    /// First looped layer.
    pub core_start: usize,
    /// One past the last looped layer.
    pub core_end: usize,
    /// Times the core runs (1 would be no loop).
    pub passes: usize,
    /// Rank of the controllers' low-rank `down` projection.
    pub gate_rank: usize,
}

impl LoopConfig {
    /// Layers in the looped core.
    pub fn core_layers(&self) -> usize {
        self.core_end - self.core_start
    }
}

/// The block drafter (`mtp_config`, weights in `mtp.safetensors`).
#[derive(Clone, Debug, PartialEq)]
pub struct MtpConfig {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub intermediate: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f64,
    /// Sliding-window draft layers; the rest are global (layer 1 in this pack).
    pub local_layer_ids: Vec<usize>,
    pub window: usize,
    /// Anchor plus `block_size - 1` mask rows: the drafted tokens per step.
    pub block_size: usize,
    pub markov_rank: usize,
    /// **Visit** indices of the target's 48-visit schedule whose input partial block feeds the drafter; the last entry equals the
    /// visit count and means the final-norm output.
    pub target_layer_ids: Vec<usize>,
}

impl MtpConfig {
    pub fn global_layer_ids(&self) -> Vec<usize> {
        (0..self.layers).filter(|l| !self.local_layer_ids.contains(l)).collect()
    }
    /// Tokens drafted per step.
    pub fn draft_tokens(&self) -> usize {
        self.block_size - 1
    }
}

/// The vision tower (`vision_config`).
#[derive(Clone, Debug, PartialEq)]
pub struct VisionConfig {
    /// The width of the embeddings the projector hands the language model (`text_hidden_size`).
    pub text_hidden: usize,
    pub temporal_patch_size: usize,
    /// Pixels per side of one native patch (20).
    pub native_patch_size: usize,
    /// Native patches per side folded into one language-model token (2).
    pub merge_size: usize,
    pub projection_hidden: usize,
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub mlp: usize,
    pub posemb_grid: usize,
    pub layer_norm_eps: f32,
}

impl VisionConfig {
    pub fn head_dim(&self) -> usize {
        self.hidden / self.heads
    }
    /// The flattened native patch: `3 x patch x patch` pixels (1,200).
    pub fn patch_features(&self) -> usize {
        3 * self.native_patch_size * self.native_patch_size
    }
    /// The projector's input: `merge^2` native patches concatenated (4,096).
    pub fn merged_width(&self) -> usize {
        self.merge_size * self.merge_size * self.hidden
    }
}

/// The Mini's hidden width, expert count and expert width: the MoE and mix kernels are built for these (the `kernels-moe` and `kernels-dense`
/// records).
pub const MINI_HIDDEN: usize = 2304;
pub const MINI_EXPERTS: usize = 128;
pub const MINI_MOE_INTERMEDIATE: usize = 1152;
/// The clips `inkling2_attn.cu` hard-codes (`QK_CLIP = sqrt(512)`, `REL_CLIP = 8`), as the f32 the kernels consume.
pub const QK_L2_CLIP: f32 = 22.627416997969522;
pub const REL_L2_CLIP: f32 = 8.0;
/// `<|content_model_end_sampling|>`, the pack's `eos_token_id` (the port spec section 7).
pub const END_SAMPLING_ID: u32 = 200_006;

#[derive(Clone, Debug, PartialEq)]
pub struct Inkling2LoopConfig {
    pub eos_token_id: u32,
    pub model_max_length: usize,
    pub hidden: usize,
    /// Layers of weights (24); the schedule runs [`Self::visits`] of them.
    pub layers: usize,
    /// Rows of the embedding and unembedding tables (padded).
    pub vocab: usize,
    /// Rows that are real tokens; logits beyond are dropped.
    pub unpadded_vocab: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub d_rel: usize,
    pub rel_extent: usize,
    // The scalar constants of the fp32 arithmetic, held as the f32 the kernels consume: serde_json's float parse can land one f64 ulp
    // off the decimal (22.627416997969522 reads as ...952), and rounding to f32 is where the value is defined.
    pub log_scaling_n_floor: f32,
    pub log_scaling_alpha: f32,
    pub rms_norm_eps: f32,
    pub qk_l2_clip: f32,
    pub rel_l2_clip: f32,
    /// Sliding-window layers, ascending; every other layer is global.
    pub local_layer_ids: Vec<usize>,
    pub sliding_window: usize,
    pub sconv_kernel: usize,
    pub final_logit_softcap: f32,
    pub attn_res: AttnResConfig,
    pub loop_cfg: LoopConfig,
    pub experts: usize,
    pub experts_per_tok: usize,
    pub moe_intermediate: usize,
    pub mlp_gate_softcap: f32,
    pub mlp_up_softcap: f32,
    pub route_scale: f32,
    pub mtp: MtpConfig,
    pub vision: VisionConfig,
}

/// Field access on one section that names the section and the key in every error.
struct Section<'a> {
    name: &'static str,
    map: &'a Map<String, Value>,
}

impl<'a> Section<'a> {
    fn of(root: &'a Value, name: &'static str, known: &[&str]) -> Result<Self, String> {
        Self::open(root.get(name), name, known)
    }
    /// The object under `key` of this section, reported as `name`.
    fn nested(&self, key: &str, name: &'static str, known: &[&str]) -> Result<Section<'a>, String> {
        Self::open(self.map.get(key), name, known)
    }
    fn open(value: Option<&'a Value>, name: &'static str, known: &[&str]) -> Result<Self, String> {
        let map = value.and_then(Value::as_object).ok_or_else(|| format!("config.json: `{name}` is missing or not an object"))?;
        let s = Section { name, map };
        s.refuse_unknown(known)?;
        Ok(s)
    }
    fn refuse_unknown(&self, known: &[&str]) -> Result<(), String> {
        let unknown: Vec<&str> = self.map.keys().map(String::as_str).filter(|k| !known.contains(k)).collect();
        if unknown.is_empty() {
            Ok(())
        } else {
            Err(format!("config.json: `{}` has keys this family does not implement: {}", self.name, unknown.join(", ")))
        }
    }
    fn get(&self, k: &str) -> Result<&'a Value, String> {
        self.map.get(k).ok_or_else(|| format!("config.json: `{}.{k}` is missing", self.name))
    }
    fn usize(&self, k: &str) -> Result<usize, String> {
        self.get(k)?
            .as_u64()
            .map(|v| v as usize)
            .ok_or_else(|| format!("config.json: `{}.{k}` is not a non-negative integer", self.name))
    }
    fn positive(&self, k: &str) -> Result<usize, String> {
        match self.usize(k)? {
            0 => Err(format!("config.json: `{}.{k}` is 0", self.name)),
            v => Ok(v),
        }
    }
    fn f64(&self, k: &str) -> Result<f64, String> {
        self.get(k)?.as_f64().ok_or_else(|| format!("config.json: `{}.{k}` is not a number", self.name))
    }
    /// A finite number, rounded to the f32 the fp32 kernels use.
    fn f32(&self, k: &str) -> Result<f32, String> {
        let v = self.f64(k)? as f32;
        if !v.is_finite() {
            return Err(format!("config.json: `{}.{k}` does not fit an f32", self.name));
        }
        Ok(v)
    }
    fn bool(&self, k: &str) -> Result<bool, String> {
        self.get(k)?.as_bool().ok_or_else(|| format!("config.json: `{}.{k}` is not a boolean", self.name))
    }
    fn str(&self, k: &str) -> Result<&'a str, String> {
        self.get(k)?.as_str().ok_or_else(|| format!("config.json: `{}.{k}` is not a string", self.name))
    }
    /// A switch the family implements at one value only.
    fn require_bool(&self, k: &str, want: bool) -> Result<(), String> {
        let got = self.bool(k)?;
        if got != want {
            return Err(format!("config.json: `{}.{k}` = {got} is not supported (this family implements {want})", self.name));
        }
        Ok(())
    }
    fn require_str(&self, k: &str, want: &str) -> Result<(), String> {
        let got = self.str(k)?;
        if got != want {
            return Err(format!("config.json: `{}.{k}` = {got:?} is not supported (this family implements {want:?})", self.name));
        }
        Ok(())
    }
    fn ids(&self, k: &str) -> Result<Vec<usize>, String> {
        let a = self.get(k)?.as_array().ok_or_else(|| format!("config.json: `{}.{k}` is not a list", self.name))?;
        let v: Vec<usize> = a
            .iter()
            .map(|x| {
                x.as_u64().map(|v| v as usize).ok_or_else(|| format!("config.json: `{}.{k}` holds a non-integer", self.name))
            })
            .collect::<Result<_, _>>()?;
        if v.windows(2).any(|w| w[0] >= w[1]) {
            return Err(format!("config.json: `{}.{k}` is not strictly ascending", self.name));
        }
        Ok(v)
    }
}

impl Inkling2LoopConfig {
    /// The config against what the kernels are built for, refused by name with both values: the target's geometry (24 query heads over
    /// 8 KV heads of 128, 16 relative-bias dims over 1,024, hidden 2,304, 128 experts of 1,152 taking 8, the 201,024-row padded vocabulary)
    /// and the scalar constants the kernels hard-code (the log scaling `n_floor` and `alpha`, the q/k and relative L2 clips, the expert
    /// activation caps, the final logit softcap, the unpadded vocabulary, and the id of the end-of-sampling token). `parse` reads every
    /// one of these keys and validates its shape; this is where a value the arithmetic cannot take is refused, before any weight is read.
    pub fn check_kernel_constants(&self) -> Result<(), String> {
        use gb_cuda::inkling2 as k;
        use gb_cuda::inkling2_attn as a;
        fn int(name: &str, got: usize, built: usize) -> Result<(), String> {
            if got != built {
                return Err(format!("`{name}` is {got}: the Inkling 2 Mini kernels are built for {built}"));
            }
            Ok(())
        }
        fn float(name: &str, got: f32, built: f32) -> Result<(), String> {
            if got != built {
                return Err(format!("`{name}` is {got}: the Inkling 2 Mini kernels are built for {built}"));
            }
            Ok(())
        }
        int("num_attention_heads", self.heads, a::Shape::MINI.nq)?;
        int("num_key_value_heads", self.kv_heads, a::Shape::MINI.nkv)?;
        int("head_dim", self.head_dim, a::HEAD_DIM)?;
        int("d_rel", self.d_rel, a::D_REL)?;
        int("rel_extent", self.rel_extent, a::REL_EXTENT)?;
        int("hidden_size", self.hidden, MINI_HIDDEN)?;
        int("n_routed_experts", self.experts, MINI_EXPERTS)?;
        int("num_experts_per_tok", self.experts_per_tok, k::TOPK)?;
        int("moe_intermediate_size", self.moe_intermediate, MINI_MOE_INTERMEDIATE)?;
        int("vocab_size", self.vocab, k::VOCAB_PADDED)?;
        int("unpadded_vocab_size", self.unpadded_vocab, k::VOCAB_VALID)?;
        float("log_scaling_n_floor", self.log_scaling_n_floor, a::Shape::MINI.log_floor as f32)?;
        float("log_scaling_alpha", self.log_scaling_alpha, a::Shape::MINI.log_alpha as f32)?;
        float("qk_l2_clip_threshold", self.qk_l2_clip, QK_L2_CLIP)?;
        float("rel_l2_clip_threshold", self.rel_l2_clip, REL_L2_CLIP)?;
        float("final_logit_softcapping", self.final_logit_softcap, k::LOGIT_CAP)?;
        float("mlp_gate_softcap", self.mlp_gate_softcap, k::GATE_CAP)?;
        float("mlp_up_softcap", self.mlp_up_softcap, k::UP_CAP)?;
        float("route_scale", self.route_scale, k::ROUTE_SCALE)?;
        if self.eos_token_id != END_SAMPLING_ID {
            return Err(format!(
                "`eos_token_id` is {}: the chat format stops on <|content_model_end_sampling|> ({END_SAMPLING_ID})",
                self.eos_token_id
            ));
        }
        Ok(())
    }

    pub fn from_dir(dir: &Path) -> Result<Self, String> {
        let path = dir.join("config.json");
        let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let root: Value = serde_json::from_str(&text).map_err(|e| format!("config.json: {e}"))?;
        Self::from_json(&root)
    }

    /// Parse and validate. Every key is read; an unknown key, a missing key and an unsupported value are each refused by name.
    pub fn from_json(root: &Value) -> Result<Self, String> {
        let top = root.as_object().ok_or("config.json: not an object")?;
        Section { name: "config.json", map: top }.refuse_unknown(KNOWN_TOP_KEYS)?;
        let arch = root.get("architectures").and_then(Value::as_array).and_then(|a| a.first()).and_then(Value::as_str);
        if arch.is_some_and(|a| a != ARCH) {
            return Err(format!("config.json: architectures[0] is {:?}, this family is {ARCH}", arch.unwrap_or_default()));
        }
        let model_type = root.get("model_type").and_then(Value::as_str);
        if model_type.is_some_and(|m| m != MODEL_TYPE) {
            return Err(format!(
                "config.json: model_type is {:?}, this family is {MODEL_TYPE:?}",
                model_type.unwrap_or_default()
            ));
        }
        let eos_token_id = root
            .get("eos_token_id")
            .and_then(Value::as_u64)
            .and_then(|v| u32::try_from(v).ok())
            .ok_or("config.json: `eos_token_id` is missing or not a token id")?;

        let t = Section::of(root, "text_config", KNOWN_TEXT_KEYS)?;
        t.require_str("model_type", TEXT_MODEL_TYPE)?;
        t.require_str("torch_dtype", "bfloat16")?;
        t.require_bool("q_bias", false)?;
        t.require_bool("o_bias", false)?;
        t.require_bool("use_value_norm_no_gamma", true)?;
        t.require_bool("attn_res_normalize_values", true)?;
        t.require_bool("use_gate_bias", true)?;
        if t.usize("n_shared_experts")? != 0 {
            return Err(format!(
                "config.json: `text_config.n_shared_experts` = {} is not supported (this family has no shared expert)",
                t.usize("n_shared_experts")?
            ));
        }
        let lp = t.nested("loop_config", "text_config.loop_config", KNOWN_LOOP_KEYS)?;
        lp.require_bool("is_varloop", false)?;
        let loop_cfg = LoopConfig {
            core_start: lp.usize("core_start")?,
            core_end: lp.positive("core_end")?,
            passes: lp.positive("num_passes")?,
            gate_rank: lp.positive("gate_rank")?,
        };
        let mtp = parse_mtp(&Section::of(root, "mtp_config", KNOWN_MTP_KEYS)?)?;
        let vision = parse_vision(&Section::of(root, "vision_config", KNOWN_VISION_KEYS)?)?;
        Section::of(root, "quantization_config", KNOWN_QUANT_KEYS)?.require_str("quant_method", "exl3")?;
        let cfg = Self {
            eos_token_id,
            model_max_length: t.positive("model_max_length")?,
            hidden: t.positive("hidden_size")?,
            layers: t.positive("num_hidden_layers")?,
            vocab: t.positive("vocab_size")?,
            unpadded_vocab: t.positive("unpadded_vocab_size")?,
            heads: t.positive("num_attention_heads")?,
            kv_heads: t.positive("num_key_value_heads")?,
            head_dim: t.positive("head_dim")?,
            d_rel: t.positive("d_rel")?,
            rel_extent: t.positive("rel_extent")?,
            log_scaling_n_floor: t.f32("log_scaling_n_floor")?,
            log_scaling_alpha: t.f32("log_scaling_alpha")?,
            rms_norm_eps: t.f32("rms_norm_eps")?,
            qk_l2_clip: t.f32("qk_l2_clip_threshold")?,
            rel_l2_clip: t.f32("rel_l2_clip_threshold")?,
            local_layer_ids: t.ids("local_layer_ids")?,
            sliding_window: t.positive("sliding_window_size")?,
            sconv_kernel: t.positive("sconv_kernel_size")?,
            final_logit_softcap: t.f32("final_logit_softcapping")?,
            attn_res: AttnResConfig { block: t.positive("n_layers_per_attn_res_block")? },
            loop_cfg,
            experts: t.positive("n_routed_experts")?,
            experts_per_tok: t.positive("num_experts_per_tok")?,
            moe_intermediate: t.positive("intermediate_size")?,
            mlp_gate_softcap: t.f32("mlp_gate_softcap")?,
            mlp_up_softcap: t.f32("mlp_up_softcap")?,
            route_scale: t.f32("route_scale")?,
            mtp,
            vision,
        };
        // the sliding layers share the global layers' attention shape: one attention kernel, one KV row width
        for (k, got, want) in [
            ("swa_head_dim", t.usize("swa_head_dim")?, cfg.head_dim),
            ("swa_num_attention_heads", t.usize("swa_num_attention_heads")?, cfg.heads),
            ("swa_num_key_value_heads", t.usize("swa_num_key_value_heads")?, cfg.kv_heads),
        ] {
            if got != want {
                return Err(format!("config.json: `text_config.{k}` = {got} differs from the global layers' {want}"));
            }
        }
        cfg.validate()?;
        Ok(cfg)
    }

    fn validate(&self) -> Result<(), String> {
        let bad = |m: String| Err(format!("config.json: {m}"));
        if self.local_layer_ids.last().is_some_and(|&l| l >= self.layers) {
            return bad(format!("`local_layer_ids` names a layer beyond the {} layers", self.layers));
        }
        if self.heads % self.kv_heads != 0 {
            return bad(format!("{} query heads do not group over {} KV heads", self.heads, self.kv_heads));
        }
        if self.unpadded_vocab > self.vocab {
            return bad(format!("`unpadded_vocab_size` {} exceeds `vocab_size` {}", self.unpadded_vocab, self.vocab));
        }
        if self.experts_per_tok > self.experts {
            return bad(format!("top {} of {} experts", self.experts_per_tok, self.experts));
        }
        // the relative bias spans exactly the window: the sliding layers' masked tail and the global layers' zero tail meet at
        // the same distance (the port spec 3.8)
        if self.rel_extent != self.sliding_window {
            return bad(format!("`rel_extent` {} differs from `sliding_window_size` {}", self.rel_extent, self.sliding_window));
        }
        if self.sconv_kernel < 2 {
            return bad(format!("`sconv_kernel_size` {} keeps no history", self.sconv_kernel));
        }
        if self.layers % self.attn_res.block != 0 {
            return bad(format!(
                "{} layers are not a whole number of {}-layer attention-residual blocks",
                self.layers, self.attn_res.block
            ));
        }
        if self.global_layer_ids().is_empty() {
            return bad("every layer is sliding-window: no layer pages its KV".to_string());
        }
        let lp = &self.loop_cfg;
        if lp.core_start >= lp.core_end || lp.core_end > self.layers {
            return bad(format!(
                "`loop_config` core {}..{} is not a non-empty range of the {} layers",
                lp.core_start, lp.core_end, self.layers
            ));
        }
        for (k, v) in [
            ("qk_l2_clip_threshold", self.qk_l2_clip),
            ("rel_l2_clip_threshold", self.rel_l2_clip),
            ("final_logit_softcapping", self.final_logit_softcap),
            ("mlp_gate_softcap", self.mlp_gate_softcap),
            ("mlp_up_softcap", self.mlp_up_softcap),
            ("route_scale", self.route_scale),
            ("rms_norm_eps", self.rms_norm_eps),
            ("log_scaling_n_floor", self.log_scaling_n_floor),
        ] {
            if !(v.is_finite() && v > 0.0) {
                return bad(format!("`text_config.{k}` = {v} must be a positive number"));
            }
        }
        let m = &self.mtp;
        if m.hidden != self.hidden {
            return bad(format!("`mtp_config.hidden_size` {} differs from the target's {}", m.hidden, self.hidden));
        }
        if m.heads % m.kv_heads != 0 {
            return bad(format!("drafter: {} query heads do not group over {} KV heads", m.heads, m.kv_heads));
        }
        if m.local_layer_ids.last().is_some_and(|&l| l >= m.layers) {
            return bad(format!("`mtp_config.local_layer_ids` names a layer beyond the drafter's {}", m.layers));
        }
        if m.block_size < 2 {
            return bad(format!("`mtp_config.block_size` {} drafts nothing", m.block_size));
        }
        // the ids index the visits, not the layers: every tap below the visit count, the last one the final norm's output
        let visits = self.visits();
        let (last, taps) = m.target_layer_ids.split_last().ok_or("config.json: `mtp_config.target_layer_ids` is empty")?;
        if *last != visits || taps.iter().any(|&v| v >= visits) {
            return bad(format!(
                "`mtp_config.target_layer_ids` must be visits below {visits} and end at {visits} (the final norm's output)"
            ));
        }
        let v = &self.vision;
        if v.hidden % v.heads != 0 {
            return bad(format!("vision: width {} does not split over {} heads", v.hidden, v.heads));
        }
        if v.text_hidden != self.hidden {
            return bad(format!(
                "`vision_config.text_hidden_size` {} differs from the text model's hidden size {}",
                v.text_hidden, self.hidden
            ));
        }
        Ok(())
    }

    /// Layer visits a token makes: every layer once, plus the core's extra passes (48 = 24 + 2 x 12).
    pub fn visits(&self) -> usize {
        self.layers + (self.loop_cfg.passes - 1) * self.loop_cfg.core_layers()
    }

    /// The 4 global (full-attention) layers, ascending.
    pub fn global_layer_ids(&self) -> Vec<usize> {
        (0..self.layers).filter(|l| !self.local_layer_ids.contains(l)).collect()
    }

    pub fn is_global(&self, layer: usize) -> bool {
        !self.local_layer_ids.contains(&layer)
    }

    /// Rows of an attention-input query: 3 (q, k, v) for a global layer, 1 otherwise. `attn_queries.N` belongs to layer `N + 1`.
    pub fn attn_query_rows(&self, layer: usize) -> usize {
        if self.is_global(layer) {
            3
        } else {
            1
        }
    }

    /// Whether `layer` runs more than once.
    pub fn is_looped(&self, layer: usize) -> bool {
        (self.loop_cfg.core_start..self.loop_cfg.core_end).contains(&layer)
    }

    /// The trunk's layer recipe: the engine core sees the 24 weight layers (grouped-query attention over a paged or windowed KV,
    /// then the routed MoE); the visits, the window and the AttnRes residual are carried by this config and [`super::schedule`].
    pub fn layer_specs(&self) -> Vec<LayerSpec> {
        (0..self.layers).map(|_| LayerSpec { mixer: Mixer::Gqa, ffn: Ffn::Moe, residual: Residual::Plain }).collect()
    }

    /// The drafter's layers: grouped-query attention (RoPE) with a dense SiLU MLP.
    pub fn mtp_specs(&self) -> Vec<LayerSpec> {
        (0..self.mtp.layers).map(|_| LayerSpec { mixer: Mixer::Gqa, ffn: Ffn::Dense, residual: Residual::Plain }).collect()
    }
}

fn parse_mtp(s: &Section<'_>) -> Result<MtpConfig, String> {
    s.require_str("torch_dtype", "bfloat16")?;
    s.require_bool("q_bias", false)?;
    s.require_bool("o_bias", false)?;
    s.require_str("markov_head_type", "rnn_hidden")?;
    Ok(MtpConfig {
        hidden: s.positive("hidden_size")?,
        layers: s.positive("num_hidden_layers")?,
        heads: s.positive("num_attention_heads")?,
        kv_heads: s.positive("num_key_value_heads")?,
        head_dim: s.positive("head_dim")?,
        intermediate: s.positive("intermediate_size")?,
        max_position_embeddings: s.positive("max_position_embeddings")?,
        rms_norm_eps: s.f32("rms_norm_eps")?,
        rope_theta: s.f64("rope_theta")?,
        local_layer_ids: s.ids("local_layer_ids")?,
        window: s.positive("sliding_window_size")?,
        block_size: s.positive("block_size")?,
        markov_rank: s.positive("markov_rank")?,
        target_layer_ids: s.ids("target_layer_ids")?,
    })
}

fn parse_vision(s: &Section<'_>) -> Result<VisionConfig, String> {
    s.require_str("model_type", VISION_MODEL_TYPE)?;
    s.require_bool("projector_bias", false)?;
    let hidden = s.positive("hidden_size")?;
    let ratio = s.f64("mlp_ratio")?;
    let mlp = hidden as f64 * ratio;
    if !(mlp.is_finite() && mlp > 0.0 && mlp.fract() == 0.0) {
        return Err(format!("config.json: `vision_config.mlp_ratio` {ratio} does not give a whole MLP width at {hidden}"));
    }
    Ok(VisionConfig {
        text_hidden: s.positive("text_hidden_size")?,
        temporal_patch_size: s.positive("temporal_patch_size")?,
        native_patch_size: s.positive("native_patch_size")?,
        merge_size: s.positive("adapter_merge_size")?,
        projection_hidden: s.positive("projection_hidden_dim")?,
        hidden,
        layers: s.positive("num_hidden_layers")?,
        heads: s.positive("num_attention_heads")?,
        mlp: mlp as usize,
        posemb_grid: s.positive("posemb_grid_size")?,
        layer_norm_eps: s.f32("layer_norm_eps")?,
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::collections::BTreeSet;

    /// The Mini pack's public `config.json` (recipe the pack's intake files, sha256 d8a196f4...f473, revision 44c78c9d).
    pub(crate) const MINI_CONFIG: &str = include_str!("../../../../../testdata/inkling2_loop/config.json");

    pub(crate) fn cfg() -> Inkling2LoopConfig {
        Inkling2LoopConfig::from_json(&serde_json::from_str(MINI_CONFIG).unwrap()).unwrap()
    }

    fn with(edit: impl FnOnce(&mut Value)) -> Result<Inkling2LoopConfig, String> {
        let mut v: Value = serde_json::from_str(MINI_CONFIG).unwrap();
        edit(&mut v);
        Inkling2LoopConfig::from_json(&v)
    }

    fn ids(v: &Value) -> Vec<usize> {
        v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect()
    }

    /// Every number below is read back out of the file's own JSON, not out of the parser.
    #[test]
    fn config_parses_the_real_mini_pack_to_the_values_in_the_file() {
        let c = cfg();
        let v: Value = serde_json::from_str(MINI_CONFIG).unwrap();
        let (t, m, vis) = (&v["text_config"], &v["mtp_config"], &v["vision_config"]);
        let u = |x: &Value| x.as_u64().unwrap() as usize;
        assert_eq!(
            (c.hidden, c.layers, c.vocab, c.unpadded_vocab),
            (u(&t["hidden_size"]), u(&t["num_hidden_layers"]), u(&t["vocab_size"]), u(&t["unpadded_vocab_size"]))
        );
        assert_eq!((c.hidden, c.layers, c.vocab, c.unpadded_vocab), (2304, 24, 201_024, 200_058));
        assert_eq!(
            (c.heads, c.kv_heads, c.head_dim, c.d_rel, c.rel_extent),
            (u(&t["num_attention_heads"]), u(&t["num_key_value_heads"]), u(&t["head_dim"]), u(&t["d_rel"]), u(&t["rel_extent"]))
        );
        assert_eq!((c.heads, c.kv_heads, c.head_dim), (24, 8, 128));
        assert_eq!(c.local_layer_ids, ids(&t["local_layer_ids"]));
        assert_eq!(c.local_layer_ids.len(), 20);
        assert_eq!(c.global_layer_ids(), vec![5, 11, 17, 23]);
        assert_eq!((c.sliding_window, c.sconv_kernel, c.attn_res.block), (1024, 4, 6));
        assert_eq!((c.experts, c.experts_per_tok, c.moe_intermediate), (128, 8, 1152));
        assert_eq!((c.mlp_gate_softcap, c.mlp_up_softcap, c.route_scale, c.final_logit_softcap), (4.0, 25.0, 8.0, 30.0));
        // the q/k clip is sqrt(512) (so |q.k| <= 512), exactly as an f32
        assert_eq!((c.qk_l2_clip, c.rel_l2_clip), (512f64.sqrt() as f32, 8.0));
        assert_eq!((c.log_scaling_n_floor, c.log_scaling_alpha, c.rms_norm_eps), (8192.0, 0.1, 1e-6));
        assert_eq!((c.eos_token_id, c.model_max_length), (200_006, 1_048_576));
        // the loop: layers 6..18 three times, 24 + 2 x 12 = 48 visits
        let l = &c.loop_cfg;
        let lc = &t["loop_config"];
        assert_eq!(
            (l.core_start, l.core_end, l.passes, l.gate_rank),
            (u(&lc["core_start"]), u(&lc["core_end"]), u(&lc["num_passes"]), u(&lc["gate_rank"]))
        );
        assert_eq!((l.core_start, l.core_end, l.passes, l.gate_rank, l.core_layers()), (6, 18, 3, 64, 12));
        assert_eq!(c.visits(), 48);
        assert!(c.is_looped(6) && c.is_looped(17) && !c.is_looped(5) && !c.is_looped(18));
        let d = &c.mtp;
        assert_eq!(
            (d.layers, d.heads, d.kv_heads, d.head_dim, d.intermediate),
            (
                u(&m["num_hidden_layers"]),
                u(&m["num_attention_heads"]),
                u(&m["num_key_value_heads"]),
                u(&m["head_dim"]),
                u(&m["intermediate_size"])
            )
        );
        assert_eq!((d.layers, d.heads, d.kv_heads, d.head_dim, d.intermediate), (3, 24, 8, 128, 9216));
        assert_eq!(
            (d.local_layer_ids.clone(), d.global_layer_ids(), d.window, d.block_size, d.draft_tokens()),
            (vec![0, 2], vec![1], 1024, 8, 7)
        );
        assert_eq!((d.markov_rank, d.rope_theta), (256, 1e6));
        assert_eq!(d.target_layer_ids, ids(&m["target_layer_ids"]));
        assert_eq!(d.target_layer_ids, vec![5, 23, 41, 48]);
        let vi = &c.vision;
        assert_eq!(
            (vi.hidden, vi.layers, vi.heads, vi.head_dim(), vi.mlp),
            (u(&vis["hidden_size"]), u(&vis["num_hidden_layers"]), u(&vis["num_attention_heads"]), 64, 4096)
        );
        assert_eq!((vi.hidden, vi.layers, vi.heads), (1024, 23, 16));
        assert_eq!((vi.native_patch_size, vi.merge_size, vi.patch_features(), vi.merged_width()), (20, 2, 1200, 4096));
        assert_eq!((vi.projection_hidden, vi.posemb_grid, vi.text_hidden), (4096, 32, 2304));
        // attn_queries.N belongs to layer N + 1: the global layers' are [3, H]
        assert_eq!((c.attn_query_rows(5), c.attn_query_rows(4), c.attn_query_rows(23)), (3, 1, 3));
    }

    #[test]
    fn config_layer_recipe_is_24_attention_moe_layers_and_3_dense_draft_layers() {
        let c = cfg();
        let specs = c.layer_specs();
        assert_eq!(specs.len(), 24);
        assert!(specs.iter().all(|s| *s == LayerSpec { mixer: Mixer::Gqa, ffn: Ffn::Moe, residual: Residual::Plain }));
        let mtp = c.mtp_specs();
        assert_eq!(mtp.len(), 3);
        assert!(mtp.iter().all(|s| s.ffn == Ffn::Dense && s.mixer == Mixer::Gqa));
    }

    #[test]
    fn config_rejects_unsupported_switches_by_name() {
        for (key, val, needle) in [
            ("q_bias", Value::Bool(true), "q_bias` = true is not supported"),
            ("o_bias", Value::Bool(true), "o_bias` = true"),
            ("use_value_norm_no_gamma", Value::Bool(false), "use_value_norm_no_gamma` = false"),
            ("attn_res_normalize_values", Value::Bool(false), "attn_res_normalize_values` = false"),
            ("use_gate_bias", Value::Bool(false), "use_gate_bias` = false"),
            ("n_shared_experts", serde_json::json!(1), "n_shared_experts` = 1"),
            ("torch_dtype", serde_json::json!("float16"), "torch_dtype` = \"float16\""),
            ("model_type", serde_json::json!("inkling2_text"), "model_type` = \"inkling2_text\""),
            ("swa_head_dim", serde_json::json!(64), "swa_head_dim` = 64"),
            ("rel_extent", serde_json::json!(512), "`rel_extent` 512"),
            ("n_layers_per_attn_res_block", serde_json::json!(5), "5-layer attention-residual blocks"),
            ("unpadded_vocab_size", serde_json::json!(300_000), "unpadded_vocab_size` 300000"),
        ] {
            let e = with(|v| v["text_config"][key] = val.clone()).unwrap_err();
            assert!(e.contains(needle), "{key}: {e}");
        }
        let e = with(|v| v["mtp_config"]["markov_head_type"] = serde_json::json!("linear")).unwrap_err();
        assert!(e.contains("markov_head_type` = \"linear\""), "{e}");
        let e = with(|v| v["vision_config"]["projector_bias"] = Value::Bool(true)).unwrap_err();
        assert!(e.contains("projector_bias` = true"), "{e}");
        let e = with(|v| v["vision_config"]["text_hidden_size"] = serde_json::json!(4608)).unwrap_err();
        assert!(e.contains("text_hidden_size` 4608 differs"), "{e}");
        let e = with(|v| v["quantization_config"]["quant_method"] = serde_json::json!("gptq")).unwrap_err();
        assert!(e.contains("quant_method` = \"gptq\""), "{e}");
    }

    #[test]
    fn config_rejects_a_broken_loop_by_name() {
        let e = with(|v| v["text_config"]["loop_config"]["is_varloop"] = Value::Bool(true)).unwrap_err();
        assert!(e.contains("`text_config.loop_config.is_varloop` = true is not supported"), "{e}");
        let e = with(|v| v["text_config"]["loop_config"]["core_end"] = serde_json::json!(25)).unwrap_err();
        assert!(e.contains("`loop_config` core 6..25"), "{e}");
        let e = with(|v| v["text_config"]["loop_config"]["core_start"] = serde_json::json!(18)).unwrap_err();
        assert!(e.contains("`loop_config` core 18..18"), "{e}");
        let e = with(|v| v["text_config"]["loop_config"]["num_passes"] = serde_json::json!(0)).unwrap_err();
        assert!(e.contains("`text_config.loop_config.num_passes` is 0"), "{e}");
        let e = with(|v| v["text_config"]["loop_config"]["warmup"] = serde_json::json!(1)).unwrap_err();
        assert!(e.contains("`text_config.loop_config` has keys this family does not implement: warmup"), "{e}");
        let e = with(|v| {
            v["text_config"].as_object_mut().unwrap().remove("loop_config");
        })
        .unwrap_err();
        assert!(e.contains("`text_config.loop_config` is missing"), "{e}");
        // a different pass count moves the visit count the drafter's last tap must equal
        let e = with(|v| v["text_config"]["loop_config"]["num_passes"] = serde_json::json!(2)).unwrap_err();
        assert!(e.contains("visits below 36 and end at 36"), "{e}");
    }

    #[test]
    fn config_unknown_and_missing_keys_are_refused_by_name() {
        let e = with(|v| v["text_config"]["rope_theta"] = serde_json::json!(1e6)).unwrap_err();
        assert!(e.contains("`text_config` has keys this family does not implement: rope_theta"), "{e}");
        // the Small's switches are not Mini keys: an unknown key here, not a silently accepted default
        let e = with(|v| v["text_config"]["pre_norm_pre_affine"] = Value::Bool(false)).unwrap_err();
        assert!(e.contains("does not implement: pre_norm_pre_affine"), "{e}");
        let e = with(|v| v["quantization_config"]["bits"] = serde_json::json!(4.0)).unwrap_err();
        assert!(e.contains("`quantization_config` has keys this family does not implement: bits"), "{e}");
        let e = with(|v| v["vision_config"]["video_patch"] = serde_json::json!(2)).unwrap_err();
        assert!(e.contains("`vision_config` has keys") && e.contains("video_patch"), "{e}");
        let e = with(|v| v["tie_word_embeddings"] = Value::Bool(true)).unwrap_err();
        assert!(e.contains("tie_word_embeddings"), "{e}");
        let e = with(|v| {
            v["text_config"].as_object_mut().unwrap().remove("d_rel");
        })
        .unwrap_err();
        assert!(e.contains("`text_config.d_rel` is missing"), "{e}");
        let e = with(|v| {
            v.as_object_mut().unwrap().remove("mtp_config");
        })
        .unwrap_err();
        assert!(e.contains("`mtp_config` is missing"), "{e}");
        let e = with(|v| v["architectures"] = serde_json::json!(["Inkling2ForConditionalGeneration"])).unwrap_err();
        assert!(e.contains("Inkling2ForConditionalGeneration") && e.contains(ARCH), "{e}");
        let e = with(|v| v["model_type"] = serde_json::json!("inkling2")).unwrap_err();
        assert!(e.contains("model_type is \"inkling2\""), "{e}");
    }

    #[test]
    fn config_taps_are_visits_and_the_last_one_is_the_final_norm() {
        // 48 visits: a tap of 48 is the final norm's output only as the last id; 49 and above are refused, so is a mid-list 48
        for taps in [
            serde_json::json!([5, 23, 41, 49]),
            serde_json::json!([5, 23, 41, 50]),
            serde_json::json!([5, 23, 41, 47]),
            serde_json::json!([5, 23, 48, 48]),
        ] {
            let e = with(|v| v["mtp_config"]["target_layer_ids"] = taps.clone()).unwrap_err();
            assert!(e.contains("visits below 48 and end at 48") || e.contains("not strictly ascending"), "{taps}: {e}");
        }
        let e = with(|v| v["mtp_config"]["target_layer_ids"] = serde_json::json!([5, 23, 49, 48])).unwrap_err();
        assert!(e.contains("not strictly ascending"), "{e}");
        let e = with(|v| v["mtp_config"]["target_layer_ids"] = serde_json::json!([5, 23, 41])).unwrap_err();
        assert!(e.contains("visits below 48 and end at 48"), "{e}");
        let e = with(|v| v["mtp_config"]["target_layer_ids"] = serde_json::json!([])).unwrap_err();
        assert!(e.contains("`mtp_config.target_layer_ids` is empty"), "{e}");
        // a tap above the 24 layers is valid here (it is a visit): 41 is layer 17's third visit
        assert_eq!(
            with(|v| v["mtp_config"]["target_layer_ids"] = serde_json::json!([5, 30, 41, 48])).unwrap().mtp.target_layer_ids,
            vec![5, 30, 41, 48]
        );
    }

    #[test]
    fn config_known_key_lists_cover_the_pack_exactly() {
        let v: Value = serde_json::from_str(MINI_CONFIG).unwrap();
        for (section, known) in [
            ("text_config", KNOWN_TEXT_KEYS),
            ("vision_config", KNOWN_VISION_KEYS),
            ("mtp_config", KNOWN_MTP_KEYS),
            ("quantization_config", KNOWN_QUANT_KEYS),
        ] {
            let keys: BTreeSet<&str> = v[section].as_object().unwrap().keys().map(String::as_str).collect();
            let want: BTreeSet<&str> = known.iter().copied().collect();
            assert_eq!(keys, want, "{section}");
        }
        let keys: BTreeSet<&str> = v["text_config"]["loop_config"].as_object().unwrap().keys().map(String::as_str).collect();
        assert_eq!(keys, KNOWN_LOOP_KEYS.iter().copied().collect());
        let top: BTreeSet<&str> = v.as_object().unwrap().keys().map(String::as_str).collect();
        assert_eq!(top, KNOWN_TOP_KEYS.iter().copied().collect());
    }

    /// The shipped config is what the kernels are built for, and each value the kernels hard-code, changed alone, is refused by name with both
    /// numbers (a pack with 32 query heads parses, and stops here).
    #[test]
    fn check_kernel_constants_accepts_the_shipped_config_and_refuses_each_value_changed_alone() {
        let c = cfg();
        c.check_kernel_constants().unwrap();
        type Edit = fn(&mut Inkling2LoopConfig);
        let cases: [(&str, Edit, &str); 20] = [
            ("num_attention_heads", |c| c.heads = 32, "`num_attention_heads` is 32: the Inkling 2 Mini kernels are built for 24"),
            ("num_key_value_heads", |c| c.kv_heads = 4, "`num_key_value_heads` is 4: the Inkling 2 Mini kernels are built for 8"),
            ("head_dim", |c| c.head_dim = 64, "`head_dim` is 64: the Inkling 2 Mini kernels are built for 128"),
            ("d_rel", |c| c.d_rel = 8, "`d_rel` is 8: the Inkling 2 Mini kernels are built for 16"),
            ("rel_extent", |c| c.rel_extent = 512, "`rel_extent` is 512: the Inkling 2 Mini kernels are built for 1024"),
            ("hidden_size", |c| c.hidden = 4608, "`hidden_size` is 4608: the Inkling 2 Mini kernels are built for 2304"),
            ("n_routed_experts", |c| c.experts = 384, "`n_routed_experts` is 384: the Inkling 2 Mini kernels are built for 128"),
            ("num_experts_per_tok", |c| c.experts_per_tok = 4, "`num_experts_per_tok` is 4: the Inkling 2 Mini kernels are built for 8"),
            ("moe_intermediate_size", |c| c.moe_intermediate = 2304, "`moe_intermediate_size` is 2304"),
            ("vocab_size", |c| c.vocab = 201_088, "`vocab_size` is 201088: the Inkling 2 Mini kernels are built for 201024"),
            ("unpadded_vocab_size", |c| c.unpadded_vocab = 200_000, "`unpadded_vocab_size` is 200000: the Inkling 2 Mini kernels are built for 200058"),
            ("log_scaling_n_floor", |c| c.log_scaling_n_floor = 128_000.0, "`log_scaling_n_floor` is 128000: the Inkling 2 Mini kernels are built for 8192"),
            ("log_scaling_alpha", |c| c.log_scaling_alpha = 0.2, "`log_scaling_alpha` is 0.2: the Inkling 2 Mini kernels are built for 0.1"),
            ("qk_l2_clip_threshold", |c| c.qk_l2_clip = 20.0, "`qk_l2_clip_threshold` is 20"),
            ("rel_l2_clip_threshold", |c| c.rel_l2_clip = 4.0, "`rel_l2_clip_threshold` is 4"),
            ("final_logit_softcapping", |c| c.final_logit_softcap = 50.0, "`final_logit_softcapping` is 50: the Inkling 2 Mini kernels are built for 30"),
            ("mlp_gate_softcap", |c| c.mlp_gate_softcap = 5.0, "`mlp_gate_softcap` is 5: the Inkling 2 Mini kernels are built for 4"),
            ("mlp_up_softcap", |c| c.mlp_up_softcap = 30.0, "`mlp_up_softcap` is 30: the Inkling 2 Mini kernels are built for 25"),
            ("route_scale", |c| c.route_scale = 4.0, "`route_scale` is 4: the Inkling 2 Mini kernels are built for 8"),
            ("eos_token_id", |c| c.eos_token_id = 199_999, "`eos_token_id` is 199999: the chat format stops on <|content_model_end_sampling|> (200006)"),
        ];
        for (key, edit, want) in cases {
            let mut bad = c.clone();
            edit(&mut bad);
            let e = bad.check_kernel_constants().unwrap_err();
            assert!(e.contains(want), "{key}: {e}");
        }
    }
}
