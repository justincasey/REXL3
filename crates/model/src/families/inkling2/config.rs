//! Inkling 2 Small (`Inkling2ForConditionalGeneration`, model type `inkling2`): the pack's `config.json`, read into typed fields
//! with strict validation.
//!
//! The text model, as far as the engine is concerned (the port spec in the lab notes, sections 1-3):
//!
//! * 48 layers, every one of them grouped-query attention (48 query / 8 KV heads at head dim 128) followed by a 384-expert top-8
//!   MoE (no shared expert). 40 layers (`local_layer_ids`) attend over a 1,024-token sliding window; the other 8 are global.
//!   **No RoPE**: position enters through a learned relative-distance bias (`d_rel` 16 over `rel_extent` 1,024), log-scaling of
//!   q and r on the global layers, and the masks.
//! * The residual stream is a block attention residual ("AttnRes"): every sublayer input is a softmax-weighted mix of the
//!   RMS-normalised completed blocks of `n_layers_per_attn_res_block` layers plus the running partial block. Global layers mix
//!   three inputs (q, k, v). This lives in [`AttnResConfig`], not in the layer recipe's [`Residual`]: nothing in the engine core
//!   branches on the residual scheme, and the family's forward reads it from here.
//! * Four width-4 short convolutions per layer (K, V, attention output, MoE output); the global layers' K/V convs are dynamic.
//! * A sigmoid router with a selection bias, renormalised and scaled by `route_scale`; experts are a softcapped SwiGLU
//!   (`mlp_gate_softcap`, `mlp_up_softcap`); the unembed is softcapped at `final_logit_softcapping` and sliced to
//!   `unpadded_vocab_size`.
//! * A 5-layer DSpark drafter (`mtp_config`, `mtp.safetensors`) and a 23-block PE-style vision tower (`vision_config`).
//!
//! Every key of every section is read: a key this parser does not know is refused by name (a future pack with a new switch
//! must be looked at, not silently served), and every switch whose other value changes the arithmetic (`pre_norm_pre_affine`,
//! `q_bias`, `use_value_norm_no_gamma`, ...) is refused by name at any value but the one the family implements.

use crate::family::{Ffn, LayerSpec, Mixer, Residual};
use gb_exl3::Codebook;
use serde_json::{Map, Value};
use std::path::Path;

/// The `architectures[0]` this family accepts.
pub const ARCH: &str = "Inkling2ForConditionalGeneration";
/// The `model_type` this family accepts when a config has no `architectures`.
pub const MODEL_TYPE: &str = "inkling2";

/// Top-level keys of `config.json`.
pub const KNOWN_TOP_KEYS: &[&str] =
    &["architectures", "model_type", "eos_token_id", "text_config", "vision_config", "mtp_config", "quantization_config"];

/// Every key of `text_config`.
pub const KNOWN_TEXT_KEYS: &[&str] = &[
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
    "pre_norm_pre_affine",
    "final_norm_pre_affine",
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
];

/// Every key of `vision_config`.
pub const KNOWN_VISION_KEYS: &[&str] = &[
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

/// Every key of `quantization_config`.
pub const KNOWN_QUANT_KEYS: &[&str] = &["quant_method", "bits", "head_bits", "codebook", "out_scales", "note"];

/// The image placeholder the processor expands `<|content_image|>` into, one per language-model token
/// (`processor_config.json` `image_token` = `<|unused_200054|>`, id 200054 in `tokenizer_config.json`). Its positions take the
/// projector's outputs in place of their embeddings.
pub const IMAGE_PAD_ID: u32 = 200_054;

/// The block attention residual.
#[derive(Clone, Debug, PartialEq)]
pub struct AttnResConfig {
    /// Layers per completed block (`n_layers_per_attn_res_block`): a block closes at every layer `i` with `i % block == 0`.
    pub block: usize,
}

/// The DSpark drafter (`mtp_config`, weights in `mtp.safetensors`).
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
    /// Sliding-window draft layers; the rest are global (layer 2 in this pack).
    pub local_layer_ids: Vec<usize>,
    pub window: usize,
    /// Anchor plus `block_size - 1` mask rows: the drafted tokens per step.
    pub block_size: usize,
    pub markov_rank: usize,
    /// Target layers whose input partial block feeds the drafter; the last entry equals the target's layer count and means the
    /// final-norm output.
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

/// `quantization_config`: only the routed experts are EXL3.
#[derive(Clone, Debug, PartialEq)]
pub struct QuantConfig {
    /// Bits per weight of the routed experts, doubled (4.0 bpw = 8).
    pub bits_twice: u8,
    /// The codebook the expert groups' markers must name.
    pub codebook: Codebook,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Inkling2Config {
    pub eos_token_id: u32,
    pub model_max_length: usize,
    pub hidden: usize,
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
    // The scalar constants of the fp32 arithmetic (the port spec 2-3), held as the f32 the kernels consume: serde_json's float parse
    // can land one f64 ulp off the decimal (22.627416997969522 reads as ...952), and rounding to f32 is where the value is defined.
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
    pub experts: usize,
    pub experts_per_tok: usize,
    pub moe_intermediate: usize,
    pub mlp_gate_softcap: f32,
    pub mlp_up_softcap: f32,
    pub route_scale: f32,
    pub mtp: MtpConfig,
    pub vision: VisionConfig,
    pub quant: QuantConfig,
}

/// Field access on one section that names the section and the key in every error.
struct Section<'a> {
    name: &'static str,
    map: &'a Map<String, Value>,
}

impl<'a> Section<'a> {
    fn of(root: &'a Value, name: &'static str, known: &[&str]) -> Result<Self, String> {
        let map = root
            .get(name)
            .and_then(Value::as_object)
            .ok_or_else(|| format!("config.json: `{name}` is missing or not an object"))?;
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

impl Inkling2Config {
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
        t.require_str("torch_dtype", "bfloat16")?;
        t.require_bool("q_bias", false)?;
        t.require_bool("o_bias", false)?;
        t.require_bool("pre_norm_pre_affine", false)?;
        t.require_bool("final_norm_pre_affine", false)?;
        t.require_bool("use_value_norm_no_gamma", true)?;
        t.require_bool("attn_res_normalize_values", true)?;
        t.require_bool("use_gate_bias", true)?;
        if t.usize("n_shared_experts")? != 0 {
            return Err(format!(
                "config.json: `text_config.n_shared_experts` = {} is not supported (this family has no shared expert)",
                t.usize("n_shared_experts")?
            ));
        }
        let mtp = parse_mtp(&Section::of(root, "mtp_config", KNOWN_MTP_KEYS)?)?;
        let vision = parse_vision(&Section::of(root, "vision_config", KNOWN_VISION_KEYS)?)?;
        let quant = parse_quant(&Section::of(root, "quantization_config", KNOWN_QUANT_KEYS)?)?;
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
            experts: t.positive("n_routed_experts")?,
            experts_per_tok: t.positive("num_experts_per_tok")?,
            moe_intermediate: t.positive("intermediate_size")?,
            mlp_gate_softcap: t.f32("mlp_gate_softcap")?,
            mlp_up_softcap: t.f32("mlp_up_softcap")?,
            route_scale: t.f32("route_scale")?,
            mtp,
            vision,
            quant,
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
        // the same distance (the port spec 3.9)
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
        let (last, taps) = m.target_layer_ids.split_last().ok_or("config.json: `mtp_config.target_layer_ids` is empty")?;
        if *last != self.layers || taps.iter().any(|&l| l >= self.layers) {
            return bad(format!(
                "`mtp_config.target_layer_ids` must be target layers below {} and end at {} (the final norm's output)",
                self.layers, self.layers
            ));
        }
        let v = &self.vision;
        if v.hidden % v.heads != 0 {
            return bad(format!("vision: width {} does not split over {} heads", v.hidden, v.heads));
        }
        Ok(())
    }

    /// The 8 global (full-attention) layers, ascending.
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

    /// The trunk's layer recipe: every layer is grouped-query attention over a paged (global) or windowed (local) KV, then the
    /// routed MoE. The window and the AttnRes residual are carried by this config ([`Self::local_layer_ids`], [`Self::attn_res`]):
    /// the core's recipe enums have no consumer that branches on either.
    pub fn layer_specs(&self) -> Vec<LayerSpec> {
        (0..self.layers).map(|_| LayerSpec { mixer: Mixer::Gqa, ffn: Ffn::Moe, residual: Residual::Plain }).collect()
    }

    /// The drafter's layers: grouped-query attention (RoPE) with a dense SiLU MLP.
    pub fn mtp_specs(&self) -> Vec<LayerSpec> {
        (0..self.mtp.layers).map(|_| LayerSpec { mixer: Mixer::Gqa, ffn: Ffn::Dense, residual: Residual::Plain }).collect()
    }

    /// The tensor-parallel layout this config admits at `ranks`: every split this family makes must divide evenly. Errors name
    /// the dimension that does not.
    pub fn check_ranks(&self, ranks: usize) -> Result<(), String> {
        if ranks == 0 {
            return Err("a tensor-parallel group of 0 ranks".to_string());
        }
        for (what, n) in [
            ("KV heads", self.kv_heads),
            ("query heads", self.heads),
            ("vocabulary rows", self.vocab),
            ("routed experts", self.experts),
            ("drafter KV heads", self.mtp.kv_heads),
            ("drafter query heads", self.mtp.heads),
            ("drafter MLP columns", self.mtp.intermediate),
        ] {
            if n % ranks != 0 {
                return Err(format!("{n} {what} do not split over {ranks} ranks"));
            }
        }
        Ok(())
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
    s.require_bool("projector_bias", false)?;
    let hidden = s.positive("hidden_size")?;
    let ratio = s.f64("mlp_ratio")?;
    let mlp = hidden as f64 * ratio;
    if !(mlp.is_finite() && mlp > 0.0 && mlp.fract() == 0.0) {
        return Err(format!("config.json: `vision_config.mlp_ratio` {ratio} does not give a whole MLP width at {hidden}"));
    }
    Ok(VisionConfig {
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

fn parse_quant(s: &Section<'_>) -> Result<QuantConfig, String> {
    s.require_str("quant_method", "exl3")?;
    s.require_str("out_scales", "always")?;
    s.str("note")?;
    // every non-expert tensor is the source checkpoint's bf16: a quantized head would be a different pack
    if s.usize("head_bits")? != 16 {
        return Err(format!(
            "config.json: `quantization_config.head_bits` = {} is not supported (this family binds a 16-bit unembed)",
            s.usize("head_bits")?
        ));
    }
    let bits = s.f64("bits")?;
    let twice = bits * 2.0;
    let bits_twice = (twice.fract() == 0.0 && twice > 0.0 && twice <= 255.0)
        .then_some(twice as u8)
        .and_then(gb_exl3::Bits::from_twice)
        .ok_or_else(|| format!("config.json: `quantization_config.bits` = {bits} is not an EXL3 width"))?
        .twice();
    let name = s.str("codebook")?;
    let codebook = Codebook::from_name(name)
        .ok_or_else(|| format!("config.json: `quantization_config.codebook` = {name:?} is not an EXL3 codebook"))?;
    // the MoE kernels this family runs on (gb_moe decode/prefill) take mcg and mul1; 3inst experts are not built for
    if codebook == Codebook::Inst3 {
        return Err("config.json: `quantization_config.codebook` = \"3inst\" is not supported (mcg or mul1 experts)".to_string());
    }
    Ok(QuantConfig { bits_twice, codebook })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::collections::BTreeSet;

    pub(crate) const INKLING2_CONFIG: &str = include_str!("../../../../../testdata/inkling2/config.json");

    pub(crate) fn cfg() -> Inkling2Config {
        Inkling2Config::from_json(&serde_json::from_str(INKLING2_CONFIG).unwrap()).unwrap()
    }

    fn with(edit: impl FnOnce(&mut Value)) -> Result<Inkling2Config, String> {
        let mut v: Value = serde_json::from_str(INKLING2_CONFIG).unwrap();
        edit(&mut v);
        Inkling2Config::from_json(&v)
    }

    #[test]
    fn the_pack_config_parses_to_the_spec_shapes() {
        let c = cfg();
        assert_eq!((c.hidden, c.layers, c.vocab, c.unpadded_vocab), (4608, 48, 201_024, 200_058));
        assert_eq!((c.heads, c.kv_heads, c.head_dim, c.d_rel, c.rel_extent), (48, 8, 128, 16, 1024));
        assert_eq!(c.global_layer_ids(), vec![5, 11, 17, 23, 29, 35, 41, 47]);
        assert_eq!(c.local_layer_ids.len(), 40);
        assert_eq!((c.sliding_window, c.sconv_kernel, c.attn_res.block), (1024, 4, 6));
        assert_eq!((c.experts, c.experts_per_tok, c.moe_intermediate), (384, 8, 2304));
        assert_eq!((c.mlp_gate_softcap, c.mlp_up_softcap, c.route_scale, c.final_logit_softcap), (4.0, 25.0, 8.0, 30.0));
        // the q/k clip is sqrt(512) (so |q.k| <= 512), exactly as an f32
        assert_eq!((c.qk_l2_clip, c.rel_l2_clip), (512f64.sqrt() as f32, 8.0));
        assert_eq!((c.log_scaling_n_floor, c.log_scaling_alpha, c.rms_norm_eps), (128_000.0, 0.1, 1e-6));
        assert_eq!((c.eos_token_id, c.model_max_length), (200_006, 1_048_576));
        assert_eq!(c.quant, QuantConfig { bits_twice: 8, codebook: Codebook::Mcg });
        let m = &c.mtp;
        assert_eq!((m.layers, m.heads, m.kv_heads, m.head_dim, m.intermediate), (5, 48, 8, 128, 18_432));
        assert_eq!((m.global_layer_ids(), m.window, m.block_size, m.draft_tokens()), (vec![2], 1024, 8, 7));
        assert_eq!((m.markov_rank, m.rope_theta), (256, 1e6));
        assert_eq!(m.target_layer_ids, vec![5, 11, 17, 23, 29, 35, 41, 48]);
        let v = &c.vision;
        assert_eq!((v.hidden, v.layers, v.heads, v.head_dim(), v.mlp), (1024, 23, 16, 64, 4096));
        assert_eq!((v.native_patch_size, v.merge_size, v.patch_features(), v.merged_width()), (20, 2, 1200, 4096));
        assert_eq!((v.projection_hidden, v.posemb_grid), (4096, 32));
        // attn_queries.N belongs to layer N + 1: the global layers' are [3, H]
        assert_eq!((c.attn_query_rows(5), c.attn_query_rows(4), c.attn_query_rows(47)), (3, 1, 3));
    }

    #[test]
    fn the_layer_recipe_is_48_attention_moe_layers_and_5_dense_draft_layers() {
        let c = cfg();
        let specs = c.layer_specs();
        assert_eq!(specs.len(), 48);
        assert!(specs.iter().all(|s| *s == LayerSpec { mixer: Mixer::Gqa, ffn: Ffn::Moe, residual: Residual::Plain }));
        let mtp = c.mtp_specs();
        assert_eq!(mtp.len(), 5);
        assert!(mtp.iter().all(|s| s.ffn == Ffn::Dense && s.mixer == Mixer::Gqa));
    }

    #[test]
    fn tp_layouts_that_do_not_divide_are_refused_by_dimension() {
        let c = cfg();
        for r in [1, 2, 4, 8] {
            c.check_ranks(r).unwrap();
        }
        assert!(c.check_ranks(3).unwrap_err().contains("8 KV heads do not split over 3 ranks"));
        assert!(c.check_ranks(0).is_err());
    }

    #[test]
    fn unsupported_switches_are_refused_by_name() {
        for (key, val, needle) in [
            ("pre_norm_pre_affine", Value::Bool(true), "text_config.pre_norm_pre_affine` = true is not supported"),
            ("final_norm_pre_affine", Value::Bool(true), "final_norm_pre_affine` = true"),
            ("q_bias", Value::Bool(true), "q_bias` = true"),
            ("use_value_norm_no_gamma", Value::Bool(false), "use_value_norm_no_gamma` = false"),
            ("attn_res_normalize_values", Value::Bool(false), "attn_res_normalize_values` = false"),
            ("use_gate_bias", Value::Bool(false), "use_gate_bias` = false"),
            ("n_shared_experts", serde_json::json!(1), "n_shared_experts` = 1"),
            ("torch_dtype", serde_json::json!("float16"), "torch_dtype` = \"float16\""),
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
        let e = with(|v| v["quantization_config"]["codebook"] = serde_json::json!("3inst")).unwrap_err();
        assert!(e.contains("\"3inst\" is not supported"), "{e}");
        let e = with(|v| v["quantization_config"]["codebook"] = serde_json::json!("e8p")).unwrap_err();
        assert!(e.contains("not an EXL3 codebook"), "{e}");
        let e = with(|v| v["quantization_config"]["bits"] = serde_json::json!(4.25)).unwrap_err();
        assert!(e.contains("not an EXL3 width"), "{e}");
        let e = with(|v| v["quantization_config"]["quant_method"] = serde_json::json!("gptq")).unwrap_err();
        assert!(e.contains("quant_method` = \"gptq\""), "{e}");
        let e = with(|v| v["quantization_config"]["head_bits"] = serde_json::json!(6)).unwrap_err();
        assert!(e.contains("head_bits` = 6"), "{e}");
        let e = with(|v| v["mtp_config"]["target_layer_ids"] = serde_json::json!([5, 11, 47])).unwrap_err();
        assert!(e.contains("target_layer_ids"), "{e}");
    }

    #[test]
    fn unknown_and_missing_keys_are_refused_by_name() {
        let e = with(|v| v["text_config"]["rope_theta"] = serde_json::json!(1e6)).unwrap_err();
        assert!(e.contains("`text_config` has keys this family does not implement: rope_theta"), "{e}");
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
        let e = with(|v| v["architectures"] = serde_json::json!(["Inkling1ForCausalLM"])).unwrap_err();
        assert!(e.contains("Inkling1ForCausalLM"), "{e}");
    }

    #[test]
    fn the_known_key_lists_cover_the_pack_exactly() {
        let v: Value = serde_json::from_str(INKLING2_CONFIG).unwrap();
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
        let top: BTreeSet<&str> = v.as_object().unwrap().keys().map(String::as_str).collect();
        assert_eq!(top, KNOWN_TOP_KEYS.iter().copied().collect());
    }
}
