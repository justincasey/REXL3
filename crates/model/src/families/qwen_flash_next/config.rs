//! Qwen3.8-Flash-Next configuration (`Qwen4ExpForConditionalGeneration`, model types `qwen4_exp` and `qwen4_moe`): parsing and
//! the shape checks that refuse a pack the kernels were not built for, before any weight is read.
//!
//! The model, as far as the engine is concerned: 48 decoder layers of gated delta net (36) and grouped-query attention with a QSA
//! sparse-attention indexer (12, every fourth), a 512-expert top-10 MoE with a shared expert on every layer, four low-rank
//! hyper-connection residual streams, a hashed n-gram embedding stage (PLE) before one layer, and one MTP layer.
//!
//! The sibling `qwen4_moe` geometry ([`FlashNextConfig::is_qwen4_moe`]) runs the same mechanisms at smaller widths: 40 layers (30
//! linear + 10 full), hidden 2,048, 16 query heads over 2 KV, 32 value heads in the gated delta net, and 256 routed experts top-8.
//! Every kernel shape is selected from the config through [`FlashNextConfig::attn_shape`], [`FlashNextConfig::gdn_shape`] and
//! [`FlashNextConfig::fmoe_kc`], never from a module constant.

use crate::family::{Ffn, LayerSpec, Mixer, Residual};
use crate::vision::{self, VisionGeom};
use gb_cuda::attention::AttnShape;
use gb_cuda::fmoe;
use gb_cuda::gdn::GdnShape;
use serde_json::Value;
use std::path::Path;

/// The tower's MLP width as this pack stores it (the config's `intermediate_size`; the encoder runs exactly this width).
pub const VISION_MLP: usize = 4304;
/// The interleaved M-RoPE sections the attention kernel implements, as a share of the 32 frequency pairs: H occupies the pairs below 33,
/// W those below 30 (`csrc/glue.cu`, `attn_prep_k`).
pub const MROPE_SECTION: [usize; 3] = [11, 11, 10];

#[derive(Clone, Debug, PartialEq)]
pub struct FlashNextConfig {
    pub hidden: usize,
    pub layers: usize,
    pub layer_types: Vec<String>,
    pub vocab: usize,
    pub rms_norm_eps: f64,
    // full attention
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub rope_theta: f64,
    pub max_position_embeddings: usize,
    // gated delta net
    pub lin_key_heads: usize,
    pub lin_value_heads: usize,
    pub lin_key_dim: usize,
    pub lin_value_dim: usize,
    pub lin_conv_kernel: usize,
    // mixture of experts
    pub experts: usize,
    pub experts_per_tok: usize,
    pub moe_intermediate: usize,
    pub shared_intermediate: usize,
    // hyper-connections
    pub hc_streams: usize,
    pub hc_lowrank: usize,
    // QSA indexer
    pub indexer_heads: usize,
    pub indexer_head_dim: usize,
    pub indexer_kv_heads: usize,
    pub indexer_budget: usize,
    pub indexer_compress_ratio: usize,
    // n-gram embedding stage
    pub ple_layer_ids: Vec<usize>,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub ple_embed_dim: usize,
    pub ple_conv_kernel: usize,
    pub eos_token_id: u32,
    // drafting
    pub mtp_layers: usize,
    pub quant_method: String,
    // interleaved M-RoPE (the text config's `rope_parameters`; required by a pack with a vision tower)
    pub mrope_section: Option<[usize; 3]>,
    pub mrope_interleaved: bool,
    /// The vision tower, when the pack carries a complete `vision_config` and the four placeholder ids.
    pub vision: Option<FlashNextVision>,
}

/// The vision tower of a Flash-Next pack (`vision_config`) and the placeholder ids that place its rows in a prompt. Parsed as the pack
/// states them; [`FlashNextConfig::check_shapes`] refuses a tower the encoder (`families::qwen_flash_next::vision`) does not implement.
#[derive(Clone, Debug, PartialEq)]
pub struct FlashNextVision {
    pub depth: usize,
    pub hidden: usize,
    pub heads: usize,
    /// MLP width as stored (the Qwen3.8 tower's 4304 at hidden 1152).
    pub intermediate: usize,
    pub pos_embeddings: usize,
    /// Width of the rows the merger hands the language model: the text hidden size (`vision_config.out_hidden_size`).
    pub out_hidden: usize,
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub merge_size: usize,
    /// The blocks that inject their output into the decoder stack (the encoder implements none).
    pub deepstack: Vec<usize>,
    pub image_token_id: u32,
    pub video_token_id: u32,
    pub vision_start_token_id: u32,
    pub vision_end_token_id: u32,
}

/// The tower's numbers from `vision_config` and the four placeholder ids from the root, every key named when it is missing.
fn vision_config(root: &Value) -> Result<FlashNextVision, String> {
    let v = root.get("vision_config").ok_or("config.json: vision_config is missing")?;
    let u = |k: &str| -> Result<usize, String> {
        v.get(k)
            .and_then(|x| x.as_u64())
            .map(|x| x as usize)
            .ok_or_else(|| format!("config.json: vision_config.{k} is missing or not an integer"))
    };
    let id = |k: &str| -> Result<u32, String> {
        root.get(k)
            .and_then(|x| x.as_u64())
            .map(|x| x as u32)
            .ok_or_else(|| format!("config.json: {k} is missing or not an integer"))
    };
    let deepstack = v
        .get("deepstack_visual_indexes")
        .and_then(|x| x.as_array())
        .map(|a| {
            a.iter()
                .map(|x| x.as_u64().map(|v| v as usize).ok_or("config.json: deepstack_visual_indexes holds a non-integer".to_string()))
                .collect::<Result<Vec<_>, _>>()
        })
        .transpose()?
        .ok_or("config.json: vision_config.deepstack_visual_indexes is missing")?;
    Ok(FlashNextVision {
        depth: u("depth")?,
        hidden: u("hidden_size")?,
        heads: u("num_heads")?,
        intermediate: u("intermediate_size")?,
        pos_embeddings: u("num_position_embeddings")?,
        out_hidden: u("out_hidden_size")?,
        patch_size: u("patch_size")?,
        temporal_patch_size: u("temporal_patch_size")?,
        merge_size: u("spatial_merge_size")?,
        deepstack,
        image_token_id: id("image_token_id")?,
        video_token_id: id("video_token_id")?,
        vision_start_token_id: id("vision_start_token_id")?,
        vision_end_token_id: id("vision_end_token_id")?,
    })
}

impl FlashNextConfig {
    pub fn from_dir(dir: &Path) -> Result<Self, String> {
        let path = dir.join("config.json");
        let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let root: Value = serde_json::from_str(&text).map_err(|e| format!("config.json: {e}"))?;
        Self::from_json(&root)
    }

    /// Every field is read from the pack; a missing key is an error naming it (no silent default for a shape).
    pub fn from_json(root: &Value) -> Result<Self, String> {
        let t = root.get("text_config").unwrap_or(root);
        let u = |k: &str| -> Result<usize, String> {
            t.get(k)
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .ok_or_else(|| format!("config.json: text_config.{k} is missing or not an integer"))
        };
        let f = |k: &str| -> Result<f64, String> {
            t.get(k).and_then(|v| v.as_f64()).ok_or_else(|| format!("config.json: text_config.{k} is missing or not a number"))
        };
        let rope = t.get("rope_parameters").ok_or("config.json: text_config.rope_parameters is missing")?;
        let rope_theta =
            rope.get("rope_theta").and_then(|v| v.as_f64()).ok_or("config.json: rope_parameters.rope_theta is missing")?;
        let partial = rope.get("partial_rotary_factor").and_then(|v| v.as_f64()).unwrap_or(1.0);
        let head_dim = u("head_dim")?;
        let layer_types: Vec<String> = t
            .get("layer_types")
            .and_then(|v| v.as_array())
            .ok_or("config.json: text_config.layer_types is missing")?
            .iter()
            .map(|x| x.as_str().map(String::from).ok_or_else(|| "config.json: layer_types holds a non-string".to_string()))
            .collect::<Result<_, _>>()?;
        let ple_layer_ids = t
            .get("ple_layer_ids")
            .and_then(|v| v.as_array())
            .ok_or("config.json: text_config.ple_layer_ids is missing")?
            .iter()
            .map(|x| x.as_u64().map(|v| v as usize).ok_or_else(|| "config.json: ple_layer_ids holds a non-integer".to_string()))
            .collect::<Result<_, _>>()?;
        // eos may be one id or a list; the n-gram hashes use the first
        let eos = t.get("eos_token_id").or_else(|| root.get("eos_token_id"));
        let eos_token_id = eos
            .and_then(|v| v.as_u64().or_else(|| v.as_array().and_then(|a| a.first()).and_then(|x| x.as_u64())))
            .ok_or("config.json: eos_token_id is missing")? as u32;
        let quant_method = root
            .get("quantization_config")
            .and_then(|q| q.get("quant_method"))
            .and_then(|v| v.as_str())
            .unwrap_or("none")
            .to_string();
        // interleaved M-RoPE: the text config states it; a pack without it is text-only (its attention kernel takes one position a row)
        let mrope_section = match rope.get("mrope_section") {
            None | Some(Value::Null) => None,
            Some(v) => {
                let a = v.as_array().ok_or("config.json: rope_parameters.mrope_section is not a list")?;
                let xs: Vec<usize> = a
                    .iter()
                    .map(|x| x.as_u64().map(|v| v as usize).ok_or("config.json: mrope_section holds a non-integer".to_string()))
                    .collect::<Result<_, _>>()?;
                match xs[..] {
                    [t, h, w] => Some([t, h, w]),
                    _ => return Err(format!("config.json: rope_parameters.mrope_section has {} entries, a 3-axis section needs 3", xs.len())),
                }
            }
        };
        let mrope_interleaved = rope.get("mrope_interleaved").and_then(|v| v.as_bool()).unwrap_or(false);
        let vision = root.get("vision_config").map(|_| vision_config(root)).transpose()?;
        Ok(Self {
            hidden: u("hidden_size")?,
            layers: u("num_hidden_layers")?,
            layer_types,
            vocab: u("vocab_size")?,
            rms_norm_eps: f("rms_norm_eps")?,
            heads: u("num_attention_heads")?,
            kv_heads: u("num_key_value_heads")?,
            head_dim,
            rotary_dim: (head_dim as f64 * partial).round() as usize,
            rope_theta,
            max_position_embeddings: u("max_position_embeddings")?,
            lin_key_heads: u("linear_num_key_heads")?,
            lin_value_heads: u("linear_num_value_heads")?,
            lin_key_dim: u("linear_key_head_dim")?,
            lin_value_dim: u("linear_value_head_dim")?,
            lin_conv_kernel: u("linear_conv_kernel_dim")?,
            experts: u("num_experts")?,
            experts_per_tok: u("num_experts_per_tok")?,
            moe_intermediate: u("moe_intermediate_size")?,
            shared_intermediate: u("shared_expert_intermediate_size")?,
            hc_streams: u("hc_count")?,
            hc_lowrank: u("hc_lowrank")?,
            indexer_heads: u("indexer_n_heads")?,
            indexer_head_dim: u("indexer_head_dim")?,
            indexer_kv_heads: u("indexer_kv_heads")?,
            indexer_budget: u("indexer_budget")?,
            indexer_compress_ratio: u("indexer_compress_ratio")?,
            ple_layer_ids,
            ngram_size: u("ngram_size")?,
            heads_per_ngram: u("heads_per_ngram")?,
            ple_embed_dim: u("ple_embed_dim")?,
            ple_conv_kernel: u("ple_conv_kernel_size")?,
            eos_token_id,
            mtp_layers: t.get("mtp_num_hidden_layers").and_then(|v| v.as_u64()).unwrap_or(0) as usize,
            quant_method,
            mrope_section,
            mrope_interleaved,
            vision,
        })
    }

    /// The encoder's geometry for this pack's tower (the merger's output width); `None` without a `vision_config`.
    pub fn vision_geom(&self) -> Option<VisionGeom> {
        self.vision.as_ref().and_then(|v| VisionGeom::for_out_hidden(v.out_hidden).ok())
    }

    pub fn full_layers(&self) -> usize {
        self.layer_types.iter().filter(|t| t.as_str() == "full_attention").count()
    }

    pub fn linear_layers(&self) -> usize {
        self.layer_types.iter().filter(|t| t.as_str() == "linear_attention").count()
    }

    /// Channels of a gated delta net layer's convolution (q, k and v).
    pub fn conv_channels(&self) -> usize {
        2 * self.lin_key_heads * self.lin_key_dim + self.lin_value_heads * self.lin_value_dim
    }

    /// The trunk's layers, in order: every layer is MoE with four hyper-connection streams.
    pub fn layer_specs(&self) -> Vec<LayerSpec> {
        let residual = Residual::Mhc { streams: self.hc_streams };
        self.layer_types
            .iter()
            .map(|t| LayerSpec { mixer: if t == "full_attention" { Mixer::Gqa } else { Mixer::Gdn }, ffn: Ffn::Moe, residual })
            .collect()
    }

    /// The MTP layer(s): full attention (with its own indexer) and the same MoE.
    pub fn mtp_specs(&self) -> Vec<LayerSpec> {
        let residual = Residual::Mhc { streams: self.hc_streams };
        (0..self.mtp_layers).map(|_| LayerSpec { mixer: Mixer::Gqa, ffn: Ffn::Moe, residual }).collect()
    }

    /// The sibling `qwen4_moe` geometry: 40 layers, hidden 2048, 16 heads, 256 experts top-8.
    pub fn is_qwen4_moe(&self) -> bool {
        self.hidden == 2048
            && self.layers == 40
            && self.heads == 16
            && self.experts == 256
            && self.experts_per_tok == 8
            && self.moe_intermediate == 512
            && self.shared_intermediate == 512
            && self.hc_lowrank == 256
            && self.lin_value_heads == 32
    }

    /// The compiled attention kernels this pack's head counts select: 24 query heads over 2 KV for `qwen4_exp`, 16 over 2 for
    /// `qwen4_moe`. [`FlashNextConfig::check_shapes`] refuses a pack whose counts name no built shape.
    pub fn attn_shape(&self) -> AttnShape {
        AttnShape::from_counts(self.heads, self.kv_heads).expect("check_shapes pins a built attention geometry")
    }

    /// The compiled gated-delta-net kernels this pack's head counts select: 48 value heads for `qwen4_exp`, 32 for `qwen4_moe`.
    pub fn gdn_shape(&self) -> GdnShape {
        GdnShape::from_counts(self.lin_key_heads, self.lin_value_heads, self.lin_key_dim, self.lin_value_dim)
            .expect("check_shapes pins a built gated delta net geometry")
    }

    /// The FrostMoE K chunk count for this pack's hidden width: Flash-Next's 10 at 2,560, MiniCPM's measured 4 at 2,048 (10 is
    /// not a divisor of 2,048 / 128 = 16 blocks). `None` when the width has no valid count ([`gb_cuda::fmoe::kc_valid`]);
    /// [`FlashNextConfig::check_shapes`] refuses such a pack, so a loaded model can take it as present.
    pub fn fmoe_kc(&self) -> Option<usize> {
        [fmoe::DEFAULT_KC, fmoe::MINICPM_KC].into_iter().find(|&kc| fmoe::kc_valid(self.hidden, kc))
    }

    /// The geometry the Flash-Next kernels implement. Anything else is refused by name before a weight is read: a pack with
    /// another shape would load and then compute a different function.
    pub fn check_shapes(&self) -> Result<(), String> {
        let mut bad = Vec::new();
        let mut want = |name: &str, got: usize, exp: usize| {
            if got != exp {
                bad.push(format!("{name} {got} (the kernels implement {exp})"));
            }
        };
        if self.is_qwen4_moe() {
            // qwen4_moe: the Qwen4-35B-A3B trunk. Same mechanisms as qwen4_exp, smaller widths.
            want("hidden_size", self.hidden, 2048);
            want("num_attention_heads", self.heads, 16);
            want("num_key_value_heads", self.kv_heads, 2);
            want("head_dim", self.head_dim, 256);
            want("rotary dims", self.rotary_dim, 64);
            want("linear_num_key_heads", self.lin_key_heads, 16);
            want("linear_num_value_heads", self.lin_value_heads, 32);
            want("linear_key_head_dim", self.lin_key_dim, 128);
            want("linear_value_head_dim", self.lin_value_dim, 128);
            want("linear_conv_kernel_dim", self.lin_conv_kernel, 4);
            want("hc_count", self.hc_streams, 4);
            want("hc_lowrank", self.hc_lowrank, 256);
            want("indexer_n_heads", self.indexer_heads, 4);
            want("indexer_head_dim", self.indexer_head_dim, 128);
            want("indexer_kv_heads", self.indexer_kv_heads, 1);
            want("indexer_budget", self.indexer_budget, 2048);
            want("indexer_compress_ratio", self.indexer_compress_ratio, 4);
            want("num_experts", self.experts, 256);
            want("num_experts_per_tok", self.experts_per_tok, 8);
            want("moe_intermediate_size", self.moe_intermediate, 512);
            want("shared_expert_intermediate_size", self.shared_intermediate, 512);
            want("num_hidden_layers", self.layers, 40);
            want("vocab_size", self.vocab, 248_320);
            want("ngram_size", self.ngram_size, 3);
            want("ple_conv_kernel_size", self.ple_conv_kernel, 4);
            want("ple_embed_dim", self.ple_embed_dim, self.hidden);
            want("ple_layer_ids (count)", self.ple_layer_ids.len(), 1);
        } else {
            want("hidden_size", self.hidden, 2560);
            want("num_attention_heads", self.heads, 24);
            want("num_key_value_heads", self.kv_heads, 2);
            want("head_dim", self.head_dim, 256);
            want("rotary dims", self.rotary_dim, 64);
            want("linear_num_key_heads", self.lin_key_heads, 16);
            want("linear_num_value_heads", self.lin_value_heads, 48);
            want("linear_key_head_dim", self.lin_key_dim, 128);
            want("linear_value_head_dim", self.lin_value_dim, 128);
            want("linear_conv_kernel_dim", self.lin_conv_kernel, 4);
            want("hc_count", self.hc_streams, 4);
            want("indexer_n_heads", self.indexer_heads, 4);
            want("indexer_head_dim", self.indexer_head_dim, 128);
            want("indexer_kv_heads", self.indexer_kv_heads, 1);
            want("indexer_budget", self.indexer_budget, 2048);
            want("indexer_compress_ratio", self.indexer_compress_ratio, 4);
            want("ngram_size", self.ngram_size, 3);
            want("ple_conv_kernel_size", self.ple_conv_kernel, 4);
            want("ple_embed_dim", self.ple_embed_dim, self.hidden);
            want("ple_layer_ids (count)", self.ple_layer_ids.len(), 1);
        }
        if self.layer_types.len() != self.layers {
            bad.push(format!("layer_types has {} entries for {} layers", self.layer_types.len(), self.layers));
        }
        if let Some(t) = self.layer_types.iter().find(|t| t.as_str() != "full_attention" && t.as_str() != "linear_attention") {
            bad.push(format!("layer type `{t}`"));
        }
        if self.ple_layer_ids.first().is_some_and(|&i| i == 0 || i > self.layers) {
            bad.push(format!("ple_layer_ids {:?} (the stage runs before decoder layer id - 1)", self.ple_layer_ids));
        }
        // The compiled builds the counts select must exist, including the sparse attention's query-head count.
        match AttnShape::from_counts(self.heads, self.kv_heads) {
            Some(s) if gb_cuda::qsa::attend_supported(s) => {}
            _ => bad.push(format!(
                "attention geometry {} query x {} KV heads (no built attention + QSA shape)",
                self.heads, self.kv_heads
            )),
        }
        if GdnShape::from_counts(self.lin_key_heads, self.lin_value_heads, self.lin_key_dim, self.lin_value_dim).is_none() {
            bad.push(format!(
                "gated delta net {} key x {} value heads of {} (no built shape)",
                self.lin_key_heads, self.lin_value_heads, self.lin_key_dim
            ));
        }
        if self.fmoe_kc().is_none() {
            bad.push(format!("hidden_size {} (no valid FrostMoE chunk count)", self.hidden));
        }
        self.check_vision(&mut bad);
        if bad.is_empty() {
            Ok(())
        } else {
            Err(format!("Qwen3.8-Flash-Next pack not supported: {}", bad.join("; ")))
        }
    }

    /// The vision tower's numbers against the encoder's (`super::vision`) and the placeholder ids against the vocabulary: a pack with a
    /// tower this build cannot encode, or a placeholder it cannot place, is refused by name before a weight is read.
    fn check_vision(&self, bad: &mut Vec<String>) {
        let Some(v) = &self.vision else { return };
        let mut want = |name: &str, got: usize, exp: usize| {
            if got != exp {
                bad.push(format!("vision_config.{name} {got} (the encoder implements {exp})"));
            }
        };
        want("depth", v.depth, vision::DEPTH);
        want("hidden_size", v.hidden, vision::HIDDEN);
        want("num_heads", v.heads, vision::HEADS);
        want("intermediate_size", v.intermediate, VISION_MLP);
        want("num_position_embeddings", v.pos_embeddings, vision::POS_TABLE);
        want("patch_size", v.patch_size, 16);
        want("temporal_patch_size", v.temporal_patch_size, 2);
        want("spatial_merge_size", v.merge_size, 2);
        // the rows splice into the trunk's residual stream: the merger's width is the text hidden size, and the encoder is built for it
        if v.out_hidden != self.hidden {
            bad.push(format!(
                "vision_config.out_hidden_size {} (the trunk's hidden_size is {})",
                v.out_hidden, self.hidden
            ));
        }
        if let Err(e) = VisionGeom::for_out_hidden(v.out_hidden) {
            bad.push(e.to_string());
        }
        if !v.deepstack.is_empty() {
            bad.push(format!("vision_config.deepstack_visual_indexes {:?} (the encoder has no DeepStack injection)", v.deepstack));
        }
        // the four ids a prompt is laid out with: inside the vocabulary and apart from each other
        let ids = [("image_token_id", v.image_token_id), ("video_token_id", v.video_token_id),
                   ("vision_start_token_id", v.vision_start_token_id), ("vision_end_token_id", v.vision_end_token_id)];
        for (name, id) in ids {
            if id as usize >= self.vocab {
                bad.push(format!("{name} {id} (beyond the vocabulary of {})", self.vocab));
            }
        }
        for i in 0..ids.len() {
            for j in i + 1..ids.len() {
                if ids[i].1 == ids[j].1 {
                    bad.push(format!("{} and {} are both {}", ids[i].0, ids[j].0, ids[i].1));
                }
            }
        }
        // interleaved M-RoPE with the sections the attention kernel implements (11 frequency pairs on each of H and W out of 32)
        match self.mrope_section {
            None => bad.push("rope_parameters.mrope_section is missing (a pack with images needs interleaved M-RoPE)".into()),
            Some(s) if s != MROPE_SECTION => {
                bad.push(format!("rope_parameters.mrope_section {s:?} (the attention kernel implements {MROPE_SECTION:?})"))
            }
            Some(_) => {}
        }
        if !self.mrope_interleaved {
            bad.push("rope_parameters.mrope_interleaved is not set (the attention kernel implements the interleaved layout)".into());
        }
        if self.rotary_dim != 64 {
            bad.push(format!("rotary dims {} (the M-RoPE path implements 64)", self.rotary_dim));
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub const FLASH_NEXT_CONFIG: &str = include_str!("../../../../../testdata/qwen_flash_next/config.json");

    fn real() -> FlashNextConfig {
        FlashNextConfig::from_json(&serde_json::from_str(FLASH_NEXT_CONFIG).unwrap()).unwrap()
    }

    /// The sibling geometry (`Qwen4MoeForConditionalGeneration`, hidden 2,048, 40 layers, 16 heads, 256 experts top-8) built
    /// from the committed config, so the memory and model tests evaluate the real second shape as well.
    pub(crate) fn qwen4_moe() -> FlashNextConfig {
        let mut v: Value = serde_json::from_str(FLASH_NEXT_CONFIG).unwrap();
        v["vision_config"]["out_hidden_size"] = serde_json::json!(2048);
        let t = v["text_config"].as_object_mut().unwrap();
        t.insert("hidden_size".into(), serde_json::json!(2048));
        t.insert("num_hidden_layers".into(), serde_json::json!(40));
        t.insert("num_attention_heads".into(), serde_json::json!(16));
        t.insert("num_experts".into(), serde_json::json!(256));
        t.insert("num_experts_per_tok".into(), serde_json::json!(8));
        t.insert("moe_intermediate_size".into(), serde_json::json!(512));
        t.insert("shared_expert_intermediate_size".into(), serde_json::json!(512));
        t.insert("hc_lowrank".into(), serde_json::json!(256));
        t.insert("linear_num_value_heads".into(), serde_json::json!(32));
        t.insert("ple_embed_dim".into(), serde_json::json!(2048));
        let types: Vec<String> =
            (0..40).map(|i| if i % 4 == 3 { "full_attention" } else { "linear_attention" }.to_string()).collect();
        t.insert("layer_types".into(), serde_json::json!(types));
        FlashNextConfig::from_json(&v).unwrap()
    }

    #[test]
    fn the_qwen4_moe_sibling_geometry_parses_and_passes() {
        let c = qwen4_moe();
        assert!(c.is_qwen4_moe());
        assert_eq!((c.heads, c.experts, c.experts_per_tok, c.hc_lowrank), (16, 256, 8, 256));
        // the smaller widths select the sibling kernel builds, not the module constants
        assert_eq!(c.attn_shape(), AttnShape::Q16Kv2);
        assert_eq!(c.gdn_shape(), GdnShape::Hv32);
        assert_eq!(c.fmoe_kc(), Some(fmoe::MINICPM_KC));
        c.check_shapes().unwrap();
    }

    #[test]
    fn the_real_config_parses_to_the_shapes_the_kernels_implement() {
        let c = real();
        assert_eq!((c.hidden, c.layers, c.vocab), (2560, 48, 248_320));
        assert_eq!((c.full_layers(), c.linear_layers()), (12, 36));
        assert_eq!((c.heads, c.kv_heads, c.head_dim, c.rotary_dim), (24, 2, 256, 64));
        assert_eq!(c.rope_theta, 1e7);
        assert_eq!((c.experts, c.experts_per_tok, c.moe_intermediate, c.shared_intermediate), (512, 10, 640, 640));
        assert_eq!((c.hc_streams, c.hc_lowrank), (4, 320));
        assert_eq!((c.indexer_heads, c.indexer_head_dim, c.indexer_budget, c.indexer_compress_ratio), (4, 128, 2048, 4));
        assert_eq!((c.ple_layer_ids.clone(), c.ngram_size, c.heads_per_ngram, c.ple_embed_dim), (vec![2], 3, 8, 2560));
        assert_eq!((c.eos_token_id, c.mtp_layers, c.quant_method.as_str()), (248_044, 1, "exl3"));
        assert_eq!(c.conv_channels(), 10_240);
        assert_eq!((c.attn_shape(), c.gdn_shape(), c.fmoe_kc()), (AttnShape::Q24Kv2, GdnShape::Hv48, Some(fmoe::DEFAULT_KC)));
        c.check_shapes().unwrap();
        // every fourth layer is full attention
        let specs = c.layer_specs();
        assert_eq!(specs.len(), 48);
        for (i, s) in specs.iter().enumerate() {
            assert_eq!(s.mixer, if i % 4 == 3 { Mixer::Gqa } else { Mixer::Gdn }, "layer {i}");
            assert_eq!((s.ffn, s.residual), (Ffn::Moe, Residual::Mhc { streams: 4 }));
        }
        assert_eq!(c.mtp_specs().len(), 1);
    }

    #[test]
    fn a_shape_the_kernels_do_not_implement_is_refused_by_name() {
        for (key, val, word) in [
            ("num_key_value_heads", serde_json::json!(4), "num_key_value_heads 4"),
            ("indexer_budget", serde_json::json!(4096), "indexer_budget 4096"),
            ("hc_count", serde_json::json!(2), "hc_count 2"),
            ("ngram_size", serde_json::json!(4), "ngram_size 4"),
        ] {
            let mut v: Value = serde_json::from_str(FLASH_NEXT_CONFIG).unwrap();
            v["text_config"][key] = val;
            let e = FlashNextConfig::from_json(&v).unwrap().check_shapes().unwrap_err();
            assert!(e.contains(word), "{key}: {e}");
        }
    }

    /// The tower and the placeholder ids, as the packs state them: `qwen4_exp`'s 2,560-wide tower and the sibling's 2,048 one, the four
    /// ids, and interleaved M-RoPE sections 11/11/10 over 64 rotary dims.
    #[test]
    fn the_vision_tower_parses_with_its_placeholder_ids_and_mrope_sections() {
        let c = real();
        let v = c.vision.as_ref().expect("the committed config has a tower");
        assert_eq!((v.depth, v.hidden, v.heads), (27, 1152, 16));
        assert_eq!((v.intermediate, v.pos_embeddings, v.out_hidden), (4304, 2304, 2560));
        assert_eq!((v.patch_size, v.temporal_patch_size, v.merge_size), (16, 2, 2));
        assert!(v.deepstack.is_empty());
        assert_eq!((v.image_token_id, v.video_token_id), (248_056, 248_057));
        assert_eq!((v.vision_start_token_id, v.vision_end_token_id), (248_053, 248_054));
        assert_eq!((c.mrope_section, c.mrope_interleaved), (Some([11, 11, 10]), true));
        assert_eq!(c.vision_geom(), Some(VisionGeom::for_out_hidden(2560).unwrap()));
        c.check_shapes().unwrap();
        let s = super::super::vision_spec(&qwen4_moe()).unwrap();
        assert_eq!((s.tower, s.out_hidden, s.image_token_id), ("vision_flash_next", 2048, 248_056));
    }

    /// A tower the encoder does not implement, a merger width the trunk does not have, a missing id, a DeepStack pack and a pack whose
    /// RoPE is not the interleaved 11/11/10 the attention kernel runs are each refused by name.
    #[test]
    fn a_vision_tower_the_encoder_cannot_run_is_refused_by_name() {
        let cases: Vec<(&str, Box<dyn Fn(&mut Value)>, &str)> = vec![
            ("depth", Box::new(|v: &mut Value| v["vision_config"]["depth"] = serde_json::json!(32)), "vision_config.depth 32"),
            (
                "out_hidden_size",
                Box::new(|v: &mut Value| v["vision_config"]["out_hidden_size"] = serde_json::json!(4096)),
                "out_hidden_size 4096",
            ),
            (
                "intermediate_size",
                Box::new(|v: &mut Value| v["vision_config"]["intermediate_size"] = serde_json::json!(4352)),
                "vision_config.intermediate_size 4352",
            ),
            (
                "deepstack",
                Box::new(|v: &mut Value| v["vision_config"]["deepstack_visual_indexes"] = serde_json::json!([5, 11, 17])),
                "DeepStack",
            ),
            (
                "image_token_id",
                Box::new(|v: &mut Value| {
                v.as_object_mut().unwrap().remove("image_token_id");
            }),
                "image_token_id",
            ),
            (
                "shared id",
                Box::new(|v: &mut Value| v["video_token_id"] = serde_json::json!(248_056)),
                "video_token_id",
            ),
            (
                "mrope_section",
                Box::new(|v: &mut Value| v["text_config"]["rope_parameters"]["mrope_section"] = serde_json::json!([8, 12, 12])),
                "mrope_section [8, 12, 12]",
            ),
            (
                "not interleaved",
                Box::new(|v: &mut Value| v["text_config"]["rope_parameters"]["mrope_interleaved"] = serde_json::json!(false)),
                "mrope_interleaved",
            ),
            (
                "missing section",
                Box::new(|v: &mut Value| {
                    v["text_config"]["rope_parameters"].as_object_mut().unwrap().remove("mrope_section");
                }),
                "mrope_section is missing",
            ),
        ];
        for (name, edit, word) in cases {
            let mut v: Value = serde_json::from_str(FLASH_NEXT_CONFIG).unwrap();
            edit(&mut v);
            let e = match FlashNextConfig::from_json(&v) {
                Ok(c) => c.check_shapes().err().unwrap_or_default(),
                Err(e) => e,
            };
            assert!(e.contains(word), "{name}: {e}");
        }
    }

    /// A pack without `vision_config` (and without the placeholder ids) is a text-only pack: no tower, and nothing in the text path
    /// depends on the section.
    #[test]
    fn a_pack_without_a_tower_has_no_vision_component() {
        let mut v: Value = serde_json::from_str(FLASH_NEXT_CONFIG).unwrap();
        let root = v.as_object_mut().unwrap();
        root.remove("vision_config");
        for k in ["image_token_id", "video_token_id", "vision_start_token_id", "vision_end_token_id"] {
            root.remove(k);
        }
        let c = FlashNextConfig::from_json(&v).unwrap();
        assert!(c.vision.is_none() && c.vision_geom().is_none());
        c.check_shapes().unwrap();
    }

    #[test]
    fn a_missing_shape_key_is_an_error_naming_it() {
        let mut v: Value = serde_json::from_str(FLASH_NEXT_CONFIG).unwrap();
        v["text_config"].as_object_mut().unwrap().remove("indexer_head_dim");
        let e = FlashNextConfig::from_json(&v).unwrap_err();
        assert!(e.contains("indexer_head_dim"), "{e}");
    }
}
