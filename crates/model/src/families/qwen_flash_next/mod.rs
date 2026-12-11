//! Qwen3.8-Flash-Next (`Qwen4ExpForConditionalGeneration`): text forward, MTP and prefix cache.
//!
//! The text components are built; the vision tower (`families::qwen_flash_next::vision`) is built too: the plan declares it and the
//! server commits image requests only through it. GPU correctness is gated separately.

pub mod backend;
pub mod config;
pub mod device;
pub mod dflash;
pub mod engine;
pub mod graph_cache;
pub mod inventory;
pub mod memory;
pub mod model;
pub mod ngram;
pub mod prefix;
pub mod spec;
pub mod vision;
pub mod weights;

use crate::error::ModelError;
use crate::family::{BuildCtx, FamilyError, FamilyPlan, MemorySource, ModelFamily, VisionSpec};
use crate::memory::MemoryOptions;
use config::FlashNextConfig;
use gb_engine::ServeEngine;
use gb_sched::{MemoryError, MemoryProfile};
use serde_json::Value;
use std::path::Path;

/// Everything a Flash-Next engine runs on. The built ones are shared with the other families.
pub const REQUIRED: &[&str] =
    &["exl3_linear", "gdn", "gqa_attention_kv2", "qsa_indexer", "ngram_embedding", "hc_lowrank", "moe_softmax_topk"];

pub struct FlashNextFamily;

impl ModelFamily for FlashNextFamily {
    /// The pack's `preprocessor_config.json`, refused unless it is the smart-resize pipeline the encoder is written for.
    fn image_preprocessor(
        &self,
        dir: &Path,
        _o: &crate::serve::ServeOptions,
    ) -> Result<Option<std::sync::Arc<dyn gb_vision::preprocessor::ImagePreprocessor>>, ModelError> {
        let cfg = FlashNextConfig::from_dir(dir).map_err(ModelError::Config)?;
        if cfg.vision.is_none() {
            return Ok(None);
        }
        Ok(Some(std::sync::Arc::new(preprocessing(dir)?)))
    }

    fn id(&self) -> &'static str {
        "qwen_flash_next"
    }
    fn architectures(&self) -> &'static [&'static str] {
        &["Qwen4ExpForConditionalGeneration", "Qwen4ExpForCausalLM", "Qwen4MoeForConditionalGeneration"]
    }
    fn model_types(&self) -> &'static [&'static str] {
        &["qwen4_exp", "qwen4_exp_text", "qwen4_moe"]
    }

    fn probe(&self, dir: &Path) -> Result<FamilyPlan, FamilyError> {
        let root = read_config(dir)?;
        crate::family::require_exl3(&root)?;
        let cfg = FlashNextConfig::from_json(&root).map_err(FamilyError::Config)?;
        cfg.check_shapes().map_err(FamilyError::Config)?;
        let mut required: Vec<&'static str> = REQUIRED.to_vec();
        let mut drafters = vec!["copy"];
        if cfg.mtp_layers > 0 {
            required.push("mtp_flash_next");
            drafters.insert(0, "mtp");
        }
        let vision = vision_spec(&cfg);
        Ok(FamilyPlan {
            family: self.id(),
            dir: dir.to_path_buf(),
            layers: cfg.layer_specs(),
            mtp_layers: cfg.mtp_specs(),
            memory: Box::new(FlashNextMemorySource(cfg)),
            vision,
            chat_format: "qwen",
            drafters,
            required_components: required,
        })
    }

    fn prefix_cache(&self) -> bool {
        true
    }

    fn build(&self, plan: FamilyPlan, ctx: &BuildCtx<'_>) -> Result<Box<dyn ServeEngine>, ModelError> {
        if !plan.missing_components().is_empty() {
            return Err(plan.not_built("Qwen3.8-Flash-Next engine"));
        }
        Ok(Box::new(engine::build_engine(ctx.options)?))
    }
}

fn read_config(dir: &Path) -> Result<Value, FamilyError> {
    let path = dir.join("config.json");
    let text = std::fs::read_to_string(&path).map_err(|e| FamilyError::Config(format!("{}: {e}", path.display())))?;
    serde_json::from_str(&text).map_err(|e| FamilyError::Config(format!("config.json: {e}")))
}

/// The most language-model tokens one image may take (the tower's workspace is sized for it, the server's `--max-image-tokens` lowers
/// it): the server's long-standing cap for this tower (`docs/VISION.md`).
pub const MAX_IMAGE_TOKENS: usize = 4096;

/// The vision component of a pack the probe has already validated: the tower's name and the numbers a prompt's image placeholders are
/// laid out with (`check_shapes` refused everything the encoder cannot run).
fn vision_spec(cfg: &FlashNextConfig) -> Option<VisionSpec> {
    let v = cfg.vision.as_ref()?;
    Some(VisionSpec {
        tower: "vision_flash_next",
        patch_size: v.patch_size,
        merge_size: v.merge_size,
        temporal_patch_size: v.temporal_patch_size,
        out_hidden: v.out_hidden,
        image_token_id: v.image_token_id,
        max_image_tokens: MAX_IMAGE_TOKENS,
    })
}

/// The image preprocessing of a pack folder: the pack's `preprocessor_config.json`, every number of which decides the tower's input, so a
/// file the encoder was not validated on is refused by name rather than reinterpreted.
pub fn preprocessing(dir: &Path) -> Result<gb_vision::Preprocessing, ModelError> {
    let path = dir.join("preprocessor_config.json");
    let text = std::fs::read_to_string(&path).map_err(|e| ModelError::Config(format!("{}: {e}", path.display())))?;
    let json: Value = serde_json::from_str(&text).map_err(|e| ModelError::Config(format!("{}: {e}", path.display())))?;
    let u = |at: &Value, k: &str| -> Result<usize, ModelError> {
        at.get(k)
            .and_then(|x| x.as_u64())
            .map(|x| x as usize)
            .ok_or_else(|| ModelError::Config(format!("{}: {k} is missing or not an integer", path.display())))
    };
    let size = json.get("size").ok_or_else(|| ModelError::Config(format!("{}: size is missing", path.display())))?;
    let triple = |k: &str| -> Result<[f32; 3], ModelError> {
        let a = json
            .get(k)
            .and_then(|x| x.as_array())
            .filter(|a| a.len() == 3)
            .ok_or_else(|| ModelError::Config(format!("{}: {k} is not a list of 3", path.display())))?;
        let mut out = [0f32; 3];
        for (o, x) in out.iter_mut().zip(a) {
            *o = x.as_f64().ok_or_else(|| ModelError::Config(format!("{}: {k} holds a non-number", path.display())))? as f32;
        }
        Ok(out)
    };
    let p = gb_vision::Preprocessing {
        patch_size: u(&json, "patch_size")?,
        temporal_patch_size: u(&json, "temporal_patch_size")?,
        merge_size: u(&json, "merge_size")?,
        min_pixels: u(size, "shortest_edge")?,
        max_pixels: u(size, "longest_edge")?,
        mean: triple("image_mean")?,
        std: triple("image_std")?,
    };
    // the encoder's one pipeline: patch 16, two-frame tubelet, 2x2 merge, 65,536 to 16,777,216 pixels, mean = std = 0.5
    let want = gb_vision::Preprocessing::qwen38();
    if p != want {
        return Err(ModelError::Config(format!(
            "{}: {{patch_size {}, temporal_patch_size {}, merge_size {}, pixels {}-{}, mean {:?}, std {:?}}}; the Flash-Next tower \
             is built for {{patch_size {}, temporal_patch_size {}, merge_size {}, pixels {}-{}, mean {:?}, std {:?}}}",
            path.display(),
            p.patch_size,
            p.temporal_patch_size,
            p.merge_size,
            p.min_pixels,
            p.max_pixels,
            p.mean,
            p.std,
            want.patch_size,
            want.temporal_patch_size,
            want.merge_size,
            want.min_pixels,
            want.max_pixels,
            want.mean,
            want.std
        )));
    }
    Ok(p)
}

/// The memory model of a Flash-Next pack, ready to be evaluated at any serving settings.
pub struct FlashNextMemorySource(pub FlashNextConfig);

impl MemorySource for FlashNextMemorySource {
    fn profile(&self, opts: &MemoryOptions) -> Result<MemoryProfile, MemoryError> {
        memory::memory_profile(&self.0, opts)
    }
}

#[cfg(test)]
mod tests {
    use super::config::tests::FLASH_NEXT_CONFIG;
    use super::*;
    use crate::family::{Ffn, Mixer, Registry, Residual};

    fn dir_with(name: &str, cfg: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("rexl3-fn-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), cfg).unwrap();
        dir
    }

    #[test]
    fn the_registry_sends_a_flash_next_pack_here_and_the_plan_names_what_is_missing() {
        let dir = dir_with("probe", FLASH_NEXT_CONFIG);
        let (fam, plan) = Registry::global().probe(&dir).unwrap();
        assert_eq!((fam.id(), plan.family), ("qwen_flash_next", "qwen_flash_next"));
        assert_eq!((plan.layers.len(), plan.mtp_layers.len()), (48, 1));
        assert_eq!(plan.layers.iter().filter(|l| l.mixer == Mixer::Gqa).count(), 12);
        assert!(plan
            .layers
            .iter()
            .chain(&plan.mtp_layers)
            .all(|l| l.ffn == Ffn::Moe && l.residual == Residual::Mhc { streams: 4 }));
        assert_eq!((plan.chat_format, plan.drafters.clone()), ("qwen", vec!["mtp", "copy"]));
        assert!(plan.missing_components().is_empty(), "text and vision components are built");
        assert_eq!(plan.unbuilt_vision(), None);
        let v = plan.vision.as_ref().expect("the committed config has a tower");
        assert_eq!((v.tower, v.out_hidden, v.image_token_id, v.max_image_tokens), ("vision_flash_next", 2560, 248_056, MAX_IMAGE_TOKENS));
        assert!(fam.prefix_cache());
        // the plan's memory model evaluates at serving settings
        let p = plan.memory_profile(&MemoryOptions { mtp: true, vision: None, ..MemoryOptions::serving_defaults() }).unwrap();
        assert_eq!(p.family(), "qwen_flash_next");
        // A build with an unsupported window refuses before loading weights or CUDA.
        let mut o = crate::serve::ServeOptions::new(dir.clone());
        o.window_rows = 128;
        let e = match FlashNextFamily.build(plan, &BuildCtx { options: &o }) {
            Err(e) => e.to_string(),
            Ok(_) => panic!("built with unsupported window width"),
        };
        assert!(e.contains("--window-rows"), "{e}");
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// The pack's `preprocessor_config.json` is the encoder's pipeline (the reason `qwen38()` exists): the file the packs ship parses to
    /// it, and a file at another merge or another pixel range is refused by name rather than reinterpreted.
    #[test]
    fn the_packs_preprocessor_config_is_the_pipeline_the_encoder_is_written_for() {
        let dir = dir_with("prep", FLASH_NEXT_CONFIG);
        let file = |v: serde_json::Value| std::fs::write(dir.join("preprocessor_config.json"), v.to_string()).unwrap();
        let pack = serde_json::json!({
            "size": {"longest_edge": 16_777_216u64, "shortest_edge": 65_536u64},
            "patch_size": 16, "temporal_patch_size": 2, "merge_size": 2,
            "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
        });
        file(pack.clone());
        assert_eq!(preprocessing(&dir).unwrap(), gb_vision::Preprocessing::qwen38());
        // the family hands it to the server as this pack's image preprocessing
        let pp = FlashNextFamily.image_preprocessor(&dir, &crate::serve::ServeOptions::new(dir.clone())).unwrap();
        assert_eq!(pp.map(|p| p.id()), Some("qwen3.8-vl-v1:p16m2t2:px65536-16777216:mean3f000000,3f000000,3f000000:std3f000000,3f000000,3f000000".to_string()));
        for (name, edit, word) in [
            ("merge_size", 4usize, "merge_size 4"),
            ("patch_size", 14, "patch_size 14"),
        ] {
            let mut v = pack.clone();
            v[name] = serde_json::json!(edit);
            file(v);
            let e = preprocessing(&dir).unwrap_err().to_string();
            assert!(e.contains(word), "{name}: {e}");
        }
        let mut v = pack.clone();
        v["size"]["shortest_edge"] = serde_json::json!(4_096u64);
        file(v);
        let e = preprocessing(&dir).unwrap_err().to_string();
        assert!(e.contains("pixels 4096-16777216"), "{e}");
        // a pack with no tower has no image preprocessing
        let mut cfg: Value = serde_json::from_str(FLASH_NEXT_CONFIG).unwrap();
        cfg.as_object_mut().unwrap().remove("vision_config");
        std::fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
        assert!(FlashNextFamily.image_preprocessor(&dir, &crate::serve::ServeOptions::new(dir.clone())).unwrap().is_none());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_text_only_pack_without_mtp_drops_those_components() {
        let mut v: Value = serde_json::from_str(FLASH_NEXT_CONFIG).unwrap();
        v.as_object_mut().unwrap().remove("vision_config");
        v["text_config"]["mtp_num_hidden_layers"] = serde_json::json!(0);
        let dir = dir_with("text", &v.to_string());
        let plan = FlashNextFamily.probe(&dir).unwrap();
        assert!(plan.vision.is_none() && plan.mtp_layers.is_empty());
        assert_eq!(plan.drafters, vec!["copy"]);
        assert!(
            !plan.required_components.contains(&"mtp_flash_next") && !plan.required_components.contains(&"vision_flash_next")
        );
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_non_exl3_or_misshapen_pack_is_refused_at_the_probe() {
        let mut v: Value = serde_json::from_str(FLASH_NEXT_CONFIG).unwrap();
        v["quantization_config"]["quant_method"] = serde_json::json!("gguf");
        let dir = dir_with("gguf", &v.to_string());
        let e = FlashNextFamily.probe(&dir).err().unwrap();
        assert!(format!("{e:?}").contains("EXL3"), "{e:?}");
        let mut v: Value = serde_json::from_str(FLASH_NEXT_CONFIG).unwrap();
        v["text_config"]["num_key_value_heads"] = serde_json::json!(4);
        std::fs::write(dir.join("config.json"), v.to_string()).unwrap();
        let e = FlashNextFamily.probe(&dir).err().unwrap();
        assert!(format!("{e:?}").contains("num_key_value_heads 4"), "{e:?}");
        std::fs::remove_dir_all(dir).unwrap();
    }
}
