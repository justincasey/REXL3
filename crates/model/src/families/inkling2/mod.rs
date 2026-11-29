//! Inkling 2 Small (`Inkling2ForConditionalGeneration`): the probe, the weight bind, the memory model and the capability report.
//!
//! This is the host half of the family: a pack is parsed strictly ([`config`]), its every tensor is claimed once onto one
//! tensor-parallel rank's typed weights ([`inventory`], [`bind`]: TP4 by heads, KV heads and vocabulary rows, routed experts by
//! `E mod 4`, the vision tower on rank 0), its memory is modelled per rank ([`memory`]), and it is planned and refused at
//! `build` with the list of components that are not built yet. Each component lands in its own slice with its row-invariance
//! test, golden hash and oracle comparison (the port spec section 9 in the lab notes), and moves into `BUILT_COMPONENTS` in
//! that commit:
//!
//! * `inkling2_attn_res_mix`: the block attention residual's softmax mix over completed blocks with the fused RMSNorm (3.2);
//! * `inkling2_short_conv`: the width-4 static short convolutions of the attention and MoE outputs (`attn_sconv`, `mlp_sconv`)
//!   with their per-slot history and window records (3.4);
//! * `inkling2_attn_prologue` (built: `gb_cuda::inkling2_attn::prologue`): the K/V short convolutions (static on local layers,
//!   input-conditioned on global ones) over their per-slot conv state, with the raw window records `conv_commit` advances it from
//!   (3.4); the k l2 clip, the value norm, the q and r l2 clips, log-scaling and the relative-logit bias table (3.5-3.10); the
//!   int8 KV write of global layers;
//! * `inkling2_window_sink_attention` (built: `gb_cuda::inkling2_attn::{attention, ring_write}`): GQA 6 at head dim 128 over int8
//!   pages (global) or a bf16 ring (local) with the relative bias, the input-conditioned sink and the output gate (3.11);
//! * `bf16_linear_bf16_in`: dense bf16 projections taking bf16 activations (the hidden stream exceeds fp16's range);
//! * `router_sigmoid_bias_f32`: the fp32 sigmoid router with selection bias and scaled renormalisation (3.13);
//! * `moe_softcap_swiglu`: the softcapped expert activation in the EXL3 MoE epilogues (3.14; the mcg experts themselves run
//!   on the built `moe`);
//! * `logit_softcap_vocab_tp`: the softcapped, vocabulary-sharded unembed and its distributed argmax (3.15);
//! * `inkling2_tp4` (built: [`model`], [`tp`], [`backend`], [`engine`]): one rank's forward and the four-rank group (all-reduces of
//!   bf16 partials summed in rank order by the one-shot exchange, expert ownership by `E mod 4`, the lockstep runtime), with the
//!   prefix cache (a slot's rings, conv state of all four streams, pages and drafter state, snapshot and restore on every rank);
//! * `dspark_inkling2` (built, [`DRAFTER`], not in [`REQUIRED`]): the 5-layer DSpark drafter with its feature fusion and Markov RNN
//!   head (4), on every rank in lockstep (`--spec dspark|auto`): the forward taps its features, the window's kept rows feed it;
//! * `vision_inkling2` (built: [`vision`]): the PE-style tower and 2x2 merge projector (5). Rank 0 encodes; a chunk that meets an
//!   image carries its rows to every rank in the prefill call, and every rank splices the same bits.

pub mod backend;
pub mod bind;
pub mod config;
pub mod device;
pub mod engine;
pub mod inventory;
pub mod memory;
pub mod model;
pub mod tp;
pub mod vision;

use crate::error::ModelError;
use crate::family::{BuildCtx, FamilyError, FamilyPlan, MemorySource, ModelFamily, VisionSpec};
use crate::memory::MemoryOptions;
use config::Inkling2Config;
use gb_engine::ServeEngine;
use gb_sched::{MemoryError, MemoryProfile};
use memory::Tp;
use serde_json::Value;
use std::path::Path;

/// The most ranks a group of this family runs on: one rank per DGX Spark, four Sparks.
pub const MAX_TP_RANKS: usize = 4;

/// The tower's component name.
pub const VISION_TOWER: &str = "vision_inkling2";

/// Everything an Inkling 2 engine runs on. `moe` is built (EXL3 mcg experts, decode and prefill); the rest are this family's own.
pub const REQUIRED: &[&str] = &[
    "moe",
    "inkling2_attn_res_mix",
    "inkling2_short_conv",
    "inkling2_attn_prologue",
    "inkling2_window_sink_attention",
    "bf16_linear_bf16_in",
    "router_sigmoid_bias_f32",
    "moe_softcap_swiglu",
    "logit_softcap_vocab_tp",
    "inkling2_tp4",
];

/// The DSpark drafter's component: not part of [`REQUIRED`] (the engine also serves without drafts, `--spec none`, or with the copy
/// drafter alone); the plan offers `dspark` exactly when it is built ([`drafters`]).
pub const DRAFTER: &str = "dspark_inkling2";

/// The drafters an engine of this family offers: the DSpark drafter when its component is built, and the copy drafter.
pub fn drafters() -> Vec<&'static str> {
    if crate::family::BUILT_COMPONENTS.contains(&DRAFTER) {
        vec!["dspark", "copy"]
    } else {
        vec!["copy"]
    }
}

pub struct Inkling2Family;

impl Inkling2Family {
    fn plan(&self, dir: &Path, cfg: Inkling2Config) -> FamilyPlan {
        let v = &cfg.vision;
        let vision = VisionSpec {
            tower: VISION_TOWER,
            patch_size: v.native_patch_size,
            merge_size: v.merge_size,
            temporal_patch_size: v.temporal_patch_size,
            out_hidden: cfg.hidden,
            image_token_id: config::IMAGE_PAD_ID,
            // the pack states no cap of its own: the server's long-standing 4,096
            max_image_tokens: crate::memory::VisionOptions::SERVER_DEFAULT.max_image_tokens,
        };
        FamilyPlan {
            family: self.id(),
            dir: dir.to_path_buf(),
            layers: cfg.layer_specs(),
            mtp_layers: cfg.mtp_specs(),
            vision: Some(vision),
            chat_format: "inkling2",
            drafters: drafters(),
            required_components: REQUIRED.to_vec(),
            memory: Box::new(Inkling2MemorySource { cfg, tp: Tp::LEADER_OF_FOUR }),
        }
    }
}

impl ModelFamily for Inkling2Family {
    fn id(&self) -> &'static str {
        "inkling2"
    }
    fn architectures(&self) -> &'static [&'static str] {
        &[config::ARCH]
    }
    fn model_types(&self) -> &'static [&'static str] {
        &[config::MODEL_TYPE]
    }

    fn probe(&self, dir: &Path) -> Result<FamilyPlan, FamilyError> {
        let root = read_config(dir)?;
        crate::family::require_exl3(&root)?;
        let cfg = Inkling2Config::from_json(&root).map_err(FamilyError::Config)?;
        cfg.check_ranks(MAX_TP_RANKS).map_err(FamilyError::Config)?;
        Ok(self.plan(dir, cfg))
    }

    fn max_tp_ranks(&self) -> usize {
        MAX_TP_RANKS
    }

    /// `gb_vision::inkling2`: no resize, an image of more than `o.max_image_tokens` 40-pixel cells refused ([`vision`]).
    fn image_preprocessor(
        &self,
        _dir: &Path,
        o: &crate::serve::ServeOptions,
    ) -> Result<Option<std::sync::Arc<dyn gb_vision::preprocessor::ImagePreprocessor>>, ModelError> {
        Ok(Some(vision::image_preprocessor(o)))
    }

    /// Snapshot and restore of a slot (its rings, its conv state of all four streams, its pages, the drafter's state) on every rank of
    /// the group: `backend.rs`, cached == uncached on four ranks in the lab notes's records.
    fn prefix_cache(&self) -> bool {
        true
    }
    fn build(&self, plan: FamilyPlan, ctx: &BuildCtx<'_>) -> Result<Box<dyn ServeEngine>, ModelError> {
        if !plan.missing_components().is_empty() {
            return Err(plan.not_built("Inkling 2 engine"));
        }
        let cfg = Inkling2Config::from_dir(&plan.dir).map_err(ModelError::Config)?;
        engine::build(&plan, ctx, &cfg)
    }

    fn run_follower(&self, plan: FamilyPlan, ctx: &BuildCtx<'_>) -> Result<(), ModelError> {
        if !plan.missing_components().is_empty() {
            return Err(plan.not_built("Inkling 2 tensor-parallel follower"));
        }
        let cfg = Inkling2Config::from_dir(&plan.dir).map_err(ModelError::Config)?;
        tp::follow(plan, ctx, cfg)
    }
}

fn read_config(dir: &Path) -> Result<Value, FamilyError> {
    let path = dir.join("config.json");
    let text = std::fs::read_to_string(&path).map_err(|e| FamilyError::Config(format!("{}: {e}", path.display())))?;
    serde_json::from_str(&text).map_err(|e| FamilyError::Config(format!("config.json: {e}")))
}

/// The memory model of one rank of an Inkling 2 group, ready to be evaluated at any serving settings.
pub struct Inkling2MemorySource {
    pub cfg: Inkling2Config,
    pub tp: Tp,
}

impl MemorySource for Inkling2MemorySource {
    fn profile(&self, opts: &MemoryOptions) -> Result<MemoryProfile, MemoryError> {
        memory::memory_profile(&self.cfg, self.tp, opts)
    }
}

#[cfg(test)]
mod tests {
    use super::config::tests::INKLING2_CONFIG;
    use super::*;
    use crate::family::{Ffn, Mixer, Registry};

    fn dir_with(name: &str, cfg: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("rexl3-inkling2-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), cfg).unwrap();
        dir
    }

    #[test]
    fn the_registry_sends_an_inkling2_pack_here_and_the_plan_names_what_is_missing() {
        let dir = dir_with("probe", INKLING2_CONFIG);
        let (fam, plan) = Registry::global().probe(&dir).unwrap();
        assert_eq!((fam.id(), plan.family, fam.max_tp_ranks()), ("inkling2", "inkling2", 4));
        assert!(fam.tensor_parallel() && fam.prefix_cache());
        assert_eq!((plan.layers.len(), plan.mtp_layers.len()), (48, 5));
        assert!(plan.layers.iter().all(|l| l.mixer == Mixer::Gqa && l.ffn == Ffn::Moe));
        assert_eq!((plan.chat_format, plan.drafters.clone()), ("inkling2", vec!["dspark", "copy"]));
        let v = plan.vision.clone().unwrap();
        assert_eq!((v.tower, v.patch_size, v.merge_size, v.out_hidden, v.image_token_id), (VISION_TOWER, 20, 2, 4608, 200_054));
        assert_eq!(plan.unbuilt_vision(), None, "vision_inkling2 is built");
        // every required component is built; the drafter is not required
        assert!(plan.missing_components().is_empty());
        assert!(!REQUIRED.contains(&DRAFTER));
        // the plan's memory model is rank 0 of four: int8 KV of the 8 global layers
        let p = plan.memory_profile(&MemoryOptions::serving_defaults()).unwrap();
        assert_eq!((p.family(), p.kv_bytes_per_token()), ("inkling2", 8 * 516));
        assert!(p.vision().is_some());
        // a process that is not a four-rank group is refused by name, leader and follower alike
        let mut o = crate::serve::ServeOptions::new(dir.clone());
        o.vision = None;
        let e = match Inkling2Family.build(plan, &BuildCtx { options: &o }) {
            Err(e) => e.to_string(),
            Ok(_) => panic!("built an engine outside a group"),
        };
        assert!(e.contains("group of 4 ranks"), "{e}");
        o.tp = Some(crate::serve::TpOptions::new(2, 1, "127.0.0.1:1"));
        let (_, plan) = Registry::global().probe(&dir).unwrap();
        let e = Inkling2Family.run_follower(plan, &BuildCtx { options: &o }).unwrap_err().to_string();
        assert!(e.contains("exactly 4 ranks") && e.contains("--tp-ranks 2"), "{e}");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_non_exl3_pack_is_refused_at_the_probe() {
        let mut v: Value = serde_json::from_str(INKLING2_CONFIG).unwrap();
        v["quantization_config"]["quant_method"] = serde_json::json!("compressed-tensors");
        let dir = dir_with("nonexl3", &v.to_string());
        let e = Registry::global().probe(&dir).err().unwrap();
        assert!(format!("{e:?}").contains("EXL3"), "{e:?}");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn an_unsupported_switch_is_refused_by_name_through_the_registry() {
        let mut v: Value = serde_json::from_str(INKLING2_CONFIG).unwrap();
        v["text_config"]["pre_norm_pre_affine"] = serde_json::json!(true);
        let dir = dir_with("affine", &v.to_string());
        let e = Registry::global().probe(&dir).err().unwrap();
        assert!(format!("{e:?}").contains("pre_norm_pre_affine` = true is not supported"), "{e:?}");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_config_that_does_not_split_four_ways_is_refused_at_the_probe() {
        let mut v: Value = serde_json::from_str(INKLING2_CONFIG).unwrap();
        v["text_config"]["num_key_value_heads"] = serde_json::json!(6);
        v["text_config"]["swa_num_key_value_heads"] = serde_json::json!(6);
        let dir = dir_with("split", &v.to_string());
        let e = Registry::global().probe(&dir).err().unwrap();
        assert!(format!("{e:?}").contains("6 KV heads do not split over 4 ranks"), "{e:?}");
        std::fs::remove_dir_all(dir).unwrap();
    }
}
