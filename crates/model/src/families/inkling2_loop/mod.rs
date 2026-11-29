//! Inkling 2 Mini (`Inkling2LoopForConditionalGeneration`): the host half of the looped one-rank family, built beside the Small's
//! four-rank `inkling2` and sharing none of its code paths.
//!
//! * [`config`]: the pack's `config.json`, parsed strictly (the loop, the drafter's taps over visits, the vision tower);
//! * [`dims`]: every size a kernel, a buffer or a bind needs, as a function of the config (and the Small's device constants it changes);
//! * [`weights`], [`memory`]: the resident weight bytes by component and the TP1 memory model (KV pages per global visit, rings per
//!   sliding visit, conv state per visit, step buffers), reproducing the lab's the memory-fit notes;
//! * [`inventory`], [`bind`]: what a pack holds, and its claim onto typed weights with the EXL3 width of every group read from its own
//!   trellis (mixed K inside a layer and inside an expert) and reported as a census;
//! * [`schedule`]: the 48 visits of one token over the 24 layers, each with its layer, loop pass, global ordinal or ring slot;
//! * [`vision`]: the image path (preprocessing, the EXL3 vision tower as the image encoder, the splice of its rows into a prefill chunk).
//!
//! * [`engine`], [`backend`]: the boot (the TP1 memory plan, the capacity line, the rank, the engine) and the backend over the one
//!   rank. Text and images, with the block drafter and a prefix cache for both (`model/snapshot.rs`: snapshot and restore of a slot's
//!   rings, conv state and pages); a tensor-parallel group, `--prefix-cache pool`, `--spec mtp` and `--draft DIR` are refused by name.
//!
//! [`REQUIRED`] names the components the engine runs on; each moves into `family::BUILT_COMPONENTS` in the commit that lands it, with
//! its oracle comparison, and `build` refuses by name while one is missing (`REXL3_ALLOW_UNGATED_COMPONENTS=1` is the bring-up
//! override).

pub mod backend;
pub mod bind;
pub mod bootmem;
pub mod config;
pub mod device;
pub mod dims;
pub mod draft;
pub mod engine;
pub mod graphs;
pub mod inventory;
pub mod memory;
pub mod model;
pub mod schedule;
pub mod vision;
pub mod weights;

use crate::error::ModelError;
use crate::family::{BuildCtx, FamilyError, FamilyPlan, MemorySource, ModelFamily, VisionSpec};
use crate::memory::MemoryOptions;
use config::Inkling2LoopConfig;
use gb_engine::ServeEngine;
use gb_sched::{MemoryError, MemoryProfile};
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// The tower's component name.
pub const VISION_TOWER: &str = "vision_inkling2_loop";

/// Everything an Inkling 2 Mini engine runs on: the Mini's own kernels and its forward, each listed in `family::BUILT_COMPONENTS` with
/// its record (the Small's kernels carry the Small's dimensions as compile-time constants, so none is shared).
pub const REQUIRED: &[&str] = &[
    "inkling2_loop_moe_mixed_k",
    "inkling2_loop_exl3_linear",
    "inkling2_loop_attention",
    "inkling2_loop_short_conv",
    "inkling2_loop_attn_res_mix",
    "inkling2_loop_controllers",
    "inkling2_loop_forward",
];

/// The block drafter's component: not part of [`REQUIRED`] (the engine also serves without drafts); the plan offers `dspark` exactly
/// when it is built ([`drafters`]).
pub const DRAFTER: &str = "dspark_inkling2_loop";

/// The trained DFlash2 draft's component (`--spec dflash2`, the `incoai/Inkling-2-Mini-DFlash2` forward over the same taps). Also not part
/// of [`REQUIRED`].
pub const DFLASH2: &str = "dflash2_inkling2_loop";

/// The drafters an engine of this family offers: the block drafter when its component is built (or, for a bring-up run, when
/// `REXL3_ALLOW_UNGATED_COMPONENTS=1` says the gates are not recorded yet), and the copy drafter.
pub fn drafters() -> Vec<&'static str> {
    let ungated = std::env::var("REXL3_ALLOW_UNGATED_COMPONENTS").as_deref() == Ok("1");
    let mut v: Vec<&'static str> = Vec::new();
    if crate::family::BUILT_COMPONENTS.contains(&DRAFTER) || ungated {
        v.push("dspark");
    }
    if crate::family::BUILT_COMPONENTS.contains(&DFLASH2) || ungated {
        v.push("dflash2");
    }
    v.push("copy");
    v
}

pub struct Inkling2LoopFamily;

impl Inkling2LoopFamily {
    fn plan(&self, dir: &Path, cfg: Inkling2LoopConfig) -> FamilyPlan {
        let v = &cfg.vision;
        let vision = VisionSpec {
            tower: VISION_TOWER,
            patch_size: v.native_patch_size,
            merge_size: v.merge_size,
            temporal_patch_size: v.temporal_patch_size,
            out_hidden: v.text_hidden,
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
            memory: Box::new(Inkling2LoopMemorySource { cfg, dir: dir.to_path_buf(), bits: OnceLock::new() }),
        }
    }
}

impl ModelFamily for Inkling2LoopFamily {
    fn id(&self) -> &'static str {
        "inkling2_loop"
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
        let cfg = Inkling2LoopConfig::from_json(&root).map_err(FamilyError::Config)?;
        Ok(self.plan(dir, cfg))
    }

    /// `gb_vision::inkling2`: no resize, an image of more than `o.max_image_tokens` 40-pixel cells refused ([`vision`]).
    fn image_preprocessor(
        &self,
        _dir: &Path,
        o: &crate::serve::ServeOptions,
    ) -> Result<Option<std::sync::Arc<dyn gb_vision::preprocessor::ImagePreprocessor>>, ModelError> {
        Ok(Some(vision::image_preprocessor(o)))
    }

    /// Snapshot and restore of a slot (its 40 rings, its conv state of all 48 visits, its pages by reference): `model/snapshot.rs`,
    /// cached == uncached in the lab notes's records.
    fn prefix_cache(&self) -> bool {
        true
    }

    fn build(&self, plan: FamilyPlan, ctx: &BuildCtx<'_>) -> Result<Box<dyn ServeEngine>, ModelError> {
        // `REXL3_ALLOW_UNGATED_COMPONENTS=1` is the one way past the gate (`serve::start_in` names every ungated component and records
        // it in the boot facts); the engine is the whole point of the bring-up, so it is built when the operator asks for it
        let ungated = std::env::var("REXL3_ALLOW_UNGATED_COMPONENTS").as_deref() == Ok("1");
        if !plan.missing_components().is_empty() && !ungated {
            return Err(plan.not_built("Inkling 2 Mini engine"));
        }
        let cfg = Inkling2LoopConfig::from_dir(&plan.dir).map_err(ModelError::Config)?;
        engine::build(&plan, ctx, &cfg)
    }
}

fn read_config(dir: &Path) -> Result<Value, FamilyError> {
    let path = dir.join("config.json");
    let text = std::fs::read_to_string(&path).map_err(|e| FamilyError::Config(format!("{}: {e}", path.display())))?;
    serde_json::from_str(&text).map_err(|e| FamilyError::Config(format!("config.json: {e}")))
}

/// The EXL3 widths of the pack in `dir`: its headers scanned, bound and counted. Read once, when the plan is first priced.
fn pack_bits(dir: &Path, cfg: &Inkling2LoopConfig) -> Result<weights::PackBits, String> {
    let inv = inventory::from_pack(dir)?;
    let w = bind::bind(cfg, &inv).map_err(|e| e.to_string())?;
    w.census().pack_bits()
}

/// The memory model of the Mini's rank, ready to be evaluated at any serving settings. The widths it prices the tower's weights at are
/// those of the pack's own headers.
pub struct Inkling2LoopMemorySource {
    pub cfg: Inkling2LoopConfig,
    dir: PathBuf,
    bits: OnceLock<Result<weights::PackBits, String>>,
}

impl MemorySource for Inkling2LoopMemorySource {
    fn profile(&self, opts: &MemoryOptions) -> Result<MemoryProfile, MemoryError> {
        let bits = self.bits.get_or_init(|| pack_bits(&self.dir, &self.cfg));
        let bits = bits.as_ref().map_err(|e| MemoryError::Inconsistent(format!("inkling2_loop: the pack does not bind: {e}")))?;
        memory::memory_profile(&self.cfg, bits, opts)
    }
}

#[cfg(test)]
mod tests {
    use super::config::tests::MINI_CONFIG;
    use super::*;
    use crate::family::{Ffn, Mixer, Registry};

    fn dir_with(name: &str, cfg: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("rexl3-inkling2-loop-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), cfg).unwrap();
        dir
    }

    #[test]
    fn the_registry_sends_a_mini_pack_here_and_the_plan_names_nothing_missing() {
        let dir = dir_with("probe", MINI_CONFIG);
        let (fam, plan) = Registry::global().probe(&dir).unwrap();
        assert_eq!((fam.id(), plan.family, fam.max_tp_ranks()), ("inkling2_loop", "inkling2_loop", 1));
        assert!(!fam.tensor_parallel() && fam.prefix_cache());
        assert_eq!((plan.layers.len(), plan.mtp_layers.len()), (24, 3));
        assert!(plan.layers.iter().all(|l| l.mixer == Mixer::Gqa && l.ffn == Ffn::Moe));
        // the block drafter is built (record spec-exact): `--spec dspark` and `copy` are offered
        assert_eq!((plan.chat_format, plan.drafters.clone()), ("inkling2", vec!["dspark", "copy"]));
        let v = plan.vision.clone().unwrap();
        assert_eq!((v.tower, v.patch_size, v.merge_size, v.out_hidden, v.image_token_id), (VISION_TOWER, 20, 2, 2304, 200_054));
        // every component the engine runs on is built (the forward and the short convolutions with the oracle comparison of the
        // recipe's forward-oracle record): the plan names nothing missing
        assert_eq!(plan.missing_components(), Vec::<&str>::new());
        assert_eq!(plan.unbuilt_vision(), None, "the tower is built");
        // the server's image preprocessing is the family's own: 40-pixel cells, an image over the cap refused
        let pp = fam.image_preprocessor(&dir, &crate::serve::ServeOptions::new(dir.clone())).unwrap().unwrap();
        assert!(pp.plan(40 * 65, 40 * 64).is_err() && pp.plan(40 * 64, 40 * 64).is_ok());
        let o = crate::serve::ServeOptions::new(dir.clone());
        // the gate itself stays for whatever a later step adds: a required component that is not built stops the build by name
        let (_, mut gated) = Registry::global().probe(&dir).unwrap();
        gated.required_components.push("inkling2_loop_not_built_yet");
        let e = match fam.build(gated, &BuildCtx { options: &o }) {
            Err(e) => e.to_string(),
            Ok(_) => panic!("built an engine from a family with a component missing"),
        };
        assert!(e.contains("Inkling 2 Mini engine: needs inkling2_loop_not_built_yet") && e.contains("not built"), "{e}");
        // pricing the plan reads the pack: a folder with a config and no weights is refused by name, not priced from a guess
        let (_, plan) = Registry::global().probe(&dir).unwrap();
        let e = plan.memory_profile(&MemoryOptions::serving_defaults()).unwrap_err().to_string();
        assert!(e.contains("inkling2_loop: the pack does not bind"), "{e}");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn the_two_inkling_families_each_take_only_their_own_architecture() {
        let small = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../testdata/inkling2/config.json")).unwrap();
        let dir = dir_with("small", &small);
        assert_eq!(Registry::global().probe(&dir).unwrap().0.id(), "inkling2");
        std::fs::remove_dir_all(dir).unwrap();
        // the Mini's architecture is not parsed by the Small's parser, nor the Small's by this one
        let e = config::Inkling2LoopConfig::from_json(&serde_json::from_str(&small).unwrap()).unwrap_err();
        assert!(e.contains("architectures[0] is \"Inkling2ForConditionalGeneration\""), "{e}");
        assert!(super::super::inkling2::config::Inkling2Config::from_json(&serde_json::from_str(MINI_CONFIG).unwrap()).is_err());
    }

    #[test]
    fn a_non_exl3_mini_pack_is_refused_at_the_probe() {
        let mut v: Value = serde_json::from_str(MINI_CONFIG).unwrap();
        v["quantization_config"]["quant_method"] = serde_json::json!("compressed-tensors");
        let dir = dir_with("nonexl3", &v.to_string());
        let e = Registry::global().probe(&dir).err().unwrap();
        assert!(format!("{e:?}").contains("EXL3"), "{e:?}");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn an_unsupported_loop_switch_is_refused_by_name_through_the_registry() {
        let mut v: Value = serde_json::from_str(MINI_CONFIG).unwrap();
        v["text_config"]["loop_config"]["is_varloop"] = serde_json::json!(true);
        let dir = dir_with("varloop", &v.to_string());
        let e = Registry::global().probe(&dir).err().unwrap();
        assert!(format!("{e:?}").contains("is_varloop` = true is not supported"), "{e:?}");
        std::fs::remove_dir_all(dir).unwrap();
    }
}
