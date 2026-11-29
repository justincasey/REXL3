//! The boot of the Mini's one rank: the memory plan from the free memory after the weights ([`plan_rank`]), the capacity line, the
//! rank, the backend and the engine ([`build`]).
//!
//! **Capacity.** The KV pool holds every slot's whole context (`--slots` x `--max-model-len`, or `--kv-tokens`): the lanes are
//! long-context lanes, each admitted at its full window. The plan logs one capacity line (`event=inkling2_loop_plan`).
//!
//! **Vision.** With images on (`o.vision`), the tower's weights and one image's encode buffers come out of the room the plan has
//! after the weights, the features of the images in flight are held back, and the encoder is published once the engine exists.
//!
//! **Prefix cache.** `--prefix-cache on|auto|<MiB>` keeps snapshots of prompts already prefilled (the rings, the conv state and a
//! reference to the pages: `model/snapshot.rs`) and resumes a new request from the longest stored prefix, byte-identically to the
//! uncached path. Its snapshot slots and its pages come out of what the KV pool leaves spare (`plan_memory_cached_windowed`, the
//! window rule: the pages of one full window first), and the capacity line says what it took (`prefix_entries`, `prefix_pages`,
//! `prefix_gib`, `prefix_reach_tokens`). It serves images too: a prompt's cache key replaces each image's placeholder run with tokens
//! derived from the image's content key (`gb_engine`'s `cache_tokens`), a cut is never inside an image, and image rows are ordinary rows of
//! the forward, so a snapshot after them is the state an uncut prefill holds (`backend`, the rank's tests).
//!
//! **Drafting.** `--spec dspark` runs the pack's block drafter (`mtp.safetensors`: weights folded into the target's unembed, per-slot rings, a
//! plane of the pool's pages, the taps the forward writes at visits 5, 23, 41 and the final norm), `--spec auto` the same with the copy
//! drafter for the streams it cannot serve, `--spec copy` the copy drafter alone, `--spec none` nothing. Drafts change speed, never a byte
//! of a reply (`gates.py spec`); the drafter's context comes from the taps of every row, image rows included, and its state rides in the
//! prefix cache's snapshots. **What is not served** is refused by name ([`refuse_unsupported`]): a pool-page cache, a tensor-parallel group,
//! a KV format other than int8.

use super::backend::{Inkling2LoopBackend, LoopRank};
use super::config::Inkling2LoopConfig;
use super::memory::{self, DRAFT_MAX_REQS, SLOT_WINDOW_ROWS};
use super::model::{Inkling2LoopRank, ModelOptions};
use super::weights::{self, PackBits};
use super::vision::{self, LoopEncoder};
use super::{bind, device, inventory};
use crate::error::ModelError;
use crate::family::{BuildCtx, FamilyPlan};
use crate::forward::Candidates;
use crate::hostmem::{self, MemInfo};
use crate::memory::{MemoryOptions, VisionOptions};
use crate::plan::{choose_slots, plan_memory_cached_windowed, CacheRequest, MemoryPlan};
use crate::rows::RowBatch;
use crate::serve::{gib, interactive_prefix_config_from_env, FeatureBudget, PrefixCacheOption, ServeOptions};
use gb_engine::{boot, BudgetPolicy, CopyHybrid, Drafter, Engine, EngineConfig, NoDrafts, ServeEngine};
use gb_spec::mode::SpecMode;
use gb_sched::{CostModel, DraftCost, MemoryProfile, ModelMemory, RoundCost, StepCost};
use std::sync::Arc;

/// The widest prefill chunk (the MoE prefill path's and the attention plan's limit).
pub const PREFILL_ROWS_MAX: usize = 8192;
/// Drafts one stream may offer a round (a slot's window is the anchor and these); the engine config's bound, unused without drafts.
const MAX_DRAFTS: usize = SLOT_WINDOW_ROWS - 1;

/// The env knob that caps the drafts a stream offers a round (1 to 7, the block's 7 by default): the depth experiments of
/// `bench/records/*-spec-speed` set it; the served default is the block.
pub const ENV_SPEC_TOKENS: &str = "REXL3_INKLING2_LOOP_SPEC_TOKENS";

/// The drafts a stream may offer a round: the block's 7, or what [`ENV_SPEC_TOKENS`] says.
fn spec_tokens() -> Result<usize, ModelError> {
    spec_tokens_from(&|n| std::env::var(n).ok())
}

fn spec_tokens_from(var: &dyn Fn(&str) -> Option<String>) -> Result<usize, ModelError> {
    match var(ENV_SPEC_TOKENS) {
        Some(v) if !v.is_empty() => match v.parse::<usize>() {
            Ok(n) if (1..=MAX_DRAFTS).contains(&n) => Ok(n),
            _ => Err(ModelError::Config(format!("{ENV_SPEC_TOKENS}={v:?}: a number of drafts from 1 to {MAX_DRAFTS}"))),
        },
        _ => Ok(MAX_DRAFTS),
    }
}

/// Whether the learnt class priors are on ([`ENV_SPEC_LEARN`]): on by default, `1|on|true|yes` and `0|off|false|no` as written, anything
/// else refused by name (garbage used to read as "on").
fn spec_learn() -> Result<bool, ModelError> {
    spec_learn_from(&|n| std::env::var(n).ok())
}

fn spec_learn_from(var: &dyn Fn(&str) -> Option<String>) -> Result<bool, ModelError> {
    match var(ENV_SPEC_LEARN).as_deref() {
        None | Some("") | Some("1" | "on" | "true" | "yes") => Ok(true),
        Some("0" | "off" | "false" | "no") => Ok(false),
        Some(v) => Err(ModelError::Config(format!("{ENV_SPEC_LEARN}={v:?}: 1, on, true, yes or 0, off, false, no"))),
    }
}

/// The factor a stream's acceptance curve fades by in a round that drafted nothing for it ([`ENV_SPEC_RELAX`]): 0.99 by default (the engine's
/// own is 0.9). A drafter round costs 7 to 9 ms and a verify row 3.5, so a stream the plan has stopped drafting (prose) that retries after
/// ten rounds loses about 9 % to its retries; at 0.99 it retries after about seventy and loses about 2 % (`bench/records/*-round-overhead`).
pub const ENV_SPEC_RELAX: &str = "REXL3_INKLING2_LOOP_SPEC_RELAX";

fn spec_relax_from(var: &dyn Fn(&str) -> Option<String>) -> Result<f64, ModelError> {
    match var(ENV_SPEC_RELAX) {
        None => Ok(0.99),
        Some(v) if v.is_empty() => Ok(0.99),
        Some(v) => match v.parse::<f64>() {
            Ok(f) if f > 0.0 && f <= 1.0 => Ok(f),
            _ => Err(ModelError::Config(format!("{ENV_SPEC_RELAX}={v:?}: a number in (0, 1]"))),
        },
    }
}

/// Whether a round may draft a stream from a copy of its own text instead of the block drafter's proposal ([`gb_engine::CopyHybrid`]): `off`
/// (`on` and `1|true|yes` are the default: per round and stream, by expected tokens per millisecond of the whole round; only with the `plan`
/// budget and the block drafter) or `off` (`0|false|no`: the block drafter alone). Replies are the same bytes either way.
pub const ENV_SPEC_COPY: &str = "REXL3_INKLING2_LOOP_SPEC_COPY";
/// The shortest match of the stream's own text that makes a copy draft (tokens; default 16).
pub const ENV_SPEC_COPY_MATCH: &str = "REXL3_INKLING2_LOOP_SPEC_COPY_MATCH";

fn spec_copy_from(var: &dyn Fn(&str) -> Option<String>) -> Result<Option<CopyHybrid>, ModelError> {
    let min_match = match var(ENV_SPEC_COPY_MATCH) {
        None => 16,
        Some(v) if v.is_empty() => 16,
        Some(v) => match v.parse::<usize>() {
            Ok(n) if n >= 1 => n,
            _ => return Err(ModelError::Config(format!("{ENV_SPEC_COPY_MATCH}={v:?}: a number of tokens, 1 or more"))),
        },
    };
    match var(ENV_SPEC_COPY).as_deref() {
        Some("0" | "off" | "false" | "no") => Ok(None),
        None | Some("" | "1" | "on" | "true" | "yes") => Ok(Some(CopyHybrid { min_match })),
        Some(v) => Err(ModelError::Config(format!("{ENV_SPEC_COPY}={v:?}: on, off, 1, 0, true, false, yes or no"))),
    }
}

/// With a budget policy the budget reads its class priors and margin table from the traffic the engine sees (on by default; `0` freezes them
/// at the tables measured on other models, `gb_spec::measured`): the number of drafts a request is offered then depends on what the server
/// ran before it, never what text it gets, and never a byte of a reply. Measured: the frozen priors keep drafting on prose that the block
/// drafter predicts at 0.14 (a loss of 12 %), the learnt ones stop (`bench/records/*-spec-speed`).
pub const ENV_SPEC_LEARN: &str = "REXL3_INKLING2_LOOP_SPEC_LEARN";

/// The env knob that picks how many of the offered drafts ride in the verify window: the engine's `plan` budget by default (a stream is
/// drafted only when its measured acceptance and the round cost say the round pays, and is asked for the depth that pays), `fixed` (every
/// offered draft rides, the engine's legacy budget over a flat cost) or another budget policy by name (`curve`, `margin`, `scored`). The
/// costs are [`round_cost`]. Replies are the same bytes under every policy.
pub const ENV_SPEC_POLICY: &str = "REXL3_INKLING2_LOOP_SPEC_POLICY";

/// The budget policy the environment names (`None`: fixed; the default is `plan`).
fn spec_policy() -> Result<Option<BudgetPolicy>, ModelError> {
    spec_policy_from(&|n| std::env::var(n).ok())
}

fn spec_policy_from(var: &dyn Fn(&str) -> Option<String>) -> Result<Option<BudgetPolicy>, ModelError> {
    match var(ENV_SPEC_POLICY) {
        Some(v) if v == "fixed" => Ok(None),
        Some(v) if !v.is_empty() => BudgetPolicy::parse(&v)
            .map(Some)
            .ok_or_else(|| ModelError::Config(format!("{ENV_SPEC_POLICY}={v:?}: fixed, curve, plan, margin or scored"))),
        _ => Ok(Some(BudgetPolicy::Plan)),
    }
}

/// The decode round priced for the draft budget: the milliseconds of a verify window by streams and TOTAL rows (rank time of
/// `window_candidates` and its tail, graphs on, served on real text of the four `bench decode` kinds), the proposal's by streams, what
/// each context token costs a stream, and what the drafter's commit adds to every round. Measured on node-1 at the 2,200 MHz lock by
/// a lab bench tool on a server booted with `REXL3_ROUND_TRACE=1 REXL3_INKLING2_LOOP_CHAIN=0`
/// (`bench/records/*-round-overhead`). The earlier table (synthetic cycled ids, `crates/model/tests/inkling2_loop_spec_timing.rs`) priced a
/// window of real text at 60 to 70 % of its cost: real rows reach more distinct experts, so the window grows by about 3.4 ms a row at one
/// stream (18.7 ms for 1 row, 42.5 for 8) where the table had 1.5. One stream's line is the straight line through the served windows of the three kinds (they differ by a few percent with the text, and a table that
/// charges code's eighth row at json's price trims code's last draft, which loses 5 % on code: measured). Points not measured
/// (marked) are straight lines between their neighbours' measured ones. Without the block drafter (the copy drafter alone) the draft is free.
fn round_cost(block_drafter: bool) -> RoundCost {
    // (streams, total rows, ms)
    const WINDOW_MS: [(usize, usize, f64); 33] = [
        (1, 1, 18.9),
        (1, 2, 22.1), // a line of 3.15 ms a row (see above)
        (1, 3, 25.2),
        (1, 4, 28.4),
        (1, 5, 31.5),
        (1, 6, 34.7),
        (1, 7, 37.8),
        (1, 8, 41.0),
        (2, 2, 25.5),
        (2, 8, 46.9),
        (2, 9, 48.1),
        (2, 10, 48.8),
        (2, 11, 52.4),
        (2, 13, 56.0),
        (2, 14, 58.5),
        (2, 16, 61.5), // a slope of 1.5 ms a row past its last measurement (the windows flatten as the experts saturate)
        (3, 3, 31.9),
        (3, 14, 60.7),
        (3, 15, 65.4),
        (3, 16, 66.1),
        (3, 17, 67.5),
        (3, 18, 69.9),
        (3, 19, 72.3),
        (3, 20, 73.7),
        (3, 21, 75.3),
        (3, 24, 80.5), // a slope of 1.75 ms a row past its last measurement
        (4, 4, 37.7),
        (4, 24, 84.7),
        (4, 25, 85.7),
        (4, 26, 87.3),
        (4, 27, 88.0),
        (4, 28, 89.2),
        (4, 32, 92.0), // 4 x 8 rows, served: 94 ms (C4Plan's model: 89 to 90)
    ];
    // past 4 streams the planner extends the line by its slope (`StepCost`)
    let grid: Vec<(usize, usize, f64)> = WINDOW_MS.to_vec();
    RoundCost {
        verify: StepCost::from_grid(grid),
        tree_verify: None,
        // the proposal costs the same whatever depth is asked of it (the block runs whole), so its head table is flat
        draft: block_drafter
            .then(|| DraftCost::new(vec![(1, 6.4), (2, 7.0), (3, 7.7), (4, 8.3)], vec![(1, 0.01), (DRAFTS_FLAT_ROWS, 0.01)], 0.0)),
        kv_ms_per_token: 7.6e-5,
        kv_pass_ms_per_token: 0.0,
        fixed_ms: if block_drafter { 0.2 } else { 0.0 },
    }
}

/// Head rows the flat draft table spans (one a drafted position of a stream: 7, the table is flat).
const DRAFTS_FLAT_ROWS: usize = 64;

/// The plan of the rank.
#[derive(Clone, Debug)]
pub struct ServePlan {
    pub requested_slots: usize,
    pub model: ModelOptions,
    pub profile: MemoryProfile,
    pub plan: MemoryPlan,
    /// The weights the rank loads (the tower's is not loaded here; the drafter's are, when it drafts).
    pub weight_bytes: u64,
    /// Whether the PACK's block drafter runs (`--spec dspark|auto`): its weights (inside `mtp.safetensors`), state, taps and plane are
    /// priced, and the loader holds them.
    pub drafter: bool,
    /// Whether that drafter is the trained DFlash2 draft (`--spec dflash2`) instead of the pack's own block drafter.
    pub dflash2: bool,
    pub free_after_weights: u64,
    /// What the device holds for the weights beyond their bytes ([`memory::weight_allocation_padding`]: one unused arena block).
    pub weight_padding_bytes: u64,
    /// Serving images: the tower's weights and one image's encode buffers (0 without images).
    pub tower_bytes: u64,
    /// Serving images: the features of the images in flight (0 without images).
    pub vision_reserve: u64,
}

/// Whether these options run the block drafter: `--spec dspark|auto` with drafting on and a family that offers it. Images are served
/// with it: their rows are ordinary rows of the forward, their taps feed the drafter's context like a text row's.
pub fn dspark_wanted(o: &ServeOptions) -> bool {
    o.drafting && o.spec.uses_dspark() && super::drafters().contains(&"dspark")
}

/// Whether these options run the trained DFlash2 draft (`--spec dflash2`, its pack from `--draft DIR`): it reads the SAME taps the block
/// drafter does, so only one of the two ever runs.
pub fn dflash2_wanted(o: &ServeOptions) -> bool {
    o.drafting && o.spec.uses_dflash2() && o.draft_dir.is_some() && super::drafters().contains(&"dflash2")
}

/// The decode round priced for the DFlash2 draft: the verify window by TOTAL rows of one stream measured on the trained draft's record
/// (`bench/records/2026-11-29-dflash2-pa`: 18.4 / 22.3 / 25.2 / 28.9 / 31.6 / 34.1 / 38.5 ms for 1 to 8 rows, the probe's own windows on
/// the same boot) and the proposal at the one figure it was measured at: 5,958 us for a whole block, bf16, with its 7 head rows. The
/// head's rows are not priced apart from the layers (one measurement, not two), so the whole proposal sits in `layers` and the head's
/// table is the smallest positive entry the cost model takes (1 us, flat: the model refuses a zero step time, and a head priced at
/// nothing would let the planner ask for picks the proposal cannot pay for); a second drafting stream shares the weight read and was
/// not measured apart, and the flat table charges it the one-stream figure (conservative: it can only make the planner ask for fewer
/// drafts, never more).
fn round_cost_dflash2() -> RoundCost {
    const WINDOW_MS: [(usize, usize, f64); 8] =
        [(1, 1, 18.4), (1, 2, 22.3), (1, 3, 25.2), (1, 4, 28.9), (1, 5, 31.6), (1, 6, 34.1), (1, 7, 37.2), (1, 8, 38.5)];
    RoundCost {
        verify: StepCost::from_grid(WINDOW_MS.to_vec()),
        tree_verify: None,
        // the head's rows are inside the proposal's one figure (the cost model refuses a flat-zero table, so the head carries its 1 us
        // floor rather than a Split nobody measured): both lanes applied this fix, kept once
        draft: Some(DraftCost::new(vec![(1, 5.958), (MAX_DRAFT_SEQS_FLAT, 5.958)], vec![(1, 0.001), (DRAFTS_FLAT_ROWS, 0.001)], 0.0)),
        kv_ms_per_token: 7.6e-5,
        kv_pass_ms_per_token: 0.0,
        fixed_ms: 0.0,
    }
}

/// The trained DFlash2 draft's measured conditional survival per draft position (`2026-11-29-dflash2-pa`, all 16 prompts, 5,008 blocks).
pub const DFLASH2_SURVIVAL: &[f64] = &[0.679, 0.694, 0.715, 0.731, 0.757, 0.761, 0.736];
/// The pack drafter's curve as the same object, for the arm without the trained draft (the engine's own class prior is used instead).
pub const PACK_SURVIVAL_FLAT: &[f64] = &[];

/// Streams the DFlash2 proposal table is flat to ([`round_cost_dflash2`]): the four a serving round holds.
const MAX_DRAFT_SEQS_FLAT: usize = 4;

/// How the DFlash2 draft's projections are stored on the device: `bf16` as published, `8` E4M3 with an E8M0 scale a 32x32 tile, `4` E2M1
/// with a scale a row and 32 inputs. `REXL3_INKLING2_LOOP_DRAFT_QUANT`; anything else is refused by name.
pub const ENV_DRAFT_QUANT: &str = "REXL3_INKLING2_LOOP_DRAFT_QUANT";

fn dflash2_quant_from(var: &dyn Fn(&str) -> Option<String>) -> Result<u8, ModelError> {
    match var(ENV_DRAFT_QUANT).as_deref() {
        None | Some("") | Some("bf16" | "0") => Ok(0),
        Some("8") => Ok(8),
        Some("4") => Ok(4),
        Some(v) => Err(ModelError::Config(format!("{ENV_DRAFT_QUANT}={v:?}: bf16, 8 or 4"))),
    }
}

/// The trained DFlash2 draft of `--draft DIR`, loaded for this target: its geometry checked against the target's shapes, then its weights,
/// rings and scratch. Refused when it would leave less than the floor. `head_bits` is the target `lm_head`'s EXL3 width (the draft reads
/// the target's head as its own).
pub(crate) struct LoadedDflash {
    pub draft: crate::draft::Draft,
    /// Device bytes it holds (weights, rings, scratch).
    pub bytes: u64,
    pub form: &'static str,
}

pub(crate) fn load_dflash(
    dir: &std::path::Path,
    cfg: &Inkling2LoopConfig,
    head_bits: usize,
    o: &ServeOptions,
) -> Result<LoadedDflash, ModelError> {
    let quant = dflash2_quant_from(&|n| std::env::var(n).ok())?;
    let expect = crate::draft::DraftExpect {
        hidden: cfg.hidden,
        vocab: cfg.vocab,
        tap_layers: crate::draft::DraftGeom::INKLING2_MINI.tap_layers,
        // the ids index the target's PLANES, not its 24 layers of weights: the looped target has `visits()` (48) blocks and the final
        // norm's output is plane 48, which is exactly the draft's tap list (config.rs, `mtp_config.target_layer_ids`)
        target_layers: cfg.visits() + 1,
    };
    crate::draft::check_draft_pack(dir, &crate::draft::DraftGeom::INKLING2_MINI, &expect)
        .map_err(|e| ModelError::Config(format!("the DFlash2 draft at {}: {e}", dir.display())))?;
    let pack = crate::pack::Pack::open(dir).map_err(|e| ModelError::Config(format!("{}: {e}", dir.display())))?;
    let slots = o.slots;
    let ctx_rows = prefill_rows(o).min(PREFILL_ROWS_MAX).min(2048);
    let (draft, bytes) = crate::draft::Draft::load_geom_quant(
        &pack,
        crate::draft::DraftGeom::INKLING2_MINI,
        head_bits,
        cfg.vocab.next_multiple_of(128),
        slots,
        ctx_rows,
        crate::draft::BLOCK,
        quant,
    )?;
    let form = match quant {
        0 => "bf16",
        8 => "e4m3",
        _ => "e2m1",
    };
    Ok(LoadedDflash { draft, bytes: bytes as u64, form })
}

/// The rows of a prefill chunk for these options.
pub fn prefill_rows(o: &ServeOptions) -> usize {
    o.prefill_chunk.clamp(1, PREFILL_ROWS_MAX)
}

/// The EXL3 groups of the text model the loader reads: every routed expert tensor, the six attention linears of each layer and the
/// unembed.
fn text_groups(cfg: &Inkling2LoopConfig, bits: &PackBits) -> u64 {
    bits.routed.values().sum::<u64>() + cfg.layers as u64 * 6 + 1
}

/// The device bytes `device::load` holds, to the byte: the pack's own weight bytes ([`weights::weight_bytes`], the on-disk figure of
/// the memory-fit notes) less the vision tower and the drafter (not loaded here), less the 4-byte codebook marker each EXL3 group carries on
/// disk (the device keeps the trellis and the two fp16 scale vectors), plus the f32 copies the loader makes of the embedding norm and of
/// layer 0's attention norm (the embedding's rmsnorm and the first AttnRes mix read f32 gammas; the bf16 layer-0 norm stays too).
pub fn loaded_weight_bytes(cfg: &Inkling2LoopConfig, bits: &PackBits) -> u64 {
    let w = weights::weight_bytes(cfg, bits);
    let h = cfg.hidden as u64;
    let on_disk = w.total() - w.vision - w.drafter;
    on_disk - 4 * text_groups(cfg, bits) + (h * 4 - h * 2) + h * 4
}

/// The vision options the plan prices: the tower is loaded when the server asks for images.
fn vision_options(o: &ServeOptions) -> Option<VisionOptions> {
    o.vision.as_ref().map(|_| VisionOptions {
        max_image_tokens: o.max_image_tokens,
        max_images_per_request: VisionOptions::SERVER_DEFAULT.max_images_per_request,
    })
}

/// Whether the pack holds the image tower: its patch embedding and its last projector linear.
pub fn pack_has_tower(inv: &inventory::PackInventory) -> bool {
    let p = gb_cuda::inkling2::vision::PREFIX;
    inv.plain.contains_key(&format!("{p}backbone.embeddings.patch_embedding.weight")) && inv.groups.contains_key(&format!("{p}proj_out"))
}

/// Refuses a pack that has no tower, by name, when images are asked for (the bind claims the tower's tensors in any case: a pack without
/// them is refused there with the first tensor missing).
pub fn refuse_images_without_tower(o: &ServeOptions, inv: &inventory::PackInventory) -> Result<(), ModelError> {
    if o.vision.is_some() && !pack_has_tower(inv) {
        return Err(ModelError::Config(
            "Inkling 2 Mini: this pack has no vision tower (model.visual.*): the loader binds the tower's tensors whether or not images are served, \
             so a pack without them is not one this family can load"
                .into(),
        ));
    }
    Ok(())
}

/// The pack's config against what the kernels are built for, and the drafter's and the tower's geometry when they are used: refused by name
/// before any weight is read.
pub fn refuse_pack(cfg: &Inkling2LoopConfig, o: &ServeOptions) -> Result<(), ModelError> {
    cfg.check_kernel_constants().map_err(ModelError::Config)?;
    if dspark_wanted(o) {
        super::draft::DraftGeometry::from_config(cfg).map_err(ModelError::Config)?;
    }
    if o.vision.is_some() {
        vision::check_config(cfg)?;
    }
    Ok(())
}

/// What this engine does not serve, refused by name: a flag that is silently ignored would let an operator believe it runs.
pub fn refuse_unsupported(o: &ServeOptions) -> Result<(), ModelError> {
    refuse_unsupported_with(o, &|n| std::env::var(n).ok())
}

/// [`refuse_unsupported`] over any source of environment variables (the knobs the boot reads are all checked here, before a byte of the
/// 14 GiB is loaded).
pub fn refuse_unsupported_with(o: &ServeOptions, var: &dyn Fn(&str) -> Option<String>) -> Result<(), ModelError> {
    spec_tokens_from(var)?;
    spec_policy_from(var)?;
    spec_learn_from(var)?;
    spec_copy_from(var)?;
    crate::serve::interactive_prefix_config_from(var)?;
    dflash2_quant_from(var)?;
    if o.draft_dir.is_some() && !(o.drafting && o.spec.uses_dflash2()) {
        return Err(ModelError::Config(format!(
            "Inkling 2 Mini: --draft DIR is used only by --spec dflash2 (got --spec {}): the pack's own drafter (--spec dspark) needs no \
             directory, and --draft with it would run neither",
            o.spec
        )));
    }
    if o.drafting && o.spec == SpecMode::Dflash2 && o.draft_dir.is_none() {
        return Err(ModelError::Config(
            "Inkling 2 Mini: --spec dflash2 drafts with the trained DFlash2 draft, which is loaded from --draft DIR: pass it (the recipe's \
             DRAFT_DIR)"
                .into(),
        ));
    }
    if dflash2_wanted(o) && !matches!(o.prefix_cache.request(), CacheRequest::Off) {
        // the draft's context rings are not in the snapshot yet: a restore would draft on a ring that no longer matches the sequence
        return Err(ModelError::Config(
            "Inkling 2 Mini: --spec dflash2 with a prefix cache would draft on rings a snapshot does not carry (a restored slot's context \
             would be stale): pass --prefix-cache off"
                .into(),
        ));
    }
    if o.drafting && o.spec == SpecMode::Mtp {
        return Err(ModelError::Config("Inkling 2 Mini: --spec mtp: this pack has a block drafter, not an MTP head; pass --spec dspark".into()));
    }
    if o.prefix_pool {
        return Err(ModelError::Config(
            "Inkling 2 Mini: --prefix-cache pool is not built (the cache keeps its snapshots in a region of its own); pass --prefix-cache on"
                .into(),
        ));
    }
    if o.tp.as_ref().is_some_and(|t| t.is_group()) {
        return Err(ModelError::Config("Inkling 2 Mini runs on one rank: a tensor-parallel group is not supported".into()));
    }
    Ok(())
}

/// The key namespace of this pack's snapshots: the pack's identity (its fingerprint), the KV format, the page size, the window of the
/// rings and whether the snapshot carries the block drafter's state (its layout differs). A different pack or cache format is a different
/// namespace, so entries are never shared across them.
pub fn prefix_namespace(pack_fingerprint: &str, drafter: bool) -> u64 {
    let text = format!(
        "rexl3-inkling2-loop-prefix-cache-v1|{pack_fingerprint}|kv=int8|page={}|ring={}|state=bf16-rings+bf16-conv|drafter={}",
        memory::PAGE_TOKENS,
        gb_cuda::inkling2_attn::RING_ROWS,
        if drafter { "dspark-rings+frnn" } else { "none" }
    );
    text.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3))
}

/// The KV element type the process is configured for: int8 is the only one this family runs.
pub fn kv_dtype() -> Result<String, ModelError> {
    let d = gb_cuda::nemotron_attn::configured_kv_dtype().map_err(ModelError::Config)?;
    if d != gb_cuda::nemotron_attn::KvDtype::Int8 {
        return Err(ModelError::Config(format!(
            "Inkling 2 Mini keeps its global visits' KV in int8 pages only: pass --kv-dtype int8 (got {})",
            d.name()
        )));
    }
    Ok(d.name().to_string())
}

/// The block drafter's resident weights: the pack's tensors and the fold of its Markov head into the unembed.
pub fn drafter_weight_bytes(cfg: &Inkling2LoopConfig, bits: &PackBits) -> u64 {
    memory::draft_weight_bytes(cfg, bits)
}

/// The plan from `free` bytes (the memory the box offers before the weights are read).
pub fn plan_with_free(
    cfg: &Inkling2LoopConfig,
    bits: &PackBits,
    o: &ServeOptions,
    cuda_free: u64,
    host: Option<&MemInfo>,
) -> Result<ServePlan, ModelError> {
    // `drafter` prices the PACK's own block drafter (its weights are inside `mtp.safetensors`, its plane and rings are its state); the
    // DFlash2 pack is loaded from `--draft DIR` before this plan runs, so the device's free memory (`cuda_free`) already excludes it and
    // the loader holds none of the pack's drafter (`device::load` skips it, then, as it always has)
    let drafter = dspark_wanted(o);
    let dflash2 = dflash2_wanted(o);
    let weight_bytes = loaded_weight_bytes(cfg, bits) + if drafter { drafter_weight_bytes(cfg, bits) } else { 0 };
    let max_context = o.max_model_len.min(cfg.model_max_length);
    let mo0 = ModelOptions { slots: 1, kv_pages: 1, max_context, prefill_rows: prefill_rows(o), window_rows: o.window_rows };
    let mem = MemoryOptions {
        window_rows: mo0.window_rows,
        prefill_rows: mo0.prefill_rows,
        max_context,
        mtp: drafter,
        vision: None,
        trees: false,
    };
    let vision = vision_options(o);
    let mem = MemoryOptions { vision, ..mem };
    let profile = memory::memory_profile(cfg, bits, &mem).map_err(|e| ModelError::Config(e.to_string()))?;
    let tower = profile.vision().map_or(0, |v| v.weight_bytes.unwrap_or(0) + v.encoder_scratch_bytes);
    let weight_padding_bytes = memory::weight_allocation_padding(cfg, bits);
    let planning_free = hostmem::planning_free(cuda_free, host);
    let free = planning_free.saturating_sub(weight_bytes + weight_padding_bytes + tower);
    let reserve = |slots: usize| -> Result<u64, gb_sched::MemoryError> {
        vision.map_or(Ok(0), |v| profile.vision_reserve_bytes(0, v.concurrent_images(slots)))
    };
    let cap = |slots: usize| o.kv_tokens.map_or(max_context as u64 * slots as u64, |t| t as u64);
    let plan_at = |slots: usize| {
        let vr = reserve(slots).map_err(|_| crate::plan::PlanError::Overflow("the vision reserve"))?;
        plan_memory_cached_windowed(
            &profile,
            free,
            o.floor_bytes,
            slots,
            cap(slots),
            vr,
            o.prefix_cache.request(),
            memory::snapshot_bytes(cfg, drafter),
            0,
            max_context as u64,
        )
    };
    let choice = choose_slots(o.slots, o.slots_auto, cap(o.slots), plan_at).map_err(|e| {
        ModelError::Config(format!(
            "inkling2_loop memory plan: {e}; MemAvailable after the weights {:.1} GiB (the tower's {:.2} GiB among them)",
            gib(free),
            gib(tower)
        ))
    })?;
    let p = &choice.plan;
    if p.kv_tokens < (max_context as u64).min(cap(choice.slots)) {
        return Err(ModelError::Config(format!(
            "inkling2_loop memory plan: the KV pool holds {} tokens, less than one {max_context}-token context; lower --max-model-len or \
             --slots, or free memory (MemAvailable after the weights {:.1} GiB, floor {:.1} GiB)",
            p.kv_tokens,
            gib(free),
            gib(o.floor_bytes)
        )));
    }
    if o.prefix_cache == PrefixCacheOption::On && !p.cache.enabled() {
        return Err(ModelError::Config(format!(
            "inkling2_loop: --prefix-cache on, and the plan leaves {:.2} GiB beside the KV pool: not enough for a cache (a snapshot slot is \
             {:.0} MiB); lower --max-model-len or --slots, lower the floor (REXL3_MEMORY_FLOOR_GIB) or start with --prefix-cache auto|off",
            gib(p.spare_bytes),
            memory::snapshot_bytes(cfg, drafter) as f64 / 1048576.0
        )));
    }
    // the pool holds the cache's pages on top of the pages admission hands out
    let model = ModelOptions { slots: choice.slots, kv_pages: p.kv_blocks + p.cache.page_blocks, ..mo0 };
    let vision_reserve = reserve(choice.slots).map_err(|e| ModelError::Config(e.to_string()))?;
    Ok(ServePlan {
        requested_slots: choice.requested,
        model,
        profile,
        plan: choice.plan,
        weight_bytes,
        drafter,
        dflash2,
        free_after_weights: free,
        weight_padding_bytes,
        tower_bytes: tower,
        vision_reserve,
    })
}

/// The plan from the memory the box has now (the pack is read for its widths).
pub fn plan_rank(cfg: &Inkling2LoopConfig, bits: &PackBits, o: &ServeOptions) -> Result<ServePlan, ModelError> {
    kv_dtype()?;
    let (cuda_free, _) = gb_cuda::rt::mem_info()?;
    let host = MemInfo::read();
    eprintln!("{}", hostmem::memory_view_line(cuda_free as u64, host.as_ref(), o.floor_bytes));
    plan_with_free(cfg, bits, o, cuda_free as u64, host.as_ref())
}

/// Whether the planner takes the cache out of the spare memory (`--prefix-cache auto|on`: a share of what the pool left) rather than
/// before the pool is sized (`--prefix-cache-mib N`: a fixed region, already out of `spare_bytes`).
fn cache_is_in_spare(o: &ServeOptions) -> bool {
    matches!(o.prefix_cache, PrefixCacheOption::Auto | PrefixCacheOption::On)
}

/// What the box is predicted to have as MemAvailable once the engine is ready: the floor, the variable part the plan holds back
/// ([`memory::ACTIVATION_RESERVE`]: graph captures and the pages the first requests touch), the vision features not yet held, and what
/// the plan left spare after the cache. Every fixed item (the weights and their allocation padding, the tower, the KV pool, the slot state,
/// the cache, the step buffers) is already out of it: for `auto` and `on` the cache is taken from `spare_bytes` here, for a fixed
/// `--prefix-cache-mib` the planner took it out of the allocatable memory before the pool and `spare_bytes` is already after it.
/// The planner refuses a box that cannot hold the floor, the reserve and the pool (`not enough memory`), so this is at least
/// floor + reserve for every plan that exists.
pub fn predicted_ready_bytes(sp: &ServePlan, o: &ServeOptions) -> u64 {
    let p = &sp.plan;
    let cache_from_spare = if cache_is_in_spare(o) { p.cache.bytes() } else { 0 };
    o.floor_bytes + memory::ACTIVATION_RESERVE + p.vision_reserve_bytes + p.spare_bytes.saturating_sub(cache_from_spare)
}

/// The fixed overhead beyond the weights' bytes, the KV pool, the slot state and the cache: the weights' allocation padding, the priced
/// step buffers (the loop's, the attention's, the MoE's, the lanes') and a full window of per-row history.
pub fn fixed_overhead_bytes(sp: &ServePlan) -> u64 {
    sp.weight_padding_bytes + sp.profile.scratch_bytes() + sp.profile.window_record_bytes()
}

/// The capacity line of a plan.
pub fn capacity_line(sp: &ServePlan, o: &ServeOptions) -> String {
    let p = &sp.plan;
    format!(
        "rexl3 event=inkling2_loop_plan slots={} max_context={} kv_pages={} kv_tokens={} kv_gib={:.2} lanes_at_max_context={} \
         weights_gib={:.2} free_after_gib={:.2} floor_gib={:.2} reserve_gib={:.2} state_mib_per_slot={:.1} kv_bytes_per_token={} \
         kv_dtype=int8 drafter={} prefix_cache={} prefix_entries={} prefix_pages={} prefix_gib={:.2} prefix_reach_tokens={} \
         spare_gib={:.2} tower_gib={:.2} vision_reserve_gib={:.2} weights_alloc_padding_gib={:.2} \
         step_buffers_gib={:.2} fixed_overhead_gib={:.2} predicted_ready_available_gib={:.2}",
        sp.model.slots,
        sp.model.max_context,
        p.kv_blocks,
        p.kv_tokens,
        gib(p.kv_blocks as u64 * p.block_bytes),
        p.kv_tokens / sp.model.max_context as u64,
        gib(sp.weight_bytes),
        gib(sp.free_after_weights),
        gib(o.floor_bytes),
        gib(p.engine_reserve_bytes),
        p.state_bytes_per_slot as f64 / 1048576.0,
        sp.profile.kv_bytes_per_token(),
        if sp.dflash2 {
            "dflash2"
        } else if sp.drafter {
            "dspark"
        } else {
            "none"
        },
        if p.cache.enabled() { "on" } else { "off" },
        p.cache.snapshot_slots,
        p.cache.page_blocks,
        gib(p.cache.bytes()),
        p.cache.reach_tokens(),
        gib(p.spare_bytes),
        gib(sp.tower_bytes),
        gib(sp.vision_reserve),
        gib(sp.weight_padding_bytes),
        gib(sp.profile.scratch_bytes()),
        gib(fixed_overhead_bytes(sp)),
        gib(predicted_ready_bytes(sp, o)),
    )
}

impl LoopRank for Inkling2LoopRank {
    fn has_drafter(&self) -> bool {
        Inkling2LoopRank::has_drafter(self)
    }
    fn propose(&mut self, reqs: &[(usize, u32, usize)]) -> Result<Vec<Option<Vec<u32>>>, ModelError> {
        Ok(Inkling2LoopRank::propose(self, reqs)?.into_iter().map(|b| b.map(|a| a.to_vec())).collect())
    }
    fn chain(
        &mut self,
        asks: &[(usize, u32, usize, usize)],
        b: &RowBatch,
        count: usize,
    ) -> Result<Option<(Vec<Vec<u32>>, Candidates)>, ModelError> {
        Inkling2LoopRank::chain_round(self, asks, b, count)
    }
    fn vocab_size(&self) -> usize {
        Inkling2LoopRank::vocab_size(self)
    }
    fn begin_slot(&mut self, slot: usize) -> Result<(), ModelError> {
        Inkling2LoopRank::begin_slot(self, slot)
    }
    fn end_slot(&mut self, slot: usize) {
        Inkling2LoopRank::end_slot(self, slot)
    }
    fn enable_snapshots(&mut self, slots: usize) -> Result<u64, ModelError> {
        Inkling2LoopRank::enable_snapshots(self, slots)
    }
    fn free_snapshots(&self) -> usize {
        Inkling2LoopRank::free_snapshots(self)
    }
    fn take_snapshot(&mut self, slot: usize, len: usize) -> Result<Option<(u32, Vec<u32>)>, ModelError> {
        Inkling2LoopRank::take_snapshot(self, slot, len)
    }
    fn restore_prefix(&mut self, slot: usize, snap: u32, pages: &[u32], len: usize) -> Result<(), ModelError> {
        Inkling2LoopRank::restore_prefix(self, slot, snap, pages, len)
    }
    fn release_prefix(&mut self, snap: u32, pages: &[u32]) {
        Inkling2LoopRank::release_prefix(self, snap, pages)
    }
    fn prefill_chunk(&mut self, b: &RowBatch, want: Option<usize>) -> Result<Option<Candidates>, ModelError> {
        Inkling2LoopRank::prefill_chunk(self, b, want)
    }
    fn prefill_chunk_mm(
        &mut self,
        b: &RowBatch,
        want: Option<usize>,
        splices: &[super::vision::LoopSplice],
    ) -> Result<Option<Candidates>, ModelError> {
        Inkling2LoopRank::prefill_chunk_mm(self, b, want, splices)
    }
    fn window_candidates(&mut self, b: &RowBatch, count: usize) -> Result<Candidates, ModelError> {
        Inkling2LoopRank::window_candidates(self, b, count)
    }
    fn commit(&mut self, slot: usize, keep: usize) {
        Inkling2LoopRank::commit(self, slot, keep)
    }
    fn flush(&mut self) -> Result<(), ModelError> {
        Inkling2LoopRank::flush(self)
    }
    fn has_dflash(&self) -> bool {
        Inkling2LoopRank::has_dflash(self)
    }
    fn prompt_len(&self, slot: usize) -> usize {
        Inkling2LoopRank::prompt_len(self, slot)
    }
    fn propose_picked(
        &mut self,
        reqs: &[(usize, u32, usize)],
        picks: &[super::model::Pick],
    ) -> Result<Vec<Option<Vec<u32>>>, ModelError> {
        // an empty pick list is the rank's own choice (one drafter attached): `propose_picked` handles both
        Ok(Inkling2LoopRank::propose_picked(self, reqs, picks)?.into_iter().map(|b| b.map(|a| a.to_vec())).collect())
    }
    fn graph_counters(&self) -> Option<gb_engine::GraphCounters> {
        Some(super::graphs::counters_of(&self.graph_stats()))
    }
}

/// The boot: the pack read and bound, the plan, the weights on the device, the rank, the engine.
pub fn build(fam: &FamilyPlan, ctx: &BuildCtx<'_>, cfg: &Inkling2LoopConfig) -> Result<Box<dyn ServeEngine>, ModelError> {
    let o = ctx.options;
    refuse_unsupported(o)?;
    super::bootmem::stage("boot_start");
    let (ck, inv) = inventory::scan(&fam.dir).map_err(ModelError::Config)?;
    refuse_images_without_tower(o, &inv)?;
    let w = bind::bind(cfg, &inv).map_err(|e| ModelError::Config(e.to_string()))?;
    let bits = w.census().pack_bits().map_err(ModelError::Config)?;
    // the config against the kernels (target, drafter, tower), before any weight is read
    refuse_pack(cfg, o)?;
    // the trained DFlash2 draft is loaded BEFORE the plan: its bytes are then the device's own (the plan reads the free memory the device
    // has now), exactly as the weights' would be, and no figure of the plan has to guess at it
    let dflash = match o.draft_dir.as_deref().filter(|_| dflash2_wanted(o)) {
        Some(dir) => {
            let t = std::time::Instant::now();
            let d = load_dflash(dir, cfg, w.unembed.bits() as usize, o)?;
            eprintln!(
                "rexl3 event=inkling2_loop_dflash_loaded dir=\"{}\" form={} bytes={} slots={} load_s={:.2}",
                dir.display(),
                d.form,
                d.bytes,
                o.slots,
                t.elapsed().as_secs_f64()
            );
            boot::fact("draft_form", d.form.to_string());
            boot::fact("draft_bytes", d.bytes.to_string());
            Some(d)
        }
        None => None,
    };
    super::bootmem::stage("draft_loaded");
    let sp = plan_rank(cfg, &bits, o)?;
    super::bootmem::stage("planned");
    if sp.model.slots < sp.requested_slots {
        eprintln!("rexl3 event=slots_shrunk requested={} granted={}", sp.requested_slots, sp.model.slots);
    }
    eprintln!("{}", capacity_line(&sp, o));
    boot::fact("kv_dtype", "int8".to_string());
    boot::fact("slots", sp.model.slots.to_string());
    boot::fact("kv_pages", sp.plan.kv_blocks.to_string());
    boot::fact("kv_tokens", sp.plan.kv_tokens.to_string());
    boot::fact("spec", o.spec.to_string());
    boot::fact("drafter", if dflash2_wanted(o) { "dflash2" } else if sp.drafter { "dspark" } else { "none" });
    // the capacity line's cache is what the plan carved out; the boot facts and the log say it again, and why when it is off
    let cache = sp.plan.cache;
    if cache.enabled() {
        eprintln!(
            "rexl3 event=prefix_cache_plan entries={} pages={} gib={:.2} spare_gib={:.2} reach_tokens={} window={}",
            cache.snapshot_slots,
            cache.page_blocks,
            gib(cache.bytes()),
            gib(sp.plan.spare_bytes),
            cache.reach_tokens(),
            sp.model.max_context
        );
        boot::fact("prefix_cache", format!("{} entries, {:.2} GiB", cache.snapshot_slots, gib(cache.bytes())));
        boot::fact("prefix_cache_reach_tokens", cache.reach_tokens().to_string());
    } else {
        let why = match o.prefix_cache.request() {
            CacheRequest::Off => "off",
            _ => "no spare memory for two entries after the KV pool (pass --prefix-cache-mib to carve one out of it)",
        };
        eprintln!("rexl3 event=prefix_cache_plan entries=0 reason=\"{why}\" spare_gib={:.2}", gib(sp.plan.spare_bytes));
        boot::fact("prefix_cache", why);
    }
    let dw = device::load(cfg, &fam.dir, &ck, &inv, &w).map_err(|e| {
        crate::serve::allocation_error("the weights", e, sp.weight_bytes, o.floor_bytes, MemInfo::read().as_ref())
    })?;
    // the plan priced the DSpark drafter's weights only when DSpark drafts (they are inside the pack); a DFlash2 draft is loaded from
    // its own directory before the plan runs, so its bytes were never in `sp.weight_bytes` and nothing may be taken off for it
    let drafter_planned = if sp.drafter && dspark_wanted(o) { drafter_weight_bytes(cfg, &bits) } else { 0 };
    let target_planned = sp.weight_bytes - drafter_planned;
    // the KV pool was sized from the plan: a loader that holds more than the plan priced (and its arena's slack) has taken the pool's room
    if dw.bytes > target_planned + sp.weight_padding_bytes {
        return Err(ModelError::Config(format!(
            "inkling2_loop: the loader holds {} bytes of weights, the plan priced {} (+ {} of arena slack): the KV pool was sized from the plan; \
             fix engine::loaded_weight_bytes or device::load",
            dw.bytes, target_planned, sp.weight_padding_bytes
        )));
    }
    if dw.bytes != target_planned {
        eprintln!(
            "rexl3 level=warn event=inkling2_loop_weights_differ planned={} loaded={} delta={} \
             (the plan's weight model and the loader disagree: fix engine::loaded_weight_bytes or device::load, the plan prices the loaded bytes)",
            target_planned,
            dw.bytes,
            target_planned as i64 - dw.bytes as i64
        );
    }
    boot::mark("weights_loaded", Some(gib(dw.bytes)));
    super::bootmem::stage("weights_loaded");
    let mut rank = Inkling2LoopRank::new(cfg.clone(), dw, sp.model.clone())?;
    if let Some(d) = dflash {
        let t = std::time::Instant::now();
        let (weights, state) = rank.attach_dflash(d.draft)?;
        eprintln!(
            "rexl3 event=inkling2_loop_dflash_attached weight_bytes={weights} taps_bytes={state} slots={} form={} load_s={:.2}",
            sp.model.slots,
            d.form,
            t.elapsed().as_secs_f64()
        );
        boot::mark("drafter_loaded", Some(gib(weights + state)));
        super::bootmem::stage("drafter_loaded");
    }
    if sp.drafter {
        let t = std::time::Instant::now();
        let host = super::draft::load(&fam.dir, &inv, &w.drafter).map_err(ModelError::Config)?;
        let (weights, state) = rank.attach_drafter(&host, DRAFT_MAX_REQS)?;
        let planned = drafter_weight_bytes(cfg, &bits);
        eprintln!(
            "rexl3 event=inkling2_loop_drafter_loaded weight_bytes={weights} planned_weight_bytes={planned} state_and_scratch_bytes={state} \
             slots={} pages={} plane=int8 load_s={:.2}",
            sp.model.slots,
            sp.model.kv_pages,
            t.elapsed().as_secs_f64()
        );
        if weights != planned {
            eprintln!(
                "rexl3 level=warn event=inkling2_loop_drafter_weights_differ planned={planned} loaded={weights} delta={} (fix \
                 memory::draft_weight_bytes: the plan prices the loaded bytes)",
                planned as i64 - weights as i64
            );
        }
        boot::mark("drafter_loaded", Some(gib(weights + state)));
        super::bootmem::stage("drafter_loaded");
    }
    // the tower, after the rank's weights (its bytes were taken out of the plan)
    let tower = match vision_options(o) {
        Some(v) => {
            let pack =
                crate::pack::Pack::open(&fam.dir).map_err(|e| ModelError::Config(format!("{}: {e}", fam.dir.display())))?;
            let enc = LoopEncoder::from_pack(&pack, cfg, o, FeatureBudget::new(sp.vision_reserve))?;
            eprintln!(
                "rexl3 event=inkling2_loop_vision_loaded tokens={} planned_tower_gib={:.3} scratch_mib={:.1} scratch_bytes={} features_reserve_gib={:.2}",
                v.max_image_tokens,
                gib(sp.tower_bytes),
                enc.scratch_allocated() as f64 / 1048576.0,
                enc.scratch_allocated(),
                gib(sp.vision_reserve)
            );
            Some((enc, v))
        }
        None => None,
    };
    super::bootmem::stage("vision_tower");
    let mut backend = Inkling2LoopBackend::new(rank, sp.model.prefill_rows, sp.model.slots, sp.model.window_rows)?;
    if cache.enabled() {
        backend = backend.with_prefix_cache(prefix_namespace(&crate::fingerprint::fingerprint(&ck), sp.drafter), cache)?;
    }
    super::bootmem::stage("prefix_cache_arena");
    let admission = sp
        .plan
        .admission(ModelMemory::from_profile(&sp.profile, 0, 0), sp.model.slots, sp.model.max_context)
        .map_err(|e| ModelError::Config(e.to_string()))?;
    let window = sp.model.window_rows;
    let cost = CostModel::from_table(vec![(1, 1.0), (window, 1.0)]);
    boot::mark("kv_planned", Some(gib(sp.plan.kv_tokens * sp.profile.kv_bytes_per_token())));
    // the copy drafter serves the streams the block drafter cannot (`auto`), or alone (`copy`)
    let copy = o.drafting && o.spec.uses_copy();
    let drafting = sp.drafter || sp.dflash2 || copy;
    let max_drafts = spec_tokens()?;
    let make: Box<dyn Fn() -> Box<dyn Drafter>> = if copy {
        Box::new(move || Box::new(gb_spec::CopyDrafter::new(8, max_drafts)))
    } else {
        Box::new(|| Box::new(NoDrafts))
    };
    let engine = Engine::new(backend, admission, EngineConfig { max_rows: window, max_drafts, cost, drafting }, make);
    let engine = if cache.enabled() { engine.with_prefix_cache(interactive_prefix_config_from_env()?) } else { engine };
    super::bootmem::stage("engine_ready");
    let policy = spec_policy()?;
    let learn = spec_learn()?;
    let relax = spec_relax_from(&|n| std::env::var(n).ok())?;
    let engine = match policy {
        Some(p) if drafting => engine
            .with_budget(p, if dflash2_wanted(o) && !sp.drafter { round_cost_dflash2() } else { round_cost(sp.drafter) })
            .with_learning(learn)
            .with_idle_relax(relax)
            // the trained draft's own survival does not collapse with depth (`2026-11-29-dflash2-pa`: 0.679 / 0.694 / 0.715 / 0.731 /
            // 0.757 / 0.761 / 0.736 over its seven positions), so the budget prices it with that curve, not the pack drafter's 0.15-0.4
            // OFF by default (`REXL3_DRAFT_SURVIVAL=1`): measured on the harness, prose depth 5 is 63.9 tok/s against depth 3's 67.7, so the
            // phase-A curve overstates what the served round collects and pricing it in would deepen prose into a loss
            .with_draft_survival(if dflash2_wanted(o) && std::env::var("REXL3_DRAFT_SURVIVAL").is_ok_and(|v| v == "1") {
                DFLASH2_SURVIVAL
            } else {
                PACK_SURVIVAL_FLAT
            }),
        _ => engine,
    };
    // the copy hybrid needs the plan budget (it prices a copy draft against the block drafter's) and the block drafter to choose against
    let engine = match (spec_copy_from(&|n| std::env::var(n).ok())?, policy) {
        (Some(h), Some(BudgetPolicy::Plan)) if sp.drafter => engine.with_copy_hybrid(h),
        _ => engine,
    };
    boot::fact(
        "spec_budget",
        match (drafting, policy) {
            (false, _) => "none".to_string(),
            (true, None) => format!("fixed, {max_drafts} drafts"),
            (true, Some(p)) => format!("{p:?}, {max_drafts} drafts"),
        },
    );
    // the encoder is published only now that the engine exists: a request that carries an image cannot arrive before
    if let (Some((enc, v)), Some(slot)) = (tower, o.vision.as_ref()) {
        let _ = slot.set(Arc::new(crate::serve::VisionService::new(Box::new(enc), v.max_image_tokens)));
        eprintln!("rexl3 event=vision_ready family=inkling2_loop tokens={}", v.max_image_tokens);
    }
    Ok(Box::new(engine))
}

#[cfg(test)]
mod tests {
    use super::super::config::tests::cfg;
    use super::Inkling2LoopConfig;
    use super::*;
    use std::collections::BTreeMap;

    const LANE: usize = 1_048_576;

    /// The widths of the shipped pack (the weights test's): 7,944 routed tensors at 4 bits and 1,272 at 5, 6-bit attention.
    fn shipped_bits() -> PackBits {
        PackBits { routed: BTreeMap::from([(4, 7944), (5, 1272)]), attention: 6, unembed: 6, vision: 6, drafter: 4 }
    }

    fn options(slots: usize, max_len: usize) -> ServeOptions {
        let mut o = ServeOptions::new(std::path::PathBuf::from("/nonexistent"));
        o.slots = slots;
        o.slots_auto = false;
        o.max_model_len = max_len;
        o.drafting = false;
        o.vision = None;
        o.prefix_cache = PrefixCacheOption::Off;
        // the floor the tests state, whatever REXL3_MEMORY_FLOOR_GIB says in the environment
        o.floor_bytes = 8 << 30;
        o
    }

    fn host_mib(mib: u64) -> MemInfo {
        MemInfo { total: 121 << 30, free: mib << 20, available: mib << 20, cached: 0 }
    }

    fn host(avail_gib: f64) -> MemInfo {
        let bytes = (avail_gib * (1u64 << 30) as f64) as u64;
        MemInfo { total: 121 << 30, free: bytes, available: bytes, cached: 0 }
    }

    #[test]
    fn the_loaded_weights_leave_out_the_tower_and_the_drafter() {
        // the memory-fit notes: 14.000 GiB less the tower's 0.226 and the drafter's 0.220
        let b = loaded_weight_bytes(&cfg(), &shipped_bits());
        assert_eq!(format!("{:.3}", b as f64 / (1u64 << 30) as f64), "13.553");
    }

    /// The loader's own total on node-4 and node-2 (`event=inkling2_loop_load ... gib` and the weights-differ warning of the boots before
    /// this model was exact: planned 14,552,922,948, loaded 14,552,899,328). 23,620 bytes were: 9,361 groups x 4 B codebook marker the
    /// device does not keep (37,444), less the f32 copies of the embedding norm (4,608 more than the bf16 the plan counted) and of layer
    /// 0's attention norm (9,216).
    #[test]
    fn the_plan_prices_what_the_loader_holds_to_the_byte() {
        let (c, bits) = (cfg(), shipped_bits());
        assert_eq!(text_groups(&c, &bits), 9216 + 24 * 6 + 1);
        assert_eq!(loaded_weight_bytes(&c, &bits), 14_552_899_328);
    }

    /// The same figure from the real pack's headers: its widths counted by the bind, priced by the model. Skipped without
    /// `REXL3_INKLING2_LOOP_DIR` (the lab runs it on a node: `the lab test script test`).
    #[test]
    fn the_real_packs_headers_price_to_the_loaders_total() {
        let Some(dir) = std::env::var_os("REXL3_INKLING2_LOOP_DIR") else {
            eprintln!("skipped: REXL3_INKLING2_LOOP_DIR is not set");
            return;
        };
        let dir = std::path::PathBuf::from(dir);
        let c = Inkling2LoopConfig::from_dir(&dir).unwrap();
        let inv = inventory::from_pack(&dir).unwrap();
        let bits = bind::bind(&c, &inv).unwrap().census().pack_bits().unwrap();
        assert_eq!(loaded_weight_bytes(&c, &bits), 14_552_899_328);
    }

    /// the memory-fit notes, "KV per token": 16,512 B a token in int8 without the drafter's plane; four 262,144-token lanes are 16.125 GiB.
    #[test]
    fn the_bootstrap_plan_holds_four_lanes_at_the_fit_md_kv_size() {
        let o = options(4, 262_144);
        let sp = plan_with_free(&cfg(), &shipped_bits(), &o, 100 << 30, Some(&host(100.0))).unwrap();
        assert_eq!((sp.model.slots, sp.model.max_context), (4, 262_144));
        assert_eq!(sp.profile.kv_bytes_per_token(), 16_512);
        assert_eq!(sp.plan.kv_tokens, 4 * 262_144);
        // the planner rounds the pool up by a block a slot
        assert_eq!((sp.model.kv_pages, sp.plan.kv_blocks), (4100, 4100));
        assert_eq!(format!("{:.2}", sp.plan.kv_blocks as f64 * sp.plan.block_bytes as f64 / (1u64 << 30) as f64), "16.14");
        let line = capacity_line(&sp, &o);
        assert!(line.contains("slots=4 max_context=262144 kv_pages=4100 kv_tokens=1048576"), "{line}");
        assert!(line.contains("lanes_at_max_context=4") && line.contains("kv_dtype=int8 drafter=none prefix_cache=off"), "{line}");
    }

    #[test]
    fn a_box_too_small_for_one_context_is_refused_by_name() {
        let o = options(1, LANE);
        let e = plan_with_free(&cfg(), &shipped_bits(), &o, 20 << 30, Some(&host(20.0))).unwrap_err().to_string();
        assert!(e.contains("memory plan"), "{e}");
        // 20.3 GiB of weights as allocated, a 16.1 GiB pool, 3.7 GiB of buffers, the 2 GiB variable part and the 8 GiB floor: 60 GiB holds it
        assert!(plan_with_free(&cfg(), &shipped_bits(), &o, 60 << 30, Some(&host(60.0))).is_ok());
    }

    /// A pool that cannot hold every lane's whole window is allowed to hold fewer tokens than `slots x max_context`, never less
    /// than one context.
    #[test]
    fn a_pool_short_of_every_lane_still_holds_one_whole_context() {
        let o = options(4, LANE);
        let sp = plan_with_free(&cfg(), &shipped_bits(), &o, 60 << 30, Some(&host(60.0))).unwrap();
        assert!(sp.plan.kv_tokens >= LANE as u64 && sp.plan.kv_tokens < 4 * LANE as u64, "{}", sp.plan.kv_tokens);
        assert_eq!(sp.model.slots, 4);
    }

    #[test]
    fn images_take_the_tower_and_the_feature_reserve_out_of_the_plan() {
        let mut o = options(4, 262_144);
        let text = plan_with_free(&cfg(), &shipped_bits(), &o, 100 << 30, Some(&host(100.0))).unwrap();
        assert_eq!((text.tower_bytes, text.vision_reserve), (0, 0));
        o.vision = Some(Default::default());
        let sp = plan_with_free(&cfg(), &shipped_bits(), &o, 100 << 30, Some(&host(100.0))).unwrap();
        let v = sp.profile.vision().unwrap();
        assert_eq!(sp.tower_bytes, v.weight_bytes.unwrap() + v.encoder_scratch_bytes);
        assert!(sp.vision_reserve >= v.feature_bytes_per_image, "{}", sp.vision_reserve);
        assert_eq!(sp.free_after_weights, text.free_after_weights - sp.tower_bytes);
        // the line reports both
        assert!(capacity_line(&sp, &o).contains("tower_gib=0."), "{}", capacity_line(&sp, &o));
        // the pool is the same: the tower comes out of the spare memory
        assert_eq!(sp.plan.kv_tokens, text.plan.kv_tokens);
    }

    /// A pack that lacks any one of the tower's two anchors (its patch embedding, its last projector linear) is not a pack with a tower:
    /// images are refused by name, one key at a time (the check is an `and`, so a pack with either key alone is still refused).
    #[test]
    fn a_pack_missing_either_tower_anchor_refuses_images_by_name() {
        let inv = inventory::from_table(include_str!("../../../../../testdata/inkling2_loop/tensor_inventory.tsv")).unwrap();
        let p = gb_cuda::inkling2::vision::PREFIX;
        assert!(pack_has_tower(&inv));
        let mut o = options(1, 4096);
        o.vision = Some(Default::default());
        assert!(refuse_images_without_tower(&o, &inv).is_ok());
        let mut no_patch = inv.clone();
        assert!(no_patch.plain.remove(&format!("{p}backbone.embeddings.patch_embedding.weight")).is_some());
        let mut no_proj = inv.clone();
        assert!(no_proj.groups.remove(&format!("{p}proj_out")).is_some());
        for (what, pack) in [("patch embedding", &no_patch), ("proj_out", &no_proj)] {
            assert!(!pack_has_tower(pack), "{what}");
            let e = refuse_images_without_tower(&o, pack).unwrap_err().to_string();
            assert!(e.contains("this pack has no vision tower") && !e.contains("pass --no-vision"), "{what}: {e}");
            // with images off the check does not apply
            o.vision = None;
            assert!(refuse_images_without_tower(&o, pack).is_ok(), "{what}");
            o.vision = Some(Default::default());
        }
    }

    /// What the engine owns of "a request past the window": its admission refuses a sequence of window + 1 tokens (prompt + generation)
    /// and a prompt that fills the window, and holds the limit at the window, not at the 4-lane pool of 1,048,576 tokens. A `max_tokens`
    /// past the room is *clamped* by the server for every family (`http.rs length_budget`, `crates/server/tests/abuse.rs`
    /// `a_huge_max_tokens_is_clamped_to_the_window_and_the_reply_ends_at_length`): it is no admission error.
    #[test]
    fn the_admission_limit_is_the_window_not_the_pool() {
        let o = options(4, 262_144);
        let sp = plan_with_free(&cfg(), &shipped_bits(), &o, 100 << 30, Some(&host(100.0))).unwrap();
        assert_eq!(sp.plan.kv_tokens, 4 * 262_144);
        let a = sp.plan.admission(ModelMemory::from_profile(&sp.profile, 0, 0), sp.model.slots, sp.model.max_context).unwrap();
        assert_eq!(a.request_limit(), Some(262_144));
        assert!(a.check(262_144).is_ok());
        assert_eq!(a.check(262_145), Err(gb_sched::AdmitError::ContextTooLong { tokens: 262_145, max: 262_144 }));
    }

    /// The plan against three boots on one GB10 (node-1, vision off, cache off, `--spec none`, the experts in the arena; recipe record
    /// `expert-arena`, engine `0a6b7e2`): MemAvailable the box offered at `boot_start`, the profile, and MemAvailable the controller read
    /// once the server was ready. The prediction is pinned to the MiB the model gives (dropping or changing any priced item or measured
    /// constant moves it) and must stay within 1 GiB of the measured reading (it was 9 GiB high before the step buffers and the weights'
    /// allocation padding were priced, record `memory-plan`).
    #[test]
    fn the_plan_predicts_memavailable_at_ready_at_three_measured_profiles() {
        const MEASURED: [(&str, usize, usize, u64, u64, u64); 3] = [
            // (profile, slots, window, MemAvailable at boot_start MiB, measured at ready MiB, the plan's prediction MiB). The readings are those boots'
            // (engine `0a6b7e2`, before the dense pipe); the predictions are 30 MiB lower than they were (84,993 / 67,651 / 34,287): the pipe's
            // workspace holds three rotated inputs of 4,096 x 2,304 instead of one of 4,096 x 3,072 (`dense_pipe_rotated_inputs`)
            ("bootstrap", 4, 262_144, 118_812, 84_577, 84_963),
            ("long", 2, 1_048_576, 118_925, 67_549, 67_621),
            ("max", 4, 1_048_576, 119_330, 33_545, 34_257),
        ];
        for (name, slots, win, avail, ready, pinned) in MEASURED {
            let mut o = options(slots, win);
            o.kv_tokens = Some(slots * win);
            let sp = plan_with_free(&cfg(), &shipped_bits(), &o, avail << 20, Some(&host_mib(avail))).unwrap();
            let predicted = predicted_ready_bytes(&sp, &o) >> 20;
            assert_eq!(predicted, pinned, "{name}: the model's figure moved");
            assert!(predicted.abs_diff(ready) < 1024, "{name}: predicted {predicted} MiB, measured {ready} MiB");
            assert!(capacity_line(&sp, &o).contains(&format!("predicted_ready_available_gib={:.2}", predicted as f64 / 1024.0)));
        }
    }

    /// The fixed overhead grows with the window (the attention's split-K partials follow the context) and is priced at the loop's own
    /// buffers: dropping the loop's message buffers (151 MiB at 4,096 rows) or the branch partial moves the sum.
    #[test]
    fn the_fixed_overhead_is_priced_and_grows_with_the_window() {
        let at = |win: usize| {
            let mut o = options(1, win);
            o.kv_tokens = Some(win);
            plan_with_free(&cfg(), &shipped_bits(), &o, 100 << 30, Some(&host(100.0))).unwrap()
        };
        let (b, m) = (at(262_144), at(1_048_576));
        let mib = |x: u64| x >> 20;
        // the step buffers of the two windows differ by exactly the attention partials' growth, 1,792 - 622 MiB
        assert_eq!(mib(m.profile.scratch_bytes() - b.profile.scratch_bytes()), 1792 - 622);
        // and the whole is the sum of the named items: the loop's destinations and messages are among them
        let items = memory::step_items(&cfg(), &MemoryOptions { max_context: 262_144, vision: None, mtp: false, ..MemoryOptions::serving_defaults() }).unwrap();
        let named = |n: &str| items.iter().find(|x| x.0 == n).map(|x| x.1 >> 20).unwrap();
        assert_eq!((named("loop_dest"), named("loop_msg"), named("branch_partial")), (108, 144, 36));
        assert_eq!(items.iter().map(|x| x.1).sum::<u64>(), b.profile.scratch_bytes());
        assert_eq!(b.plan.engine_reserve_bytes, b.profile.scratch_bytes() + b.profile.window_record_bytes() + memory::ACTIVATION_RESERVE);
    }

    /// A fixed `--prefix-cache-mib` at the `max` profile with the block drafter (4 x 1,048,576): the planner takes the cache out of the
    /// allocatable memory before the pool, so `spare_bytes` is already after it and the prediction must not subtract it again. The old
    /// check did, and refused this boot ("ready with -1.7 GiB") on a box with room for it.
    #[test]
    fn a_fixed_cache_at_max_with_the_drafter_boots_and_is_not_subtracted_twice() {
        let mut o = options(4, LANE);
        o.drafting = true;
        o.spec = gb_spec::SpecMode::Dspark;
        o.prefix_cache = PrefixCacheOption::Mib(12_288);
        let avail = 119_330u64;
        let sp = plan_with_free(&cfg(), &shipped_bits(), &o, avail << 20, Some(&host_mib(avail))).unwrap();
        assert!(sp.drafter && sp.plan.cache.enabled());
        assert_eq!(sp.plan.kv_blocks, 16_388, "the pool stays at its cap: 4 x 1,048,576 tokens");
        // the cache is the 12 GiB asked for (whole snapshot slots and pages), taken before the pool
        let cache = sp.plan.cache.bytes();
        assert!(cache <= 12_288 << 20 && cache > 11_000 << 20, "{cache}");
        let predicted = predicted_ready_bytes(&sp, &o);
        assert_eq!(predicted, o.floor_bytes + memory::ACTIVATION_RESERVE + sp.plan.vision_reserve_bytes + sp.plan.spare_bytes);
        // that is MemAvailable a reader of the capacity line can hold the box to; under the double subtraction it read the cache lower
        assert!(predicted >= (o.floor_bytes + memory::ACTIVATION_RESERVE) + (1 << 30), "{}", gib(predicted));
        assert!(capacity_line(&sp, &o).contains(&format!("predicted_ready_available_gib={:.2}", predicted as f64 / (1u64 << 30) as f64)));
        // the same cache requested as `auto` is taken from the spare, so there the prediction subtracts it
        let mut auto = o.clone();
        auto.prefix_cache = PrefixCacheOption::Auto;
        let sa = plan_with_free(&cfg(), &shipped_bits(), &auto, avail << 20, Some(&host_mib(avail))).unwrap();
        assert_eq!(
            predicted_ready_bytes(&sa, &auto),
            auto.floor_bytes + memory::ACTIVATION_RESERVE + sa.plan.spare_bytes - sa.plan.cache.bytes()
        );
    }

    /// The smallest box that holds a fixed cache boots and one GiB less (the planner reads the box in whole GiB) is refused by name by the planner.
    #[test]
    fn a_fixed_cache_on_a_box_one_gib_too_small_is_refused_by_name() {
        let mut o = options(4, LANE);
        o.prefix_cache = PrefixCacheOption::Mib(12_288);
        let plans = |gib: u64| plan_with_free(&cfg(), &shipped_bits(), &o, gib << 30, Some(&host(gib as f64)));
        let least = (20..=118).find(|&g| plans(g).is_ok()).expect("a box in 20..=118 GiB holds it");
        assert!(plans(least - 1).is_err() && plans(least).is_ok());
        let e = plans(least - 1).unwrap_err().to_string();
        assert!(e.contains("memory plan") && e.contains("MemAvailable after the weights"), "{e}");
    }

    /// A cache requested with `--prefix-cache on` or `auto` is carved from the spare memory, so what it leaves is still at least the
    /// floor plus the variable part at every profile.
    #[test]
    fn an_auto_cache_leaves_the_floor_and_the_variable_part() {
        for (slots, win, avail) in [(4usize, 262_144usize, 106_508u64), (2, 1_048_576, 106_166), (4, 1_048_576, 106_755)] {
            let mut o = options(slots, win);
            o.kv_tokens = Some(slots * win);
            o.prefix_cache = PrefixCacheOption::Auto;
            let sp = plan_with_free(&cfg(), &shipped_bits(), &o, avail << 20, Some(&host_mib(avail))).unwrap();
            assert!(sp.plan.cache.enabled() && sp.plan.cache.bytes() <= sp.plan.spare_bytes);
            let left = predicted_ready_bytes(&sp, &o);
            let none = {
                let mut off = o.clone();
                off.prefix_cache = PrefixCacheOption::Off;
                let s = plan_with_free(&cfg(), &shipped_bits(), &off, avail << 20, Some(&host_mib(avail))).unwrap();
                predicted_ready_bytes(&s, &off)
            };
            // the cache took exactly what it says out of the box: the prediction with it is the prediction without it less its bytes
            assert_eq!(none - left, sp.plan.cache.bytes(), "{slots}x{win}");
            assert!(left >= o.floor_bytes + memory::ACTIVATION_RESERVE);
        }
    }

    /// A table of environment variables standing in for the process's.
    fn env<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |n| pairs.iter().find(|(k, _)| *k == n).map(|(_, v)| v.to_string())
    }

    /// The boot's environment knobs are checked in `refuse_unsupported`, before the weights are read: a typo is a named refusal, the
    /// defaults and the written-out values are not, and `SPEC_LEARN` no longer reads garbage as "on".
    #[test]
    fn the_spec_environment_knobs_are_validated_strictly_before_the_load() {
        let o = options(1, 4096);
        assert!(refuse_unsupported_with(&o, &env(&[])).is_ok());
        assert_eq!(spec_tokens_from(&env(&[])).unwrap(), MAX_DRAFTS);
        for (v, want) in [("1", 1), ("3", 3), ("7", 7)] {
            assert_eq!(spec_tokens_from(&env(&[(ENV_SPEC_TOKENS, v)])).unwrap(), want);
        }
        for bad in ["0", "8", "abc", "-1", "3.5"] {
            let e = refuse_unsupported_with(&o, &env(&[(ENV_SPEC_TOKENS, bad)])).unwrap_err().to_string();
            assert!(e.contains(ENV_SPEC_TOKENS) && e.contains("from 1 to 7"), "{bad}: {e}");
        }
        assert!(matches!(spec_policy_from(&env(&[])).unwrap(), Some(BudgetPolicy::Plan)));
        assert!(spec_policy_from(&env(&[(ENV_SPEC_POLICY, "fixed")])).unwrap().is_none());
        assert!(matches!(spec_policy_from(&env(&[(ENV_SPEC_POLICY, "curve")])).unwrap(), Some(BudgetPolicy::Curve)));
        let e = refuse_unsupported_with(&o, &env(&[(ENV_SPEC_POLICY, "plna")])).unwrap_err().to_string();
        assert!(e.contains(ENV_SPEC_POLICY) && e.contains("fixed, curve, plan, margin or scored"), "{e}");
        for on in ["", "1", "on", "true", "yes"] {
            assert!(spec_learn_from(&env(&[(ENV_SPEC_LEARN, on)])).unwrap(), "{on:?}");
        }
        for off in ["0", "off", "false", "no"] {
            assert!(!spec_learn_from(&env(&[(ENV_SPEC_LEARN, off)])).unwrap(), "{off:?}");
        }
        let e = refuse_unsupported_with(&o, &env(&[(ENV_SPEC_LEARN, "maybe")])).unwrap_err().to_string();
        assert!(e.contains(ENV_SPEC_LEARN) && e.contains("\"maybe\""), "{e}");
        // the prefix cache's own knobs are the same kind of refusal
        let e = refuse_unsupported_with(&o, &env(&[("REXL3_PREFIX_MIN_CUT", "many")])).unwrap_err().to_string();
        assert!(e.contains("REXL3_PREFIX_MIN_CUT"), "{e}");
    }

    /// `--draft DIR` is refused by name: the drafter is the pack's own file.
    #[test]
    fn a_draft_directory_is_refused_by_name() {
        let mut o = options(1, 4096);
        o.draft_dir = Some(std::path::PathBuf::from("/some/draft"));
        let e = refuse_unsupported(&o).unwrap_err().to_string();
        assert!(e.contains("--draft DIR is not used") && e.contains("mtp.safetensors"), "{e}");
    }

    /// The pack's config is checked against the kernels before any weight is read, with the drafter's and the tower's geometry only
    /// when they are used.
    #[test]
    fn the_pack_is_checked_against_the_kernels_before_the_load() {
        let c = cfg();
        let mut o = options(1, 4096);
        assert!(refuse_pack(&c, &o).is_ok());
        let mut heads = c.clone();
        heads.heads = 32;
        let e = refuse_pack(&heads, &o).unwrap_err().to_string();
        assert!(e.contains("`num_attention_heads` is 32") && e.contains("built for 24"), "{e}");
        // a drafter that is not served is not checked; one that is, is
        let mut bad_draft = c.clone();
        bad_draft.mtp.layers = 5;
        assert!(refuse_pack(&bad_draft, &o).is_ok());
        o.drafting = true;
        o.spec = gb_spec::SpecMode::Dspark;
        assert!(refuse_pack(&bad_draft, &o).is_err());
        // a tower that is not served is not checked; one that is, is
        let mut bad_tower = c.clone();
        bad_tower.vision.mlp = 2048;
        let mut text = options(1, 4096);
        assert!(refuse_pack(&bad_tower, &text).is_ok());
        text.vision = Some(Default::default());
        let e = refuse_pack(&bad_tower, &text).unwrap_err().to_string();
        assert!(e.contains("mlp width = 4096"), "{e}");
    }

    /// The block drafter's plan: its plane makes a token 18,576 B (the memory-fit notes, "KV per token", the 16,512 B of the target and the
    /// drafter's global layer), its weights are added to the weight bytes, and the capacity line says `drafter=dspark`.
    #[test]
    fn the_plan_with_the_block_drafter_prices_its_plane_and_its_weights() {
        let mut o = options(4, 262_144);
        let plain = plan_with_free(&cfg(), &shipped_bits(), &o, 100 << 30, Some(&host(100.0))).unwrap();
        o.drafting = true;
        o.spec = gb_spec::SpecMode::Dspark;
        let sp = plan_with_free(&cfg(), &shipped_bits(), &o, 100 << 30, Some(&host(100.0))).unwrap();
        assert!(sp.drafter && !plain.drafter);
        assert_eq!(sp.profile.kv_bytes_per_token(), 18_576);
        assert_eq!(sp.weight_bytes - plain.weight_bytes, drafter_weight_bytes(&cfg(), &shipped_bits()));
        assert!(drafter_weight_bytes(&cfg(), &shipped_bits()) > 200 << 20);
        assert!(capacity_line(&sp, &o).contains("drafter=dspark") && capacity_line(&plain, &o).contains("drafter=none"));
        // `--spec none` and `--no-drafts` plan without it, whatever the mode says
        o.drafting = false;
        assert!(!plan_with_free(&cfg(), &shipped_bits(), &o, 100 << 30, Some(&host(100.0))).unwrap().drafter);
    }

    /// The settings the plan clamps: a prefill chunk to 1..=8,192 rows and the window to the config's `model_max_length`.
    #[test]
    fn the_plan_clamps_the_prefill_chunk_and_the_window() {
        let mut o = options(1, 10_000_000);
        o.kv_tokens = Some(262_144);
        o.prefill_chunk = 100_000;
        let sp = plan_with_free(&cfg(), &shipped_bits(), &o, 100 << 30, Some(&host(100.0))).unwrap();
        assert_eq!((sp.model.prefill_rows, sp.model.max_context), (PREFILL_ROWS_MAX, cfg().model_max_length));
        o.prefill_chunk = 0;
        assert_eq!(plan_with_free(&cfg(), &shipped_bits(), &o, 100 << 30, Some(&host(100.0))).unwrap().model.prefill_rows, 1);
        assert_eq!(prefill_rows(&o), 1);
    }

    /// One lane at the longest window on a box with room for less than that: the pool holds less than one context and the plan is refused by
    /// name, on the first box size where that happens (a smaller box fails earlier, in the planner; a larger one boots).
    #[test]
    fn a_pool_smaller_than_one_context_is_refused_by_name() {
        let o = options(1, LANE);
        let outcome = |g: u64| plan_with_free(&cfg(), &shipped_bits(), &o, g << 30, Some(&host(g as f64)));
        let refused = (30..=100).find_map(|g| outcome(g).err().filter(|e| e.to_string().contains("less than one")).map(|e| (g, e.to_string())));
        let (g, e) = refused.expect("a box between 30 and 100 GiB holds a pool below one 1,048,576-token context");
        assert!(e.contains("the KV pool holds") && e.contains("1048576-token context") && e.contains("lower --max-model-len"), "{g}: {e}");
        assert!(outcome(100).is_ok());
    }

    /// Admission at the family's longest window: a sequence of 1,048,576 tokens is admitted, one more is refused, and the limit is the
    /// window whatever the pool (four lanes: 16,388 pages).
    #[test]
    fn admission_at_the_longest_window_and_the_four_lane_pool() {
        let o = options(4, LANE);
        let avail = 119_330u64;
        let sp = plan_with_free(&cfg(), &shipped_bits(), &o, avail << 20, Some(&host_mib(avail))).unwrap();
        assert_eq!((sp.plan.kv_blocks, sp.plan.kv_tokens), (16_388, 4 * LANE as u64));
        let a = sp.plan.admission(ModelMemory::from_profile(&sp.profile, 0, 0), sp.model.slots, sp.model.max_context).unwrap();
        assert_eq!(a.request_limit(), Some(LANE as u64));
        assert!(a.check(LANE as u64).is_ok());
        assert_eq!(
            a.check(LANE as u64 + 1),
            Err(gb_sched::AdmitError::ContextTooLong { tokens: LANE as u64 + 1, max: LANE as u64 })
        );
    }

    #[test]
    fn what_the_engine_does_not_serve_is_refused_by_name() {
        let ok = options(1, 4096);
        assert!(refuse_unsupported(&ok).is_ok());
        // the drafters: copy, the block drafter and auto are served; an MTP head is not this pack's; the block drafter with images is not built
        for spec in [gb_spec::SpecMode::Copy, gb_spec::SpecMode::Dspark, gb_spec::SpecMode::Auto, gb_spec::SpecMode::None] {
            let mut o = ok.clone();
            o.drafting = true;
            o.spec = spec;
            assert!(refuse_unsupported(&o).is_ok(), "{spec:?}");
            let offered = super::super::drafters().contains(&"dspark");
            assert_eq!(dspark_wanted(&o), offered && matches!(spec, gb_spec::SpecMode::Dspark | gb_spec::SpecMode::Auto), "{spec:?}");
        }
        let mut o = ok.clone();
        o.drafting = true;
        o.spec = gb_spec::SpecMode::Mtp;
        assert!(refuse_unsupported(&o).unwrap_err().to_string().contains("--spec mtp"));
        // the block drafter serves images too: its context for an image's rows comes from their taps like any row's
        o.spec = gb_spec::SpecMode::Dspark;
        o.vision = Some(Default::default());
        assert!(refuse_unsupported(&o).is_ok());
        assert_eq!(dspark_wanted(&o), super::super::drafters().contains(&"dspark"));
        o.spec = gb_spec::SpecMode::Auto;
        assert!(refuse_unsupported(&o).is_ok());
        assert_eq!(dspark_wanted(&o), super::super::drafters().contains(&"dspark"));
        // `--no-drafts` wins over any mode
        o.drafting = false;
        o.vision = None;
        assert!(!dspark_wanted(&o));
        // images are served, and so is the cache: neither is refused, alone or together (the tower's bytes come out of the plan first)
        let mut o = ok.clone();
        o.vision = Some(Default::default());
        assert!(refuse_unsupported(&o).is_ok());
        let mut o = ok.clone();
        o.prefix_cache = PrefixCacheOption::On;
        assert!(refuse_unsupported(&o).is_ok());
        o.prefix_cache = PrefixCacheOption::Mib(2048);
        assert!(refuse_unsupported(&o).is_ok());
        for asked in [PrefixCacheOption::On, PrefixCacheOption::Auto, PrefixCacheOption::Mib(2048)] {
            let mut o = ok.clone();
            o.prefix_cache = asked;
            o.vision = Some(Default::default());
            assert!(refuse_unsupported(&o).is_ok(), "{asked:?} with images");
        }
        // the cache carries the block drafter's state (its rings and `f_rnn` ride in the snapshot, its plane pages with the target's)
        o.drafting = true;
        for spec in [gb_spec::SpecMode::Dspark, gb_spec::SpecMode::Auto, gb_spec::SpecMode::Copy] {
            o.spec = spec;
            assert!(refuse_unsupported(&o).is_ok(), "{spec:?}");
        }
        // a pool-page cache is not built
        let mut o = ok.clone();
        o.prefix_cache = PrefixCacheOption::On;
        o.prefix_pool = true;
        assert!(refuse_unsupported(&o).unwrap_err().to_string().contains("--prefix-cache pool is not built"));
        let mut o = ok;
        o.tp = Some(crate::serve::TpOptions::new(2, 0, "127.0.0.1:1"));
        assert!(refuse_unsupported(&o).unwrap_err().to_string().contains("one rank"));
    }

    /// The window rule at the bootstrap profile (4 x 262,144): the pages of one full window (1,024) and a working set of one eighth a
    /// slot (4 x 128), and `max(8, 4 x 4)` = 16 snapshot slots of 170,835,968 B. The KV pool is the plan without a cache.
    #[test]
    fn the_cache_is_carved_from_the_spare_memory_by_the_window_rule() {
        let mut o = options(4, 262_144);
        let off = plan_with_free(&cfg(), &shipped_bits(), &o, 100 << 30, Some(&host(100.0))).unwrap();
        assert!(!off.plan.cache.enabled() && off.model.kv_pages == 4100);
        o.prefix_cache = PrefixCacheOption::On;
        let sp = plan_with_free(&cfg(), &shipped_bits(), &o, 100 << 30, Some(&host(100.0))).unwrap();
        let c = sp.plan.cache;
        assert_eq!((c.snapshot_slots, c.page_blocks, c.snapshot_bytes, c.page_bytes), (16, 1536, 170_835_968, 4_227_072));
        assert_eq!(c.reach_tokens(), 393_216);
        assert_eq!(c.bytes(), 1536 * 4_227_072 + 16 * 170_835_968);
        // the pool holds the admitted pages and the cache's; admission and the KV plan are the same
        assert_eq!((sp.plan.kv_blocks, sp.plan.kv_tokens), (off.plan.kv_blocks, off.plan.kv_tokens));
        assert_eq!(sp.model.kv_pages, 4100 + 1536);
        let line = capacity_line(&sp, &o);
        assert!(
            line.contains("prefix_cache=on prefix_entries=16 prefix_pages=1536 prefix_gib=8.59 prefix_reach_tokens=393216"),
            "{line}"
        );
        assert!(capacity_line(&off, &options(4, 262_144)).contains("prefix_cache=off prefix_entries=0 prefix_pages=0 prefix_gib=0.00"));
        // the plan never asks for more than it was given
        assert!(sp.plan.planned_bytes(4) + o.floor_bytes + sp.weight_bytes <= 100 << 30);
    }

    /// A box with a sliver spare gives `--prefix-cache on` a refusal by name, `auto` no cache and the same KV pool.
    #[test]
    fn a_box_with_no_room_for_two_entries_refuses_on_and_gives_auto_none() {
        let mut o = options(1, 262_144);
        let roomy = plan_with_free(&cfg(), &shipped_bits(), &o, 100 << 30, Some(&host(100.0))).unwrap();
        let need = roomy.weight_bytes + roomy.weight_padding_bytes + roomy.plan.planned_bytes(1) + o.floor_bytes;
        // the planner reads the box in whole GiB: round the box up and spend the difference on a larger pool, leaving a 300 MiB sliver
        let tight = need.div_ceil(1 << 30) << 30;
        let extra_tokens = ((tight - need - (300 << 20)) / roomy.profile.kv_bytes_per_token()) as usize;
        o.kv_tokens = Some(262_144 + extra_tokens);
        let seen = host(tight as f64 / (1u64 << 30) as f64);
        o.prefix_cache = PrefixCacheOption::Auto;
        let auto = plan_with_free(&cfg(), &shipped_bits(), &o, tight, Some(&seen)).unwrap();
        assert!(!auto.plan.cache.enabled(), "{:?}", auto.plan.cache);
        assert!(auto.plan.kv_tokens >= 262_144 + extra_tokens as u64 - 512, "the pool is not shrunk: {}", auto.plan.kv_tokens);
        o.prefix_cache = PrefixCacheOption::On;
        let e = plan_with_free(&cfg(), &shipped_bits(), &o, tight, Some(&seen)).unwrap_err().to_string();
        assert!(e.contains("--prefix-cache on") && e.contains("not enough for a cache") && e.contains("163 MiB"), "{e}");
    }

    #[test]
    fn the_prefix_namespace_follows_the_pack() {
        let a = prefix_namespace("sha256:aa", false);
        assert_eq!(a, prefix_namespace("sha256:aa", false));
        assert_ne!(a, prefix_namespace("sha256:bb", false));
        // a snapshot that carries the drafter's state is another layout
        assert_ne!(a, prefix_namespace("sha256:aa", true));
    }

    /// The cache and the image tower together: the tower's weights and one encode's buffers and the features in flight come out of the
    /// room first, the KV pool is the same, and the cache is the window rule's, carved from what is spare after them.
    #[test]
    fn the_cache_is_carved_beside_the_tower() {
        let mut o = options(4, 262_144);
        o.prefix_cache = PrefixCacheOption::On;
        let text = plan_with_free(&cfg(), &shipped_bits(), &o, 100 << 30, Some(&host(100.0))).unwrap();
        o.vision = Some(Default::default());
        assert!(refuse_unsupported(&o).is_ok());
        let both = plan_with_free(&cfg(), &shipped_bits(), &o, 100 << 30, Some(&host(100.0))).unwrap();
        let c = both.plan.cache;
        assert_eq!((c.snapshot_slots, c.page_blocks), (16, 1536), "the same cache as without the tower");
        assert_eq!((both.plan.kv_blocks, both.plan.kv_tokens), (text.plan.kv_blocks, text.plan.kv_tokens));
        assert!(both.tower_bytes > 0 && both.vision_reserve > 0);
        // the tower and its reserve are paid out of the spare memory, not out of the cache or the pool
        let paid = text.plan.spare_bytes - both.plan.spare_bytes;
        assert_eq!(paid, both.tower_bytes + both.vision_reserve, "tower {} reserve {}", both.tower_bytes, both.vision_reserve);
        let line = capacity_line(&both, &o);
        assert!(line.contains("prefix_cache=on prefix_entries=16 prefix_pages=1536 prefix_gib=8.59") && line.contains("tower_gib=0."), "{line}");
        // `auto` with images is a cache too now
        o.prefix_cache = PrefixCacheOption::Auto;
        let auto = plan_with_free(&cfg(), &shipped_bits(), &o, 100 << 30, Some(&host(100.0))).unwrap();
        assert_eq!(auto.plan.cache, c);
    }
}
