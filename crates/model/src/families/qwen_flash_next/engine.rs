//! Build a text-only Flash-Next engine. Weight regions and the warm n-gram table are
//! budgeted before loading, because the model contract allocates KV and weights together.
use super::backend::FlashNextBackend;
use super::config::FlashNextConfig;
use super::model::{FlashNextModel, ModelOptions};
use super::ngram::NgramTable;
use super::prefix;
use super::vision::{self, TowerEncoder, VisionTower};
use super::weights::WeightMap;
use crate::error::ModelError;
use crate::hostmem::{self, MemInfo};
use crate::memory::MemoryOptions;
use crate::pack::Pack;
use crate::plan::{choose_slots, plan_memory_cached_windowed, MIN_TOKENS_PER_SLOT};
use crate::serve::{gib, FeatureBudget, PrefixCacheOption, ServeOptions, VisionService};
use gb_engine::{boot, BudgetPolicy, Drafter, Engine, EngineConfig, NoDrafts};
use gb_exl3::checkpoint::{read_header_checked, scan, Checkpoint};
use gb_sched::{CostModel, DraftCost, ModelMemory, RoundCost, StepCost};
use sha2::{Digest, Sha256};
use std::path::Path;

const WINDOW_ROWS: usize = super::memory::WINDOW_ROWS;
/// The verify step by rows of ONE stream, in milliseconds as the engine thread waits for it (`step_verified` wall: the window's graphs,
/// the commit it folds in, the greedy gather and the readback), for `EngineConfig::cost` (the `legacy` policy's table) and the widest
/// policy-independent use. MEASURED on the served pack as the delta of `rexl3_round_verify_seconds_total` over a decode run, one stream:
/// 21.4 / 22.9 / 24.8 / 27.0 / 29.5 ms for 1 to 5 rows (the 1-row cell is rounds no stream drafted in), then about 2.4 ms a row (6 to 8 rows are
/// extrapolated); the rows from 16 are extrapolated. The table this replaces was measured before the hcx PDL lineage and overstated the
/// step by 5 to 10 ms a row, which made every policy ask for fewer drafts than the draft was worth.
pub const STEP_MS: &[(usize, f64)] = &[
    (1, 21.4),
    (2, 22.9),
    (3, 24.8),
    (4, 27.0),
    (5, 29.5),
    (6, 31.9),
    (7, 34.3),
    (8, 36.7),
    (16, 55.0),
    (32, 93.0),
    (64, 170.0),
];
/// The verify step by (streams, total rows) in milliseconds as the engine thread waits for it, for the policies that price a round
/// (`RoundCost::verify`). MEASURED the same way as [`STEP_MS`]: one stream over a decode run (`rows` 1 to 5, the cells with at least nine
/// rounds), and four streams over the concurrency sweep (`rows` 4 to 12, the cells of 7 rounds and up). A 4-stream step of 4 rows costs a
/// 1-stream step of 3 (25.4 against 24.8), a 4-stream step of 8 rows one of 5 (32.0 against 29.5): the extra sequences' state and commits
/// are paid on top of the rows, which one stream's table cannot show. Past 8 rows a 4-stream window opens the decode kernels' second 8-row
/// tile (rows 8 to 9: +8.8 ms), then about 2 ms a row. Interpolated between the two stream counts, extended past the last one by its slope.
pub const STEP_GRID: &[(usize, usize, f64)] = &[
    (1, 1, 21.4),
    (1, 2, 22.9),
    (1, 3, 24.8),
    (1, 4, 27.0),
    (1, 5, 29.5),
    (1, 6, 31.9),
    (1, 7, 34.3),
    (1, 8, 36.7),
    (4, 4, 25.4),
    (4, 5, 27.1),
    (4, 6, 28.8),
    (4, 7, 30.4),
    (4, 8, 32.0),
    (4, 9, 40.8),
    (4, 10, 42.3),
    (4, 12, 44.5),
    (4, 16, 50.0),
];
/// The step grid as the policies read it ([`DraftSpec`](super::spec::DraftSpec) prices a draft round with it).
pub fn step_grid() -> StepCost {
    StepCost::from_grid(STEP_GRID.to_vec())
}
/// A draft chain of `k` MTP steps for one stream costs `MTP_CHAIN_BASE_MS + 1.2 * k` ms in the draft phase (the catch-up rows, the
/// replay and the host read, then one head step each). MEASURED: draft-phase wall per round at fixed k = 1..7 (`REXL3_MTP_ADAPT=0
/// REXL3_MTP_CONF=0`, 1,600 tokens over four prompts): 1.49 / 2.75 / 3.90 / 5.08 / 6.34 / 7.39 / 8.66 ms. A chain of several streams
/// runs every stream's row in each step, about 0.2 ms more a step for each stream past the first (2 streams, 4 asked: 5 to 6 ms; 4
/// streams, 5 asked: 9 to 10 ms): the planner prices a draft by its streams (`layers`) and the picks asked in all (`MTP_HEAD_MS`, 1.2 ms
/// a pick to 6, concave past it: several streams share each step).
const MTP_CHAIN_BASE_MS: f64 = 0.28;
const MTP_HEAD_MS: &[(usize, f64)] =
    &[(1, 1.2), (2, 2.4), (3, 3.6), (4, 4.8), (5, 6.0), (6, 7.2), (8, 8.6), (12, 10.5), (16, 12.5), (32, 19.0)];
/// The DFlash2 draft by the sequences that draft in it (ms), MEASURED (`rexl3_round_phase_seconds_total{phase="draft"}`, full head):
/// 5.7 for one sequence, 5.7 to 6.0 for four. A batched call runs every sequence's 8-row block through the same weights, so more
/// sequences cost a little, not a multiple: the call is sync-bound (the block's rows and the head over the asked picks are inside it).
const DFLASH2_DRAFT_MS: &[(usize, f64)] = &[(1, 5.5), (2, 5.6), (3, 5.7), (4, 5.8), (8, 6.0)];
/// The share of the DFlash2 draft call that its head over the asked rows costs: the measured call is flat in depth (the block runs its 8
/// rows whatever the depth), so the head is priced as a small constant rather than as a per-row read a planner would chase.
const DFLASH2_HEAD_MS: &[(usize, f64)] = &[(1, 0.05), (8, 0.05)];
/// The budget policy a Flash-Next server runs unless `REXL3_SPEC_BUDGET` says otherwise. `plan`: the round is priced BEFORE the chain,
/// so the streams worth drafting and the picks asked are decided up front -- with the multi-stream chain (one head step carries every
/// stream's row, so a pick is shared work) that is the fit. MEASURED on this line's 4-stream decode shape (same binary, four rounds after
/// a warm-up): legacy 166, scored 175, margin 187-189, plan 194-196 tok/s, with decode_c1 unchanged (89.6-89.9). Only how many drafts are
/// verified depends on it, never which token is committed.
const DEFAULT_BUDGET: BudgetPolicy = BudgetPolicy::Plan;

/// What a round costs, as the engine's budget policies read it (`Engine::with_budget`): the (streams, rows) verify grid above, and the
/// MTP chain as a draft over its streams and the picks asked. Measured at a short context and not corrected for a longer one (the context
/// terms are 0): at the lengths the decode screen runs, the attention of the 12 full-attention layers is not what a window waits for.
pub(super) fn round_cost(draft: DraftKind) -> RoundCost {
    let layers: Vec<(usize, f64)> = (1..=4).map(|n| (n, MTP_CHAIN_BASE_MS + 0.2 * (n - 1) as f64)).collect();
    let draft = match draft {
        DraftKind::None => None,
        DraftKind::Mtp => Some(DraftCost::new(layers, MTP_HEAD_MS.to_vec(), 0.0)),
        // the DFlash2 draft is charged for what it is: a whole 8-row block a sequence through five layers and the target's head,
        // whatever the depth. Left out (`DraftKind::None` for a draft in service, before) the plan priced a 5.7 ms call at zero and
        // asked for drafts on streams the draft did not pay for.
        DraftKind::Dflash2 => Some(DraftCost::new(DFLASH2_DRAFT_MS.to_vec(), DFLASH2_HEAD_MS.to_vec(), 0.0)),
    };
    RoundCost {
        verify: step_grid(),
        tree_verify: None,
        draft,
        kv_ms_per_token: 0.0,
        kv_pass_ms_per_token: 0.0,
        fixed_ms: 0.0,
    }
}

/// `REXL3_SPEC_DEPTH`: force every stream that may draft to this many picks, instead of the budget's own allocation (see
/// `super::spec::pinned_depth`, which holds the arbiter to the same depth). A measurement knob: a round's window then has a shape the
/// cost grid can be read at, whatever policy runs.
pub(super) fn round_depth_pin() -> Option<usize> {
    std::env::var("REXL3_SPEC_DEPTH").ok().and_then(|v| v.trim().parse::<usize>().ok()).filter(|d| *d > 0).map(|d| d.min(WINDOW_ROWS - 1))
}

/// Which drafter a round's cost model prices: neither, the pack's MTP head, or the `--draft` DFlash2 draft.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DraftKind {
    None,
    Mtp,
    Dflash2,
}

/// Budget from reclaimable MemAvailable, not the smaller CUDA MemFree. The model
/// has not been loaded yet, so its weight regions must be deducted before the KV plan
/// is sized. The warmed n-gram table is NOT deducted: it lives in reclaimable page cache,
/// which `MemAvailable` already counts as recoverable, so subtracting it again would
/// double-count it as an anonymous/device reservation (and shrink the KV pool below what
/// a CF 131072 context needs). The planner takes its own reserve and floor out separately
/// (once).
///
/// The bytes the exact MTP draft-head copy adds to the weight plan: the first `MTP_HEAD_N`
/// columns of the packed LM head, derived from `cfg.vocab` (the same domain `mtpk::pick`
/// reads, validated again at model load). A pack whose checkpoint LM head is missing or does
/// not cover the candidate domain is refused here, before any memory plan is sized.
fn draft_head_plan_bytes(
    groups: &std::collections::BTreeMap<String, super::weights::Exl3Group>,
    vocab: usize,
) -> Result<u64, ModelError> {
    let h = groups.get("lm_head").ok_or_else(|| ModelError::Config("missing packed LM head".into()))?;
    let nv = super::model::draft_head_nv(vocab);
    super::model::check_draft_head_shapes(nv, h.n)?;
    let bits = h.bits.twice() as usize / 2;
    Ok(super::model::draft_head_prefix_bytes(h.k, nv, bits) as u64)
}

/// Bytes the DFlash2 restricted vocabulary sub-head will own, charged before the KV pool is sized.
/// A full head owns nothing beyond the target's already-loaded `lm_head`.
fn dflash_sub_head_plan_bytes(
    groups: &std::collections::BTreeMap<String, super::weights::Exl3Group>,
    cfg: &FlashNextConfig,
    slots: usize,
    block: usize,
) -> Result<u64, ModelError> {
    let Some(ranges) = crate::costs::DraftVocab::from_env()?.ranges() else { return Ok(0) };
    let head = groups.get("lm_head").ok_or_else(|| ModelError::Config("missing packed LM head".into()))?;
    let bits = head.bits.twice() as usize / 2;
    let max_seqs = slots.clamp(1, crate::draft::MAX_DRAFT_SEQS.min(128 / block));
    let max_rows = max_seqs * (block - 1);
    Ok(crate::draft::Draft::restricted_vocab_plan_bytes(&ranges, head.k, head.n, bits, cfg.hidden, max_rows)? as u64)
}

/// Device memory left for the KV plan after the loaded weights are deducted from the
/// planning figure (used by the 262K plan before the pool is sized).
fn free_after_load(cuda_free: u64, host: Option<&MemInfo>, weights: u64) -> u64 {
    hostmem::planning_free(cuda_free, host).saturating_sub(weights)
}

/// The per-sequence drafter factory. Any drafting run installs a copy drafter per stream, so a round the backend
/// serves no native drafts for — every multi-request decode batch (the Flash-Next MTP head proposes for one sequence
/// at a time) and any pack without an MTP head — still speculates per stream. Native MTP drafts override it whenever
/// the backend proposes them (single-request rounds). Drafts never change what is emitted, only how many rows ride in
/// the verify window, so the fallback keeps the exactness contract.
fn make_drafter(drafting: bool) -> Box<dyn Fn() -> Box<dyn Drafter>> {
    if drafting {
        Box::new(|| Box::new(gb_spec::CopyDrafter::new(8, 7)))
    } else {
        Box::new(|| Box::new(NoDrafts))
    }
}

/// `REXL3_NGRAM_WARM`: unset or `auto` decides from headroom, `0` turns warming off, any
/// other value forces it on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WarmMode {
    Off,
    Auto,
    On,
}

pub fn warm_mode_from_env(value: Option<&str>) -> WarmMode {
    match value {
        None | Some("auto") => WarmMode::Auto,
        Some("0") => WarmMode::Off,
        Some(_) => WarmMode::On,
    }
}

/// Whether the n-gram warm should run. `Auto` runs it only when the reclaimable headroom left
/// after the weights still holds the whole table plus the floor; on a tight box the kernel would
/// reclaim the warm pages under pressure anyway, so skipping avoids the churn. `On` ignores
/// headroom, `Off` never warms. With no host figure (an old kernel) the device's numbers plan
/// the pool, and auto warms.
pub fn wants_warm(mode: WarmMode, host: Option<&MemInfo>, weights: u64, table: u64, floor: u64) -> bool {
    match mode {
        WarmMode::Off => false,
        WarmMode::On => true,
        WarmMode::Auto => host.map_or(true, |h| h.available.saturating_sub(weights) >= table.saturating_add(floor)),
    }
}

fn warm_word(want: bool, mode: WarmMode) -> &'static str {
    if want {
        "on"
    } else if mode == WarmMode::Auto {
        "auto-skip"
    } else {
        "off"
    }
}

fn check_flash_options(o: &ServeOptions) -> Result<(), ModelError> {
    crate::serve::check_options(o)?;
    if o.window_rows != WINDOW_ROWS {
        return Err(ModelError::Config(format!("Flash-Next --window-rows must be {WINDOW_ROWS}")));
    }
    if o.max_model_len == 0 {
        return Err(ModelError::Config("--max-model-len must be at least 1".into()));
    }
    Ok(())
}

/// The upstream canonical pack fingerprint covers indexed EXL3 groups and plain tensors.
/// Sidecars are outside the shard index, so fold their checked tensor descriptions
/// (including payload offsets) and file lengths without reading their payloads.
/// As with upstream's fingerprint, a payload edit with unchanged metadata is not detected.
/// `ck` is the scan of the pack in `dir` (`scan(dir, true)`); the sidecar headers are read from `dir`.
fn pack_header_fingerprint_of(dir: &Path, ck: &Checkpoint) -> Result<String, ModelError> {
    let issues: Vec<_> = ck.issues.iter().filter(|issue| !issue.contains(" as the index says")).collect();
    if !issues.is_empty() {
        return Err(ModelError::Config(format!(
            "pack fingerprint: {}",
            issues.into_iter().map(String::as_str).collect::<Vec<_>>().join("; ")
        )));
    }
    let mut h = Sha256::new();
    h.update(b"rexl3-flash-next-pack-headers-v1\0");
    h.update(crate::fingerprint::fingerprint(ck).as_bytes());
    for file in [super::inventory::NGRAM_FILE, super::inventory::MTP_MIXER_FILE] {
        let path = dir.join(file);
        let (_, _, entries) = read_header_checked(&path).map_err(|e| ModelError::Config(format!("pack fingerprint: {e}")))?;
        let size = path.metadata().map_err(|e| ModelError::Config(format!("{}: {e}", path.display())))?.len();
        h.update(file.as_bytes());
        h.update([0]);
        h.update(size.to_le_bytes());
        let mut header_digest = Sha256::new();
        header_digest.update((entries.len() as u64).to_le_bytes());
        for (name, entry) in entries {
            let dtype =
                entry.get("dtype").and_then(|v| v.as_str()).ok_or_else(|| ModelError::Config(format!("{file}:{name}: dtype")))?;
            let shape = entry
                .get("shape")
                .and_then(|v| v.as_array())
                .ok_or_else(|| ModelError::Config(format!("{file}:{name}: shape")))?;
            let offsets = entry
                .get("data_offsets")
                .and_then(|v| v.as_array())
                .ok_or_else(|| ModelError::Config(format!("{file}:{name}: offsets")))?;
            header_digest.update(name.as_bytes());
            header_digest.update([0]);
            header_digest.update(dtype.as_bytes());
            header_digest.update([0]);
            for values in [shape, offsets] {
                header_digest.update((values.len() as u64).to_le_bytes());
                for value in values {
                    let n =
                        value.as_u64().ok_or_else(|| ModelError::Config(format!("{file}:{name}: noninteger shape or offset")))?;
                    header_digest.update(n.to_le_bytes());
                }
            }
        }
        h.update(header_digest.finalize());
    }
    Ok(format!("sha256:{:x}", h.finalize()))
}

/// The pack gate before anything is loaded: the target against the validated list and, with `--draft`, the draft beside it (the shared
/// `serve::check_packs`, which records `target_fingerprint`, `draft_fingerprint`, `pack_validated` (the pair's name for a listed pair)
/// and `draft_validated` as boot facts, the identity `/metrics` and `/v1/models` report). `target` is the target's scan (`scan(dir, true)`),
/// refused here as `Pack::open` refuses it. Returns `load`'s value, the target's fingerprint, and the target and draft packs it opened,
/// which the load then reads instead of scanning them again.
fn validate_scanned_pack_before_load<T>(
    target: Checkpoint,
    draft_dir: Option<&Path>,
    allow_unvalidated: bool,
    load: impl FnOnce() -> Result<T, ModelError>,
) -> Result<(T, String, Pack, Option<Pack>), ModelError> {
    let pack = Pack::from_checkpoint(target)?;
    let draft = draft_dir.map(Pack::open).transpose()?;
    let target = crate::serve::check_packs(&pack, draft.as_ref(), allow_unvalidated)?;
    boot::mark("packs_checked", None);
    Ok((load()?, target, pack, draft))
}

pub fn build_engine(o: &ServeOptions) -> Result<Engine<FlashNextBackend>, ModelError> {
    check_flash_options(o)?;
    let cfg = FlashNextConfig::from_dir(&o.model_dir).map_err(ModelError::Config)?;
    cfg.check_shapes().map_err(ModelError::Config)?;
    // The declared prefill contract: the compensated-fp16 tensor-core hyper-connection pre-mix (hcg) is the
    // always-on default for tiled prefill on every qualifying shape (H % 4 == 0, hc >= 1, rank >= 1 — true of
    // this family); decode and GEMV prefill keep the fp32 `hcx::pre` reference. There is no switch (the env
    // reader was removed); the contract is unconditional. The marker is asserted by the gate recipe's expect_log.
    let prefill_contract = if cfg.hidden % 4 == 0 && cfg.hc_streams >= 1 && cfg.hc_lowrank >= 1 {
        "hcg-compensated-fp16"
    } else {
        "hcx-fp32-reference"
    };
    let max_context = o.max_model_len.min(cfg.max_position_embeddings);
    // a DFlash2 draft given with `--draft` drafts instead of the MTP head, which is then left on disk (its KV planes are not planned)
    let draft_dir = draft_dir_of(o)?;
    let with_mtp = cfg.mtp_layers > 0 && draft_dir.is_none();
    // the tower, when the server asks for images: its weights, one encode's workspace and the feature buffers of every image in flight
    let image_limits = o.vision.as_ref().filter(|_| cfg.vision.is_some()).map(|_| crate::memory::VisionOptions {
        max_image_tokens: o.max_image_tokens.min(super::MAX_IMAGE_TOKENS),
        ..crate::memory::VisionOptions::SERVER_DEFAULT
    });
    let profile = super::memory::memory_profile(
        &cfg,
        &MemoryOptions {
            window_rows: WINDOW_ROWS,
            prefill_rows: o.prefill_chunk,
            max_context,
            mtp: with_mtp,
            vision: image_limits,
            trees: false,
        },
    )
    .map_err(|e| ModelError::Config(e.to_string()))?;

    // The pack is scanned once (its headers and EXL3 codebook markers, not the tensor payloads; a scan of the 3.05 bpw pack
    // takes seconds): the weight map, the pack gate, the prefix cache's header fingerprint and the weight load below all read
    // this scan. The weight map validates the entire text pack's headers, including both sidecars, as `WeightMap::from_dir` does.
    let ck = scan(&o.model_dir, true).map_err(|e| ModelError::Config(format!("Flash-Next pack: {e}")))?;
    let weights = WeightMap::from_checkpoint(&o.model_dir, &ck, &cfg)
        .map_err(|errors| ModelError::Config(format!("Flash-Next pack: {}", errors.join("; "))))?;
    boot::mark("packs_scanned", None);
    let mode = warm_mode_from_env(std::env::var("REXL3_NGRAM_WARM").ok().as_deref());
    let (loaded, target_fp, pack, draft_pack) =
        validate_scanned_pack_before_load(ck, draft_dir, o.allow_unvalidated_pack, || {
            let table_bytes = if mode != WarmMode::Off && !cfg.ple_layer_ids.is_empty() {
                let table = NgramTable::open(&o.model_dir, &cfg).map_err(ModelError::Config)?;
                (table.rows as u64)
                    .checked_mul(table.words as u64)
                    .and_then(|n| n.checked_mul(2))
                    .ok_or_else(|| ModelError::Config("n-gram table size overflows".into()))?
            } else {
                0
            };
            gb_cuda::rt::init_context()?;
            Ok((table_bytes, gb_cuda::rt::mem_info()?.0 as u64))
        })?;
    let (table_bytes, cuda_free) = loaded;
    boot::mark("cuda_ready", None);
    let mut weight_bytes = weights
        .regions
        .iter()
        .try_fold(0u64, |sum, r| sum.checked_add(r.bytes))
        .ok_or_else(|| ModelError::Config("weight region sizes overflow".into()))?;
    // The exact MTP draft-head prefix: the model owns a device copy of the first MTP_HEAD_N columns of the LM head
    // (the drafter's whole candidate domain), so the plan accounts for its bytes before `free_after_load` sizes the KV
    // plan. Same domain and bytes as the model's `FlashNextModel::new` (both derive from `cfg.vocab` and validate the
    // checkpoint head covers it), so the plan stays truthful for the 262K contract.
    // the tower's weights are loaded before the KV plan is computed, so they come out of the same free figure
    let tower_plan = image_limits.map(|_| vision::weight_bytes(cfg.vision.as_ref().expect("a vision tower")));
    if let Some(b) = tower_plan {
        weight_bytes = weight_bytes.checked_add(b).ok_or_else(|| ModelError::Config("vision weight accounting overflow".into()))?;
    }
    if with_mtp {
        let extra = draft_head_plan_bytes(&weights.groups, cfg.vocab)?;
        weight_bytes =
            weight_bytes.checked_add(extra).ok_or_else(|| ModelError::Config("prefix-head accounting overflow".into()))?;
        eprintln!("rexl3 event=mtp_exact_prefix_plan extra_bytes={extra}");
    }
    // The DFlash2 draft is loaded before the room that is left is measured (MemAvailable then no longer counts it); its tap buffer, which
    // the model allocates later, is planned with the weights.
    let draft = match (draft_dir, draft_pack) {
        (Some(dir), Some(draft_pack)) => {
            let d = load_draft_from(dir, &draft_pack, &cfg, &weights, o.slots, o.prefill_chunk, o.floor_bytes)?;
            let tap = super::model::tap_buffer_bytes(o.prefill_chunk.max(WINDOW_ROWS), cfg.hidden);
            weight_bytes = weight_bytes
                .checked_add(tap)
                .and_then(|b| b.checked_add(d.sub_head_bytes))
                .ok_or_else(|| ModelError::Config("draft tap and sub-head accounting overflow".into()))?;
            eprintln!(
                "rexl3 event=model_drafter drafter=dflash2 draft={} form={} draft_gib={:.2} tap_gib={:.3} sub_head_mib={} validated=\"{}\" mtp=not_loaded",
                d.check.fingerprint,
                d.form,
                gib(d.total_bytes),
                gib(tap),
                d.sub_head_bytes / (1 << 20),
                d.check.how(&target_fp)
            );
            boot::fact("model_drafter", "dflash2 (--draft); MTP head not loaded");
            Some(d)
        }
        _ => None,
    };
    let host = MemInfo::read();
    let want_warm = mode != WarmMode::Off
        && !cfg.ple_layer_ids.is_empty()
        && wants_warm(mode, host.as_ref(), weight_bytes, table_bytes, o.floor_bytes);
    let free = free_after_load(cuda_free, host.as_ref(), weight_bytes);
    eprintln!("{}", hostmem::memory_view_line(cuda_free, host.as_ref(), o.floor_bytes));
    eprintln!(
        "rexl3 event=flash_next_plan_weights weights_gib={:.2} warm_table_gib={:.2} ngram_warm={} free_after_gib={:.2} prefill_contract={}",
        gib(weight_bytes),
        gib(table_bytes),
        warm_word(want_warm, mode),
        gib(free),
        prefill_contract
    );
    boot::fact("plan_free_gib", format!("{:.1}", gib(free)));
    boot::fact("ngram_warm", warm_word(want_warm, mode));
    boot::fact("prefill_contract", prefill_contract);
    let kv_tokens_cap = o.kv_tokens.unwrap_or(max_context).min(max_context) as u64;
    let snapshot_bytes = prefix::snapshot_bytes_with(&cfg, with_mtp, draft.as_ref().map(|d| &d.draft.geom));
    // the cache is sized from the window, for `auto` and an explicit `--prefix-cache-mib` alike (`docs/PREFIX_CACHE_SIZING.md` section 5)
    // the plan's vision reserve: the tower's workspace plus the feature buffers of every image that can be in flight
    let vision_reserve = match image_limits {
        Some(v) => profile
            .vision_reserve_bytes(1, o.slots as u64 * v.max_images_per_request as u64)
            .map_err(|e| ModelError::Config(e.to_string()))?,
        None => 0,
    };
    let plan_at = |slots: usize| {
        plan_memory_cached_windowed(
            &profile,
            free,
            o.floor_bytes,
            slots,
            kv_tokens_cap,
            vision_reserve,
            o.prefix_cache.request(),
            snapshot_bytes,
            0,
            max_context as u64,
        )
    };
    let choice = choose_slots(o.slots, o.slots_auto, kv_tokens_cap, plan_at).map_err(|e| {
        ModelError::Config(format!("Flash-Next memory plan: {e}; MemAvailable after weights and warm table {:.1} GiB", gib(free)))
    })?;
    if choice.plan.kv_tokens < (choice.slots as u64 * MIN_TOKENS_PER_SLOT).min(kv_tokens_cap) {
        return Err(ModelError::Config("Flash-Next KV pool too small for the requested slots".into()));
    }
    let slots = choice.slots;
    if choice.shrunk() {
        eprintln!("rexl3 event=slots_shrunk requested={} granted={slots}", choice.requested);
    }
    let plan = choice.plan;
    eprintln!(
        "rexl3 event=flash_next_kv_plan kv_tokens={} slots={} kv_pages={} free_after_gib={:.2}",
        plan.kv_tokens,
        slots,
        plan.kv_blocks,
        gib(free)
    );
    if plan.cache.enabled() {
        eprintln!(
            "rexl3 event=flash_next_prefix_plan entries={} pages={} gib={:.2} reach_tokens={} window={max_context}",
            plan.cache.snapshot_slots,
            plan.cache.page_blocks,
            gib(plan.cache.bytes()),
            plan.cache.reach_tokens()
        );
        boot::fact("prefix_cache_reach_tokens", plan.cache.reach_tokens().to_string());
        if plan.cache.reach_tokens() < max_context as u64 {
            eprintln!(
                "rexl3 level=warn event=prefix_cache_reach reach_tokens={} window={max_context} note=\"a prompt longer than the reach is never served from the cache; raise --prefix-cache-mib\"",
                plan.cache.reach_tokens()
            );
        }
    } else {
        let reason = if o.prefix_cache == PrefixCacheOption::Off { "off" } else { "insufficient spare memory for two entries" };
        eprintln!("rexl3 event=flash_next_prefix_plan entries=0 reason={reason}");
    }
    // the cache namespace covers the draft too: a snapshot keeps the draft's window
    let fingerprint = if plan.cache.enabled() {
        let target = pack_header_fingerprint_of(&o.model_dir, &pack.ck)?;
        Some(match &draft {
            Some(d) => format!("{target}|dflash2={}", d.check.fingerprint),
            None => target,
        })
    } else {
        None
    };
    let pool_pages = plan
        .kv_blocks
        .checked_add(plan.cache.page_blocks)
        .ok_or_else(|| ModelError::Config("Flash-Next KV page count overflows".into()))?;
    boot::fact("slots", slots.to_string());
    boot::fact("kv_pages", plan.kv_blocks.to_string());
    boot::fact("kv_tokens", plan.kv_tokens.to_string());
    let mut model = FlashNextModel::load_from(
        &o.model_dir,
        &pack,
        &weights,
        ModelOptions { slots, kv_pages: pool_pages, max_context, prefill_rows: o.prefill_chunk, warm: want_warm },
        with_mtp,
    )
    .map_err(|e| {
        crate::serve::allocation_error(
            "Flash-Next weights and engine buffers",
            e,
            weight_bytes.saturating_add(plan.planned_bytes(slots)),
            o.floor_bytes,
            host.as_ref(),
        )
    })?;
    // the tower: loaded here, while the pack's scan is still alive, and published after the plan (its bytes were priced with the weights)
    let tower = match (&o.vision, image_limits) {
        (Some(_), Some(v)) => {
            let vc = cfg.vision.as_ref().expect("a vision tower");
            let max_patches = vision::max_patches_for(v.max_image_tokens);
            let t = std::time::Instant::now();
            let tower = VisionTower::load(&pack, vc, max_patches).map_err(|e| {
                crate::serve::allocation_error(
                    "Flash-Next vision tower",
                    e,
                    weight_bytes.saturating_add(profile.vision_reserve_bytes(1, 0).unwrap_or(0)),
                    o.floor_bytes,
                    host.as_ref(),
                )
            })?;
            let (weights, workspace) = tower.bytes();
            let priced = profile.vision().ok_or_else(|| ModelError::Config("vision asked for without a tower in the plan".into()))?;
            if priced.weight_bytes != Some(weights) || priced.encoder_scratch_bytes != workspace {
                return Err(ModelError::Config(format!(
                    "Flash-Next vision plan and allocation disagree: the tower holds {weights} B of weights and {workspace} B of \
                     workspace, the memory plan priced {:?} and {}",
                    priced.weight_bytes, priced.encoder_scratch_bytes
                )));
            }
            eprintln!(
                "rexl3 event=flash_next_vision_tower weights_mib={:.1} workspace_mib={:.1} max_patches={} out_hidden={} \
                 load_s={:.2}",
                weights as f64 / (1 << 20) as f64,
                workspace as f64 / (1 << 20) as f64,
                max_patches,
                vc.out_hidden,
                t.elapsed().as_secs_f64()
            );
            boot::fact("vision_tower", format!("vision_flash_next weights_mib={:.0}", weights as f64 / (1 << 20) as f64));
            Some(tower)
        }
        _ => None,
    };
    // the scan has served the load: its host memory is released before the prefix arena is allocated
    drop(pack);
    // the tower becomes the server's vision service: the plan's reserve less the tower's workspace is the byte budget of the images in
    // flight (one buffer is leased per image and given back when the sequence that owns it ends)
    if let (Some(tower), Some(slot)) = (tower, o.vision.as_ref()) {
        let workspace = profile.vision().map_or(0, |v| v.encoder_scratch_bytes);
        let features = plan.vision_reserve_bytes.checked_sub(workspace).ok_or_else(|| {
            ModelError::Config(format!(
                "Flash-Next vision reserve {} B is smaller than the tower's workspace {workspace} B",
                plan.vision_reserve_bytes
            ))
        })?;
        let max_tokens = o.max_image_tokens.min(super::MAX_IMAGE_TOKENS);
        let encoder = TowerEncoder::new(tower, FeatureBudget::new(features))?;
        let _ = slot.set(std::sync::Arc::new(VisionService::new(Box::new(encoder), max_tokens)));
        eprintln!(
            "rexl3 event=flash_next_vision_service features_mib={:.1} max_image_tokens={max_tokens}",
            features as f64 / (1 << 20) as f64
        );
    }
    // which drafter the round's cost model prices: the pack's MTP head, the --draft DFlash2 draft, or none
    let dflash2 = draft.is_some();
    let mtp_k = if o.drafting && o.spec.uses_mtp() && model.has_mtp() {
        std::env::var("REXL3_MTP_K").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(7).min(WINDOW_ROWS - 1)
    } else {
        0
    };
    let draft_kind = match (mtp_k > 0, dflash2) {
        (true, _) => DraftKind::Mtp,
        (false, true) => DraftKind::Dflash2,
        (false, false) => DraftKind::None,
    };
    // the draft joins the model before its snapshot arena (whose slots then keep the draft's window) and before any forward (the taps)
    if let Some(d) = draft {
        model.enable_dflash(d.draft, d.weight_bytes, d.sub_head_bytes)?;
    }
    let mut backend = FlashNextBackend::new(model, o.prefill_chunk, mtp_k);
    if let Some(fingerprint) = fingerprint {
        backend = backend.with_prefix_cache(plan.cache, fingerprint).map_err(|e| {
            crate::serve::allocation_error(
                "Flash-Next prefix snapshot arena",
                e,
                weight_bytes.saturating_add(plan.planned_bytes(slots)),
                o.floor_bytes,
                host.as_ref(),
            )
        })?;
    }
    let mm = ModelMemory::from_profile(&profile, 0, 0);
    let admission = plan.admission(mm, slots, max_context).map_err(|e| ModelError::Config(e.to_string()))?;
    let drafting = o.drafting && o.spec.drafts();
    let make = make_drafter(drafting);
    boot::mark("kv_planned", Some(gib(plan.kv_tokens * profile.kv_bytes_per_token())));
    let engine = Engine::new(
        backend,
        admission,
        EngineConfig { max_rows: WINDOW_ROWS, max_drafts: mtp_k.max(7), cost: CostModel::from_table(STEP_MS.to_vec()), drafting },
        make,
    );
    let engine = engine.with_prefix_cache(flash_next_prefix_config(&|name| std::env::var(name).ok())?);
    // REXL3_SPEC_BUDGET picks the policy that trims each round's verify rows (`legacy`, `curve`, `plan`, `margin`, `scored`), and
    // REXL3_SPEC_LEARN=1 lets it learn its priors from the traffic; only how many drafts ride a window depends on them, never which
    // token is committed
    let policy = crate::costs::budget_policy_from_env(DEFAULT_BUDGET)?;
    let learn = crate::costs::spec_learn_from_env()?;
    boot::fact("spec_budget", format!("{policy:?}").to_lowercase());
    let engine = match round_depth_pin() {
        Some(d) => engine.with_depth_pin(d),
        None => engine,
    };
    Ok(engine.with_budget(policy, round_cost(draft_kind)).with_learning(learn))
}

/// The DFlash2 draft directory this boot drafts with: `--draft` when drafting is on. `--spec mtp` names the pack's MTP head, so it is
/// refused with a draft rather than served with another drafter (`--spec copy` never reaches here with one: `serve::draft_dir_for`).
pub fn draft_dir_of(o: &ServeOptions) -> Result<Option<&Path>, ModelError> {
    let Some(dir) = o.draft_dir.as_deref().filter(|_| o.drafting && o.spec.drafts()) else { return Ok(None) };
    if o.spec == gb_spec::SpecMode::Mtp {
        return Err(ModelError::Config(format!(
            "--spec mtp drafts with the pack's MTP head, and --draft {} gives a DFlash2 draft instead: pass --spec auto to draft with it, \
             or leave --draft out to draft with the MTP head",
            dir.display()
        )));
    }
    Ok(Some(dir))
}

/// A loaded DFlash2 draft, before it joins the model.
pub struct LoadedDraft {
    pub draft: crate::draft::Draft,
    pub check: crate::draft::DraftCheck,
    /// Bytes of its weights (the context rings excluded) and of everything it allocated.
    pub weight_bytes: u64,
    /// Bytes the restricted vocabulary sub-head will add after this load, already charged to the target plan.
    pub sub_head_bytes: u64,
    pub total_bytes: u64,
    pub form: &'static str,
}

/// Load the DFlash2 draft at `dir` for a target of `cfg` (whose `lm_head` the pack's `weights` describe) serving `slots` slots in prompt
/// chunks of `chunk` rows: the structural check first (refused by name), then its weights and context rings.
pub fn load_draft(
    dir: &Path,
    cfg: &FlashNextConfig,
    weights: &WeightMap,
    slots: usize,
    chunk: usize,
    floor: u64,
) -> Result<LoadedDraft, ModelError> {
    let check = super::dflash::check_dir(dir, cfg)?;
    let sub_head_bytes = dflash_sub_head_plan_bytes(&weights.groups, cfg, slots, crate::draft::BLOCK)?;
    let pack = Pack::open(dir).map_err(|e| ModelError::Config(format!("{}: {e}", dir.display())))?;
    load_checked_draft(&pack, check, sub_head_bytes, cfg, weights, slots, chunk, floor)
}

/// [`load_draft`] with the draft in `dir` already opened as `pack` (what `Pack::open(dir)` returns), so it is not scanned again.
pub fn load_draft_from(
    dir: &Path,
    pack: &Pack,
    cfg: &FlashNextConfig,
    weights: &WeightMap,
    slots: usize,
    chunk: usize,
    floor: u64,
) -> Result<LoadedDraft, ModelError> {
    let check = super::dflash::check_dir(dir, cfg)?;
    let sub_head_bytes = dflash_sub_head_plan_bytes(&weights.groups, cfg, slots, crate::draft::BLOCK)?;
    load_checked_draft(pack, check, sub_head_bytes, cfg, weights, slots, chunk, floor)
}

#[allow(clippy::too_many_arguments)]
fn load_checked_draft(
    pack: &Pack,
    check: crate::draft::DraftCheck,
    sub_head_bytes: u64,
    cfg: &FlashNextConfig,
    weights: &WeightMap,
    slots: usize,
    chunk: usize,
    floor: u64,
) -> Result<LoadedDraft, ModelError> {
    let head = weights.groups.get("lm_head").ok_or_else(|| ModelError::Config("missing packed LM head".into()))?;
    let head_bits = head.bits.twice() as usize / 2;
    let form = if pack.has_group("fc") { "exl3" } else { "bf16" };
    let before = MemInfo::read().map(|m| m.available);
    // one arena block sized to the pack, not the default 1 GiB blocks (their unused tail would be most of a 0.5 GiB draft's footprint)
    let mut ctx = crate::loadctx::LoadCtx::from_env_with_block(crate::draft::arena_block_bytes(pack));
    // the absorbs come in pieces of at most one window (`model_dflash.rs`), so the draft's context scratch is sized for one piece
    let ctx_rows = chunk.min(super::dflash::WINDOW);
    let (draft, bytes) = crate::draft::Draft::declare_geom(
        &mut ctx,
        pack,
        check.geom,
        head_bits,
        cfg.vocab,
        slots,
        ctx_rows,
        crate::draft::BLOCK,
    )?;
    ctx.finish()?;
    let ring = gb_cuda::dflash2::DraftCtxLayout::for_kv(slots, check.geom.kv_heads).total_bytes() as u64;
    let after = MemInfo::read().map(|m| m.available);
    let total_bytes = match (before, after) {
        (Some(b), Some(a)) => b.saturating_sub(a).max(bytes as u64),
        _ => bytes as u64,
    };
    if after.is_some_and(|a| a < floor) {
        return Err(ModelError::Config(format!(
            "the DFlash2 draft ({:.2} GiB) leaves MemAvailable below the {:.2} GiB floor: start without --draft",
            gib(total_bytes),
            gib(floor)
        )));
    }
    Ok(LoadedDraft { draft, check, weight_bytes: bytes as u64 - ring, sub_head_bytes, total_bytes, form })
}

/// The Flash-Next prefix config: the interactive cut policy (cuts that serve a second question about a long document and a short tool
/// loop; the default policy serves neither), then the environment's overrides as in [`crate::serve::prefix_config_from_env`]. The restore
/// path is exact at any cut: `restore` copies the partial page and scrubs the donor's continuation (K/V rows and QSA pooled-key groups at
/// or beyond the cut) before the resumed sequence rewrites those positions, so no `cut_align` rounding is needed and short shared prefixes
/// (under one KV page) hit again.
fn flash_next_prefix_config(var: &dyn Fn(&str) -> Option<String>) -> Result<gb_engine::PrefixConfig, ModelError> {
    let c = crate::serve::interactive_prefix_config_from(var)?;
    Ok(c)
}

#[cfg(test)]
#[path = "engine_tests.rs"]
mod tests;
