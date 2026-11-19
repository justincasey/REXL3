//! The boot of rank 0 and the plan every rank makes: the memory plan of one rank from its free memory after its weights
//! ([`plan_rank`]; every rank plans alike, the boot gate compares the slots and pages, a follower then allocates exactly rank 0's),
//! the group ([`super::tp::leader`]), the backend and the engine.
//!
//! **Capacity.** The KV pool holds every slot's whole context (`--slots` x `--max-model-len`, or `--kv-tokens`): the family's lanes
//! are long-context lanes, each admitted at its full window. What it leaves goes to the prefix cache (`--prefix-cache`, sized from the
//! spare memory by the window rule, never at the pool's cost). The plan logs one capacity line (`event=inkling2_plan`).
//!
//! **Drafting.** `--spec dspark` runs the DSpark drafter on every rank (its weights, state, taps and layer-2 plane are priced; the
//! drafts are proposed in lockstep), `--spec auto` the same with the copy drafter for the streams the drafter cannot serve,
//! `--spec copy` the copy drafter alone, `--spec none` (or `--no-drafts`) nothing. Drafts change speed, never a byte of a reply.
//!
//! **Vision.** Rank 0 loads the tower when the server asks for images (`o.vision`): its weights and one image's encode buffers come
//! out of rank 0's room, the features of the images in flight are held back, and the encoder is published once the engine exists.

use super::backend::Inkling2Backend;
use super::config::Inkling2Config;
use super::memory::{self, Tp, SLOT_WINDOW_ROWS};
use super::model::ModelOptions;
use super::tp;
use crate::error::ModelError;
use crate::family::{BuildCtx, FamilyPlan};
use crate::hostmem::{self, MemInfo};
use crate::memory::{MemoryOptions, VisionOptions};
use crate::plan::{choose_slots, plan_memory_cached_windowed, MemoryPlan};
use crate::serve::{gib, interactive_prefix_config_from_env, FeatureBudget, PrefixCacheOption, ServeOptions};
use gb_cuda::inkling2::vision::Inkling2VisionTower;
use gb_engine::{boot, BudgetPolicy, Drafter, Engine, EngineConfig, NoDrafts, ServeEngine};
use gb_sched::{CostModel, MemoryProfile, ModelMemory, RoundCost, StepCost};
use std::sync::Arc;

/// The widest prefill chunk (the MoE prefill path's and the attention plan's limit).
pub const PREFILL_ROWS_MAX: usize = 4096;
/// Drafts one stream may offer a round (a slot's window is the anchor and these).
const MAX_DRAFTS: usize = SLOT_WINDOW_ROWS - 1;

/// LAB (a measurement build, not kept): `REXL3_INKLING2_CURVE=decay:weight` sets the draft budget's acceptance estimator.
fn lab_curve() -> (f64, f64) {
    std::env::var("REXL3_INKLING2_CURVE")
        .ok()
        .and_then(|v| {
            let (d, w) = v.split_once(':')?;
            Some((d.parse().ok()?, w.parse().ok()?))
        })
        .unwrap_or((0.9, 4.0))
}

/// The decode round priced for the draft budget (`BudgetPolicy::Curve`): whole-round milliseconds by the rows of the verify window,
/// measured on the four-rank group at the draft lengths 1, 3, 5 and 7 (`bench/tools/bench.py`'s decode phase: a round's time is its
/// tokens per round over its tokens per second, the four prompt types averaged: 62.4, 75.0, 84.1 and 92.5 ms for 2, 4, 6 and 8 rows).
/// The drafter has run when the budget decides, so its time is in every figure; the one-row point (a round that verifies the anchor
/// alone) is the 2-row point less the first row's step, an extrapolation. Only one stream is measured. From two streams the line is
/// flat, so no row is ever cheaper to leave out and every offered draft is verified, as before this table existed, until a
/// multi-stream grid is measured.
fn round_cost(window: usize) -> RoundCost {
    const ONE_STREAM: [(usize, f64); 5] = [(1, 54.0), (2, 62.4), (4, 75.0), (6, 84.1), (8, 92.5)];
    let mut grid: Vec<(usize, usize, f64)> = ONE_STREAM.iter().map(|&(rows, ms)| (1, rows, ms)).collect();
    grid.extend([(2, 1, 92.5), (2, window, 92.5)]);
    RoundCost {
        verify: StepCost::from_grid(grid),
        tree_verify: None,
        draft: None,
        kv_ms_per_token: 0.0,
        kv_pass_ms_per_token: 0.0,
        fixed_ms: 0.0,
    }
}

/// A rank's plan.
#[derive(Clone, Debug)]
pub struct ServePlan {
    pub requested_slots: usize,
    pub model: ModelOptions,
    pub profile: MemoryProfile,
    pub plan: MemoryPlan,
    /// The rank's weights, the drafter's among them when it drafts.
    pub weight_bytes: u64,
    pub free_after_weights: u64,
    /// Rank 0 serving images: the tower's weights and one image's encode buffers (0 elsewhere).
    pub tower_bytes: u64,
    /// Rank 0 serving images: the features of the images in flight (0 elsewhere).
    pub vision_reserve: u64,
}

/// Whether these options run the DSpark drafter (`--spec dspark|auto` with drafting on).
pub fn dspark_wanted(o: &ServeOptions) -> bool {
    o.drafting && o.spec.uses_dspark()
}

/// The widest collective message of a step: the f32 partial of the widest step's rows.
pub fn message_bytes(cfg: &Inkling2Config, mo: &ModelOptions) -> usize {
    mo.prefill_rows.max(mo.window_rows) * cfg.hidden * 4
}

/// The rows of a prefill chunk for these options.
pub fn prefill_rows(o: &ServeOptions) -> usize {
    o.prefill_chunk.clamp(1, PREFILL_ROWS_MAX)
}

/// The vision options rank `topo.rank` prices: rank 0 serving images only.
fn vision_options(o: &ServeOptions, topo: Tp) -> Option<VisionOptions> {
    (topo.rank == 0 && o.vision.is_some()).then(|| crate::serve::memory_options(o, false).vision).flatten()
}

/// The tower rank 0 loads for `max_tokens`-token images: its bf16 weights and its scratch for one image.
pub fn tower_bytes(cfg: &Inkling2Config, max_tokens: usize) -> u64 {
    memory::vision_weight_bytes(cfg) + Inkling2VisionTower::scratch_bytes(Inkling2VisionTower::rows_for(max_tokens, 1)) as u64
}

/// This rank's plan from its free memory now (before its weights are read): the weights the bind says it loads come out (the
/// drafter's and rank 0's tower too), the listed buffers and the blanket reserve, the floor, the images in flight, then the slots'
/// state and the KV pool, then the prefix cache from what the pool left.
pub fn plan_rank(fam: &FamilyPlan, cfg: &Inkling2Config, o: &ServeOptions, topo: Tp) -> Result<ServePlan, ModelError> {
    tp::kv_dtype()?;
    let (_, _, w) = tp::bind_rank(&fam.dir, cfg, topo)?;
    let drafter = dspark_wanted(o);
    let weight_bytes =
        super::device::weight_bytes(cfg, &w) + if drafter { super::device::drafter_weight_bytes(cfg, &w) } else { 0 };
    let max_context = o.max_model_len.min(cfg.model_max_length);
    let mo0 =
        ModelOptions { slots: 1, kv_pages: 1, max_context, prefill_rows: prefill_rows(o), window_rows: o.window_rows, drafter };
    let vision = vision_options(o, topo);
    let mem = MemoryOptions { vision, ..mo0.memory_options() };
    let profile = memory::memory_profile(cfg, topo, &mem).map_err(|e| ModelError::Config(e.to_string()))?;
    let tower = vision.map_or(0, |v| tower_bytes(cfg, v.max_image_tokens));
    let snapshot_bytes = memory::snapshot_bytes(cfg, topo, drafter).map_err(|e| ModelError::Config(e.to_string()))?;
    let (cuda_free, _) = gb_cuda::rt::mem_info()?;
    let host = MemInfo::read();
    let free = hostmem::planning_free(cuda_free as u64, host.as_ref()).saturating_sub(weight_bytes + tower);
    eprintln!("{}", hostmem::memory_view_line(cuda_free as u64, host.as_ref(), o.floor_bytes));
    let cap = |slots: usize| o.kv_tokens.map_or(max_context as u64 * slots as u64, |t| t as u64);
    let reserve = |slots: usize| -> Result<u64, ModelError> {
        vision
            .map_or(Ok(0), |v| profile.vision_reserve_bytes(0, v.concurrent_images(slots)))
            .map_err(|e| ModelError::Config(e.to_string()))
    };
    let cache = o.prefix_cache.request();
    let plan_at = |slots: usize| {
        let vr = reserve(slots).map_err(|_| crate::plan::PlanError::Overflow("the vision reserve"))?;
        plan_memory_cached_windowed(
            &profile,
            free,
            o.floor_bytes,
            slots,
            cap(slots),
            vr,
            cache,
            snapshot_bytes,
            0,
            max_context as u64,
        )
    };
    let choice = choose_slots(o.slots, o.slots_auto, cap(o.slots), plan_at).map_err(|e| {
        ModelError::Config(format!(
            "inkling2 memory plan: {e}; MemAvailable after the weights {:.1} GiB (the drafter's and the tower's {:.2} GiB among them)",
            gib(free),
            gib(tower + if drafter { super::device::drafter_weight_bytes(cfg, &w) } else { 0 })
        ))
    })?;
    let p = &choice.plan;
    if p.kv_tokens < (max_context as u64).min(cap(choice.slots)) {
        return Err(ModelError::Config(format!(
            "inkling2 memory plan: the KV pool holds {} tokens, less than one {max_context}-token context; lower --max-model-len or \
             --slots, or free memory (MemAvailable after the weights {:.1} GiB, floor {:.1} GiB)",
            p.kv_tokens,
            gib(free),
            gib(o.floor_bytes)
        )));
    }
    if o.prefix_cache == PrefixCacheOption::On && !p.cache.enabled() {
        eprintln!(
            "rexl3 event=inkling2_plan_refused kv_tokens={} kv_gib={:.2} free_after_gib={:.2} weights_gib={:.2} tower_gib={:.2} \
             reserve_gib={:.2} spare_gib={:.3}",
            p.kv_tokens,
            gib(p.kv_blocks as u64 * p.block_bytes),
            gib(free),
            gib(weight_bytes),
            gib(tower),
            gib(p.engine_reserve_bytes),
            gib(p.spare_bytes)
        );
        return Err(ModelError::Config(format!(
            "inkling2: --prefix-cache on, and the plan leaves {:.2} GiB beside the KV pool: not enough for a cache (a snapshot slot is \
             {:.0} MiB); lower --max-model-len or --slots, lower the floor (REXL3_MEMORY_FLOOR_GIB) or start with --prefix-cache auto|off",
            gib(p.spare_bytes),
            snapshot_bytes as f64 / 1048576.0
        )));
    }
    // the pool holds the cache's pages on top of the pages admission hands out
    let model = ModelOptions { slots: choice.slots, kv_pages: p.kv_blocks + p.cache.page_blocks, ..mo0 };
    let vision_reserve = reserve(choice.slots)?;
    Ok(ServePlan {
        requested_slots: choice.requested,
        model,
        profile,
        plan: choice.plan,
        weight_bytes,
        free_after_weights: free,
        tower_bytes: tower,
        vision_reserve,
    })
}

/// The capacity line of a plan.
pub fn capacity_line(sp: &ServePlan, o: &ServeOptions) -> String {
    let p = &sp.plan;
    format!(
        "rexl3 event=inkling2_plan slots={} max_context={} kv_pages={} kv_tokens={} kv_gib={:.2} lanes_at_max_context={} weights_gib={:.2} \
         free_after_gib={:.2} floor_gib={:.2} reserve_gib={:.2} state_mib_per_slot={:.1} kv_bytes_per_token={} kv_dtype=int8 \
         drafter={} prefix_entries={} prefix_pages={} prefix_gib={:.2} prefix_reach_tokens={} spare_gib={:.2} tower_gib={:.2} \
         vision_reserve_gib={:.2}",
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
        tp::I2Facts::drafter_label(sp.model.drafter),
        p.cache.snapshot_slots,
        p.cache.page_blocks,
        gib(p.cache.bytes()),
        p.cache.reach_tokens(),
        gib(p.spare_bytes),
        gib(sp.tower_bytes),
        gib(sp.vision_reserve),
    )
}

/// The prefix cache's namespace: the pack's identity, the KV format, the drafter and the cache's format.
fn prefix_namespace(identity: &str, drafter: bool) -> u64 {
    let text = format!("rexl3-inkling2-prefix-cache-v1|{identity}|kv=int8|drafter={}", tp::I2Facts::drafter_label(drafter));
    text.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3))
}

/// Rank 0's boot: the plan, the group, the engine.
pub fn build(fam: &FamilyPlan, ctx: &BuildCtx<'_>, cfg: &Inkling2Config) -> Result<Box<dyn ServeEngine>, ModelError> {
    let o = ctx.options;
    let tpo = tp::group(o)?;
    if tpo.rank != 0 {
        return Err(ModelError::Config(format!("--tp-rank {} follows rank 0 and serves no engine", tpo.rank)));
    }
    // listen before anything slow: the followers connect while this rank plans
    let listener = crate::lockstep::listen(&tpo.peer)?;
    let topo = Tp { rank: 0, ranks: tpo.ranks };
    let sp = plan_rank(fam, cfg, o, topo)?;
    if sp.model.slots < sp.requested_slots {
        eprintln!("rexl3 event=slots_shrunk requested={} granted={}", sp.requested_slots, sp.model.slots);
    }
    eprintln!("{}", capacity_line(&sp, o));
    boot::fact("kv_dtype", "int8".to_string());
    boot::fact("slots", sp.model.slots.to_string());
    boot::fact("kv_pages", sp.plan.kv_blocks.to_string());
    boot::fact("kv_tokens", sp.plan.kv_tokens.to_string());
    boot::fact("spec", o.spec.to_string());
    boot::fact("drafter", tp::I2Facts::drafter_label(sp.model.drafter));
    let leader = tp::leader(&listener, tpo, &fam.dir, cfg, &sp.model)?;
    // rank 0's tower, after the group's weights (its bytes were taken out of the plan)
    let tower = match vision_options(o, topo) {
        Some(v) => {
            let pack =
                crate::pack::Pack::open(&fam.dir).map_err(|e| ModelError::Config(format!("{}: {e}", fam.dir.display())))?;
            let t = super::vision::load_tower(&pack, cfg, v.max_image_tokens)?;
            eprintln!(
                "rexl3 event=inkling2_vision_loaded tokens={} tower_gib={:.3} features_reserve_gib={:.2}",
                v.max_image_tokens,
                gib(sp.tower_bytes),
                gib(sp.vision_reserve)
            );
            Some((t, v))
        }
        None => None,
    };
    let mut backend = Inkling2Backend::new(leader, prefill_rows(o), &sp.model)?;
    let cache = sp.plan.cache;
    if cache.enabled() {
        let ns = prefix_namespace(&tp::identity(&fam.dir)?, sp.model.drafter);
        eprintln!(
            "rexl3 event=prefix_cache_plan entries={} pages={} gib={:.2} spare_gib={:.2} reach_tokens={} window={} ranks={}",
            cache.snapshot_slots,
            cache.page_blocks,
            gib(cache.bytes()),
            gib(sp.plan.spare_bytes),
            cache.reach_tokens(),
            sp.model.max_context,
            tpo.ranks
        );
        boot::fact("prefix_cache", format!("{} entries, {:.2} GiB a rank", cache.snapshot_slots, gib(cache.bytes())));
        boot::fact("prefix_cache_reach_tokens", cache.reach_tokens().to_string());
        backend = backend.with_prefix_cache(ns, cache)?;
    } else {
        eprintln!("rexl3 event=prefix_cache_plan entries=0 reason=\"{:?}\" ranks={}", o.prefix_cache, tpo.ranks);
        boot::fact("prefix_cache", "off");
    }
    let admission = sp
        .plan
        .admission(ModelMemory::from_profile(&sp.profile, 0, 0), sp.model.slots, sp.model.max_context)
        .map_err(|e| ModelError::Config(e.to_string()))?;
    // the copy drafter serves the streams the DSpark drafter cannot (`auto`), or alone (`copy`)
    let copy = o.drafting && o.spec.uses_copy();
    let drafting = sp.model.drafter || copy;
    let make: Box<dyn Fn() -> Box<dyn Drafter>> =
        if copy { Box::new(|| Box::new(gb_spec::CopyDrafter::new(8, MAX_DRAFTS))) } else { Box::new(|| Box::new(NoDrafts)) };
    let window = sp.model.window_rows;
    let cost = CostModel::from_table(vec![(1, 1.0), (window, 1.0)]);
    boot::mark("kv_planned", Some(gib(sp.plan.kv_tokens * sp.profile.kv_bytes_per_token())));
    let engine = Engine::new(backend, admission, EngineConfig { max_rows: window, max_drafts: MAX_DRAFTS, cost, drafting }, make);
    // how many of the offered drafts ride in the verify window: each stream's measured acceptance by position against the cost of
    // the round (replies are the same bytes under any budget); with no drafter there is nothing to budget
    let engine = if drafting {
        let (decay, weight) = lab_curve();
        engine.with_budget(BudgetPolicy::Curve, round_cost(window)).with_curve_estimator(decay, weight)
    } else {
        engine
    };
    boot::fact("spec_budget", if drafting { "curve" } else { "none" });
    let engine = if cache.enabled() { engine.with_prefix_cache(interactive_prefix_config_from_env()?) } else { engine };
    // the encoder is published only now that the engine exists: a request that carries an image cannot arrive before
    if let (Some((t, v)), Some(slot)) = (tower, o.vision.as_ref()) {
        let pp_id = super::vision::image_preprocessor(o).id();
        let enc = super::vision::Inkling2Encoder::new(t, FeatureBudget::new(sp.vision_reserve), &pp_id, v.max_image_tokens)?;
        let _ = slot.set(Arc::new(crate::serve::VisionService::new(Box::new(enc), v.max_image_tokens)));
        eprintln!("rexl3 event=tp_vision_ready family=inkling2 tokens={}", v.max_image_tokens);
    }
    Ok(Box::new(engine))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_prefix_namespace_follows_the_pack_and_the_drafter() {
        let a = prefix_namespace("sha256:aa", true);
        assert_eq!(a, prefix_namespace("sha256:aa", true));
        assert_ne!(a, prefix_namespace("sha256:aa", false));
        assert_ne!(a, prefix_namespace("sha256:bb", true));
    }
}
