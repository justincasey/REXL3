//! The boot of rank 0 and the plan every rank makes: the memory plan of one rank from its free memory after its weights
//! ([`plan_rank`]; every rank plans alike, the boot gate compares the slots and pages, a follower then allocates exactly rank 0's),
//! the group ([`super::tp::leader`]), the backend and the engine.
//!
//! **Capacity.** The KV pool holds every slot's whole context (`--slots` x `--max-model-len`, or `--kv-tokens`): the family's lanes
//! are long-context lanes, each admitted at its full window. The plan logs one capacity line (`event=inkling2_plan`).

use super::backend::Inkling2Backend;
use super::config::Inkling2Config;
use super::memory::{self, Tp, SLOT_WINDOW_ROWS};
use super::model::ModelOptions;
use super::tp;
use crate::error::ModelError;
use crate::family::{BuildCtx, FamilyPlan};
use crate::hostmem::{self, MemInfo};
use crate::plan::{choose_slots, plan_memory, MemoryPlan};
use crate::serve::{gib, ServeOptions};
use gb_engine::{boot, Drafter, Engine, EngineConfig, NoDrafts, ServeEngine};
use gb_sched::{CostModel, MemoryProfile, ModelMemory};
use gb_spec::SpecMode;

/// The widest prefill chunk (the MoE prefill path's and the attention plan's limit).
pub const PREFILL_ROWS_MAX: usize = 4096;
/// Drafts one stream may offer a round (a slot's window is the anchor and these).
const MAX_DRAFTS: usize = SLOT_WINDOW_ROWS - 1;

/// A rank's plan.
#[derive(Clone, Debug)]
pub struct ServePlan {
    pub requested_slots: usize,
    pub model: ModelOptions,
    pub profile: MemoryProfile,
    pub plan: MemoryPlan,
    pub weight_bytes: u64,
    pub free_after_weights: u64,
}

/// The widest collective message of a step: the f32 partial of the widest step's rows.
pub fn message_bytes(cfg: &Inkling2Config, mo: &ModelOptions) -> usize {
    mo.prefill_rows.max(mo.window_rows) * cfg.hidden * 4
}

/// The rows of a prefill chunk for these options.
pub fn prefill_rows(o: &ServeOptions) -> usize {
    o.prefill_chunk.clamp(1, PREFILL_ROWS_MAX)
}

/// This rank's plan from its free memory now (before its weights are read): the weights the bind says it loads come out, the
/// listed buffers and the blanket reserve, the floor, then the slots' state and the KV pool.
pub fn plan_rank(fam: &FamilyPlan, cfg: &Inkling2Config, o: &ServeOptions, topo: Tp) -> Result<ServePlan, ModelError> {
    tp::kv_dtype()?;
    let (_, _, w) = tp::bind_rank(&fam.dir, cfg, topo)?;
    let weight_bytes = super::device::weight_bytes(cfg, &w);
    let max_context = o.max_model_len.min(cfg.model_max_length);
    let mo0 = ModelOptions { slots: 1, kv_pages: 1, max_context, prefill_rows: prefill_rows(o), window_rows: o.window_rows };
    let profile = memory::memory_profile(cfg, topo, &mo0.memory_options()).map_err(|e| ModelError::Config(e.to_string()))?;
    let (cuda_free, _) = gb_cuda::rt::mem_info()?;
    let host = MemInfo::read();
    let free = hostmem::planning_free(cuda_free as u64, host.as_ref()).saturating_sub(weight_bytes);
    let cap = |slots: usize| o.kv_tokens.map_or(max_context as u64 * slots as u64, |t| t as u64);
    let plan_at = |slots: usize| plan_memory(&profile, free, o.floor_bytes, slots, cap(slots), 0);
    let choice = choose_slots(o.slots, o.slots_auto, cap(o.slots), plan_at).map_err(|e| {
        ModelError::Config(format!("inkling2 memory plan: {e}; MemAvailable after the weights {:.1} GiB", gib(free)))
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
    eprintln!("{}", hostmem::memory_view_line(cuda_free as u64, host.as_ref(), o.floor_bytes));
    let model = ModelOptions { slots: choice.slots, kv_pages: p.kv_blocks, ..mo0 };
    Ok(ServePlan { requested_slots: choice.requested, model, profile, plan: choice.plan, weight_bytes, free_after_weights: free })
}

/// The capacity line of a plan.
pub fn capacity_line(sp: &ServePlan, o: &ServeOptions) -> String {
    let p = &sp.plan;
    format!(
        "rexl3 event=inkling2_plan slots={} max_context={} kv_pages={} kv_tokens={} kv_gib={:.2} lanes_at_max_context={} weights_gib={:.2} \
         free_after_gib={:.2} floor_gib={:.2} reserve_gib={:.2} state_mib_per_slot={:.1} kv_bytes_per_token={} kv_dtype=int8",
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
        sp.profile.kv_bytes_per_token()
    )
}

/// Rank 0's boot: the plan, the group, the engine.
pub fn build(fam: &FamilyPlan, ctx: &BuildCtx<'_>, cfg: &Inkling2Config) -> Result<Box<dyn ServeEngine>, ModelError> {
    let o = ctx.options;
    let tpo = tp::group(o)?;
    if tpo.rank != 0 {
        return Err(ModelError::Config(format!("--tp-rank {} follows rank 0 and serves no engine", tpo.rank)));
    }
    if o.vision.is_some() {
        return Err(ModelError::NotBuilt("inkling2: this engine serves text; start with --no-vision".into()));
    }
    let drafting = o.drafting && matches!(o.spec, SpecMode::Copy | SpecMode::Auto);
    if o.spec == SpecMode::Mtp {
        return Err(ModelError::NotBuilt(
            "--spec mtp: the Inkling 2 DSpark drafter is not built; use --spec none or copy".into(),
        ));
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
    let leader = tp::leader(&listener, tpo, &fam.dir, cfg, &sp.model)?;
    let backend = Inkling2Backend::new(leader, prefill_rows(o), &sp.model)?;
    let admission = sp
        .plan
        .admission(ModelMemory::from_profile(&sp.profile, 0, 0), sp.model.slots, sp.model.max_context)
        .map_err(|e| ModelError::Config(e.to_string()))?;
    let make: Box<dyn Fn() -> Box<dyn Drafter>> =
        if drafting { Box::new(|| Box::new(gb_spec::CopyDrafter::new(8, MAX_DRAFTS))) } else { Box::new(|| Box::new(NoDrafts)) };
    let window = sp.model.window_rows;
    let cost = CostModel::from_table(vec![(1, 1.0), (window, 1.0)]);
    boot::mark("kv_planned", Some(gib(sp.plan.kv_tokens * sp.profile.kv_bytes_per_token())));
    let engine = Engine::new(backend, admission, EngineConfig { max_rows: window, max_drafts: MAX_DRAFTS, cost, drafting }, make);
    Ok(Box::new(engine))
}
