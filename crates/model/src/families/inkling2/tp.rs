//! The four-rank group (`inkling2_tp4`): the lockstep runtime of `crate::lockstep` instantiated for one Inkling 2 rank, its
//! communicator, its boot gate and the follower process.
//!
//! * **Lockstep.** Rank 0 serves HTTP and runs the engine around a [`TpLeader`] of its [`Inkling2Rank`]; ranks 1..3 replay its calls
//!   ([`follow`]). The family forwards only the core calls (begin, end, prefill chunk, window, commit, flush); every rank computes
//!   the same gathered candidates, which the leader compares by digest.
//! * **Collective.** NCCL's one-shot exchange (`NcclComm::oneshot_sum_f32`): every rank sends its operand to every peer and one kernel
//!   sums the 4 operands in rank order. It is the only collective this family issues, for every message, so the summation order of
//!   an element is fixed (`((p0 + p1) + p2) + p3`, the numerics notes: the TP all-reduce) and does not depend on the message's size, which the
//!   ring's would. Its staging is reserved for the widest step at boot and its peers connected eagerly, before any step.
//! * **Boot gate.** Beyond the shared geometry, the ranks agree on [`I2Facts`]: the split pack identity
//!   (`fingerprint::fingerprint`, computed alike on every rank from the shared tensors and the index's manifest of the expert shards),
//!   the KV element type, the window rows and the collective. A rank that differs is refused by name before any weight is read.
//! * **Ranks.** Exactly four: the kernels are built for 12 query and 2 KV heads a rank; any other group size is refused by name.

use super::bind::{self, RankSel};
use super::config::Inkling2Config;
use super::device;
use super::inventory::{self, ExpertStaging};
use super::memory::Tp;
use super::model::{GroupComm, Inkling2Rank, ModelOptions};
use crate::error::ModelError;
use crate::forward::Candidates;
use crate::lockstep::{
    self, fact_differs, BootGate, CallReply, Dec, Enc, FamilyCall, FollowerConfig, FollowerExit, LockstepRuntime, Rendezvous,
    TpLeader, TpTimeouts, WireError,
};
use crate::rows::RowBatch;
use crate::serve::TpOptions;
use gb_cuda::nccl::{NcclComm, NcclUniqueId};
use gb_engine::boot;
use std::path::Path;
use std::sync::{Arc, Mutex};

/// The group size this family runs at.
pub const RANKS: usize = 4;

/// The family's calls beyond the core ones: none yet (the drafter adds its own, kinds from 32).
#[derive(Clone, Debug, PartialEq)]
pub enum I2Call {}

/// What the ranks must agree on beyond the shared geometry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct I2Facts {
    /// `fingerprint::fingerprint` of the rank's pack folder: the split identity under split staging (every rank computes the same).
    pub identity: String,
    /// The KV element type (`REXL3_KV_DTYPE`): int8 is the only one this family runs.
    pub kv_dtype: String,
    pub window_rows: u32,
    /// The collective's form and its staging limit.
    pub collective: String,
}

impl FamilyCall for I2Call {
    type Facts = I2Facts;

    fn kind(&self) -> u8 {
        match *self {}
    }
    fn name(&self) -> &'static str {
        match *self {}
    }
    fn encode(&self, _e: &mut Enc) {
        match *self {}
    }
    fn decode(_kind: u8, _d: &mut Dec<'_>) -> Result<Option<Self>, WireError> {
        Ok(None)
    }
    fn encode_facts(f: &I2Facts, e: &mut Enc) {
        e.str(&f.identity);
        e.str(&f.kv_dtype);
        e.u32(f.window_rows);
        e.str(&f.collective);
    }
    fn decode_facts(d: &mut Dec<'_>) -> Result<I2Facts, WireError> {
        Ok(I2Facts {
            identity: d.str("inkling2 pack identity")?,
            kv_dtype: d.str("inkling2 KV dtype")?,
            window_rows: d.u32("inkling2 window rows")?,
            collective: d.str("inkling2 collective")?,
        })
    }
    fn check_facts(a: &I2Facts, b: &I2Facts, who: u32) -> Vec<String> {
        [
            fact_differs(
                "pack identity (fingerprint of the shared tensors and the expert-shard manifest)",
                &a.identity,
                &b.identity,
                who,
            ),
            fact_differs("KV dtype (--kv-dtype)", &a.kv_dtype, &b.kv_dtype, who),
            fact_differs("window rows (--window-rows)", a.window_rows, b.window_rows, who),
            fact_differs("collective", &a.collective, &b.collective, who),
        ]
        .into_iter()
        .flatten()
        .collect()
    }
}

/// The boot gate of this family.
pub type Gate = BootGate<I2Call>;

impl LockstepRuntime for Inkling2Rank {
    type Call = I2Call;

    fn vocab_size(&self) -> usize {
        Inkling2Rank::vocab_size(self)
    }
    fn begin_slot(&mut self, slot: usize) -> Result<(), ModelError> {
        Inkling2Rank::begin_slot(self, slot)
    }
    fn end_slot(&mut self, slot: usize) {
        Inkling2Rank::end_slot(self, slot)
    }
    fn prefill_chunk(&mut self, b: &RowBatch, want: Option<usize>) -> Result<Option<Candidates>, ModelError> {
        Inkling2Rank::prefill_chunk(self, b, want)
    }
    fn window_candidates(&mut self, b: &RowBatch, count: usize) -> Result<Candidates, ModelError> {
        Inkling2Rank::window_candidates(self, b, count)
    }
    fn commit(&mut self, slot: usize, keep: usize) {
        Inkling2Rank::commit(self, slot, keep)
    }
    fn flush(&mut self) -> Result<(), ModelError> {
        Inkling2Rank::flush(self)
    }
    fn apply_call(&mut self, _seq: u64, call: I2Call) -> Result<CallReply, ModelError> {
        match call {}
    }
}

/// The timeouts of a group from its options.
pub fn timeouts(tp: &TpOptions) -> TpTimeouts {
    TpTimeouts {
        connect: tp.connect_timeout,
        ready: tp.ready_timeout,
        peer: tp.peer_timeout,
        write: tp.peer_timeout,
        ..TpTimeouts::default()
    }
}

/// The group's options, refused by name unless they name four ranks.
pub fn group(o: &crate::serve::ServeOptions) -> Result<&TpOptions, ModelError> {
    match o.tp.as_ref().filter(|t| t.is_group()) {
        Some(t) if t.ranks == RANKS => Ok(t),
        Some(t) => Err(ModelError::Config(format!(
            "inkling2 runs as a group of exactly {RANKS} ranks (12 query and 2 KV heads, 96 experts a rank), not --tp-ranks {}",
            t.ranks
        ))),
        None => Err(ModelError::Config(format!(
            "inkling2 runs only as a tensor-parallel group of {RANKS} ranks (one per DGX Spark): pass --tp-ranks {RANKS} --tp-rank R \
             --tp-peer HOST:PORT"
        ))),
    }
}

/// The KV element type the process is configured for: int8 is the only one this family runs.
pub fn kv_dtype() -> Result<String, ModelError> {
    let d = gb_cuda::nemotron_attn::configured_kv_dtype().map_err(ModelError::Config)?;
    if d != gb_cuda::nemotron_attn::KvDtype::Int8 {
        return Err(ModelError::Config(format!(
            "inkling2 keeps its global layers' KV in int8 pages only: pass --kv-dtype int8 (got {})",
            d.name()
        )));
    }
    Ok(d.name().to_string())
}

/// The collective's form as the gate compares it.
pub fn collective_label(max_bytes: usize) -> String {
    format!("oneshot-rank-order:max={max_bytes}")
}

/// The pack's identity on this rank (the split form under split staging).
pub fn identity(dir: &Path) -> Result<String, ModelError> {
    let pack = crate::pack::Pack::open(dir).map_err(|e| ModelError::Config(format!("{}: {e}", dir.display())))?;
    Ok(crate::fingerprint::fingerprint(&pack.ck))
}

/// The communicator, kept so the watchdog can abort it from its own thread.
static GROUP_COMM: Mutex<Option<Arc<GroupComm>>> = Mutex::new(None);

/// Aborts the group's communicator (bounded: `ncclCommAbort` may block behind pending work; the exit backstop ends the process).
pub fn abort_group_comm() {
    let c = GROUP_COMM.lock().unwrap_or_else(|p| p.into_inner()).clone();
    if let Some(c) = c {
        let (tx, rx) = std::sync::mpsc::channel::<()>();
        let spawned = std::thread::Builder::new().name("i2-comm-abort".into()).spawn(move || {
            c.comm.abort();
            let _ = tx.send(());
        });
        if spawned.is_ok() && rx.recv_timeout(std::time::Duration::from_secs(3)).is_err() {
            eprintln!("rexl3 level=error event=tp_comm_abort_timeout (ncclCommAbort did not return; the exit backstop ends the process)");
        }
    }
}

/// The communicator's asynchronous error, named.
pub fn group_comm_health() -> Option<String> {
    let c = GROUP_COMM.lock().unwrap_or_else(|p| p.into_inner()).clone();
    c.and_then(|c| c.comm.async_error())
        .map(|code| format!("NCCL reports an asynchronous error (code {code}) on this rank's communicator"))
}

/// The bootstrap's tag byte: the collective form both sides must run (a build that differs is refused before NCCL is joined).
const BOOTSTRAP_TAG: u8 = 0x49;

/// Creates the communicator: rank 0 makes the NCCL unique id and offers it with the tag to every follower (each checks it before
/// acknowledging), every rank joins, reserves the one-shot staging for `max_bytes` and connects its peers with one eager exchange.
pub fn make_comm(topo: Tp, max_bytes: usize, rv: &mut Rendezvous<'_, I2Call>) -> Result<Arc<GroupComm>, ModelError> {
    if std::env::var_os("NCCL_MAX_NCHANNELS").is_none() {
        std::env::set_var("NCCL_MAX_NCHANNELS", lockstep::DEFAULT_NCCL_CHANNELS);
    }
    let n = NcclUniqueId::BYTES;
    let offer = if topo.rank == 0 {
        let id = NcclComm::new_unique_id()
            .map_err(|e| ModelError::Config(format!("ncclGetUniqueId: {e} (is libnccl on LD_LIBRARY_PATH / REXL3_NCCL_LIB?)")))?;
        let mut b = id.as_bytes().to_vec();
        b.push(BOOTSTRAP_TAG);
        Some(b)
    } else {
        None
    };
    let check = move |b: &[u8]| -> Result<(), String> {
        if b.len() != n + 1 || b[n] != BOOTSTRAP_TAG {
            return Err(format!(
                "the communicator's bootstrap is {} bytes (tag {:?}), this build expects {} bytes tagged {BOOTSTRAP_TAG:#x}",
                b.len(),
                b.get(n),
                n + 1
            ));
        }
        Ok(())
    };
    let bytes = rv.exchange_checked(offer, check)?;
    check(&bytes).map_err(ModelError::Config)?;
    let id = NcclUniqueId::from_bytes(&bytes[..n]).ok_or_else(|| ModelError::Config("the NCCL unique id is malformed".into()))?;
    gb_cuda::rt::init_context()?;
    let t0 = std::time::Instant::now();
    let comm = NcclComm::init(topo.rank, topo.ranks, &id).map_err(|e| {
        ModelError::Config(format!("rank {}: ncclCommInitRank failed: {e} (library {})", topo.rank, NcclComm::library_path()))
    })?;
    comm.reserve_oneshot_staging(max_bytes)?;
    // NCCL connects its point-to-point transport lazily: connect it now, outside any step
    {
        let st = gb_cuda::Stream::new()?;
        let mut scratch = gb_cuda::DevBuf::zeroed(64)?;
        comm.oneshot_sum_f32(&mut scratch, 0, 16, &st)?;
        st.sync()?;
    }
    eprintln!(
        "rexl3 event=tp_comm rank={} ranks={} status=nccl collective={} staging_bytes={} library={} version={} init_s={:.2} env=\"{}\"",
        topo.rank,
        topo.ranks,
        collective_label(max_bytes),
        NcclComm::oneshot_staging_bytes(topo.ranks, max_bytes),
        NcclComm::library_path(),
        NcclComm::version().unwrap_or(0),
        t0.elapsed().as_secs_f64(),
        gb_cuda::nccl::nccl_environment().join(" ")
    );
    let g = Arc::new(GroupComm { comm, ranks: topo.ranks, max_bytes });
    *GROUP_COMM.lock().unwrap_or_else(|p| p.into_inner()) = Some(g.clone());
    Ok(g)
}

/// Which experts the folder holds: the rank's own (the split staging) or every one (a whole pack).
fn staging_of(cfg: &Inkling2Config, inv: &inventory::PackInventory, rank: usize) -> ExpertStaging {
    let other = (rank + 1) % RANKS;
    if inv.groups.contains_key(&format!("model.llm.layers.0.mlp.experts.{other}.gate_proj")) && cfg.experts > other {
        ExpertStaging::Full
    } else {
        ExpertStaging::Owned
    }
}

/// The rank's bind over its folder: the plain tensors at its slices and its owned experts. The scan comes back for the loader.
pub fn bind_rank(
    dir: &Path,
    cfg: &Inkling2Config,
    topo: Tp,
) -> Result<(gb_exl3::checkpoint::Checkpoint, inventory::PackInventory, bind::Inkling2Weights), ModelError> {
    let (ck, inv) = inventory::scan(dir).map_err(ModelError::Config)?;
    let staging = staging_of(cfg, &inv, topo.rank);
    let w = bind::bind(cfg, &inv, RankSel { rank: topo.rank, ranks: topo.ranks, staging })
        .map_err(|e| ModelError::Config(e.to_string()))?;
    Ok((ck, inv, w))
}

/// Loads this rank's shard and builds its runtime with the group's options.
pub fn load_rank(
    dir: &Path,
    cfg: &Inkling2Config,
    topo: Tp,
    mo: &ModelOptions,
    comm: Arc<GroupComm>,
) -> Result<Inkling2Rank, ModelError> {
    let t0 = std::time::Instant::now();
    let (ck, inv, w) = bind_rank(dir, cfg, topo)?;
    let dw = device::load(cfg, dir, &ck, &inv, &w)?;
    drop((ck, inv, w));
    let bytes = dw.bytes;
    let rank = Inkling2Rank::new(cfg.clone(), topo, dw, comm, mo.clone())?;
    let host = crate::hostmem::MemInfo::read();
    eprintln!(
        "rexl3 event=tp_rank_loaded rank={} weights_gib={:.2} buffers_gib={:.2} load_s={:.1} mem_available_gib={:.1}",
        topo.rank,
        bytes as f64 / (1u64 << 30) as f64,
        rank.buffer_bytes as f64 / (1u64 << 30) as f64,
        t0.elapsed().as_secs_f64(),
        host.map_or(0.0, |h| h.available as f64 / (1u64 << 30) as f64)
    );
    Ok(rank)
}

/// This rank's gate for a planned model.
pub fn gate(dir: &Path, mo: &ModelOptions, topo: Tp, max_bytes: usize) -> Result<Gate, ModelError> {
    let pack = crate::families::nemotron_h_omni::prefix::pack_identity(dir).map_err(ModelError::Config)?;
    let facts = I2Facts {
        identity: identity(dir)?,
        kv_dtype: kv_dtype()?,
        window_rows: mo.window_rows as u32,
        collective: collective_label(max_bytes),
    };
    Ok(BootGate::new(pack, 0, mo.slots as u32, mo.kv_pages as u64, mo.max_context as u64, mo.prefill_rows as u32, facts)
        .at(topo.rank, topo.ranks))
}

/// Rank 0: accepts the three followers, gates them, creates the communicator, loads its shard and waits for theirs. The leader the
/// engine is built around.
pub fn leader(
    listener: &std::net::TcpListener,
    tp: &TpOptions,
    dir: &Path,
    cfg: &Inkling2Config,
    mo: &ModelOptions,
) -> Result<TpLeader<Inkling2Rank>, ModelError> {
    let t = timeouts(tp);
    let topo = Tp { rank: 0, ranks: tp.ranks };
    let max_bytes = super::engine::message_bytes(cfg, mo);
    if std::env::var_os("NCCL_MAX_NCHANNELS").is_none() {
        std::env::set_var("NCCL_MAX_NCHANNELS", lockstep::DEFAULT_NCCL_CHANNELS);
    }
    let gate = gate(dir, mo, topo, max_bytes)?;
    eprintln!(
        "rexl3 event=tp_leader_waiting peer={} ranks={} slots={} kv_pages={} max_context={} prefill_rows={} identity={} nccl=\"{}\"",
        tp.peer,
        tp.ranks,
        gate.slots,
        gate.kv_pages,
        gate.max_context,
        gate.prefill_rows,
        gate.family.identity,
        lockstep::nccl_summary(&gate.nccl)
    );
    let links = lockstep::accept_group(listener, &gate, &t)?;
    let t0 = std::time::Instant::now();
    let leader = lockstep::boot_leader_group(
        links,
        &gate,
        &t,
        |rv| make_comm(topo, max_bytes, rv),
        |comm| load_rank(dir, cfg, topo, mo, comm),
    )?;
    leader.on_group_lost(Box::new(abort_group_comm));
    leader.on_comm_health(Arc::new(group_comm_health));
    boot::mark("tp_group_ready", None);
    eprintln!("rexl3 event=tp_group_ready ranks={} boot_s={:.1}", tp.ranks, t0.elapsed().as_secs_f64());
    Ok(leader)
}

/// A follower (ranks 1..3): plans as rank 0 does, connects, gates, loads its shard with rank 0's options, says Ready and replays rank
/// 0's calls until the group ends.
pub fn follow(plan: crate::family::FamilyPlan, ctx: &crate::family::BuildCtx<'_>, cfg: Inkling2Config) -> Result<(), ModelError> {
    let o = ctx.options;
    let tp = group(o)?;
    if tp.rank == 0 {
        return Err(ModelError::Config("rank 0 serves; only ranks 1..3 follow".into()));
    }
    if std::env::var_os("NCCL_MAX_NCHANNELS").is_none() {
        std::env::set_var("NCCL_MAX_NCHANNELS", lockstep::DEFAULT_NCCL_CHANNELS);
    }
    let dir = plan.dir.clone();
    let t = timeouts(tp);
    let topo = Tp { rank: tp.rank, ranks: tp.ranks };
    let mut link = lockstep::connect_leader_as::<I2Call>(tp.rank, &tp.peer, t.connect, t.write)?;
    let planned = (|| -> Result<(ModelOptions, Gate), ModelError> {
        let sp = super::engine::plan_rank(&plan, &cfg, o, topo)?;
        let gate = gate(&dir, &sp.model, topo, super::engine::message_bytes(&cfg, &sp.model))?;
        eprintln!(
            "rexl3 event=tp_follower_plan rank={} slots={} kv_pages={} max_context={} weights_gib={:.2} free_after_gib={:.2} identity={}",
            tp.rank,
            sp.model.slots,
            sp.model.kv_pages,
            sp.model.max_context,
            crate::serve::gib(sp.weight_bytes),
            crate::serve::gib(sp.free_after_weights),
            gate.family.identity
        );
        Ok((sp.model, gate))
    })();
    let (mine, gate) = match planned {
        Ok(p) => p,
        Err(e) => {
            link.refuse(&format!("rank {} cannot plan: {e}", tp.rank));
            return Err(e);
        }
    };
    let max_bytes = super::engine::message_bytes(&cfg, &mine);
    boot::mark("tp_follower_planned", None);
    let t0 = std::time::Instant::now();
    let (rt, link) = lockstep::boot_follower(
        link,
        &gate,
        &t,
        // the staging limit follows from the prefill and window rows, which the gate compared (the collective's label)
        |rv| make_comm(topo, max_bytes, rv),
        |leader: &Gate, comm| {
            let mo = ModelOptions {
                slots: leader.slots as usize,
                kv_pages: leader.kv_pages as usize,
                max_context: leader.max_context as usize,
                prefill_rows: leader.prefill_rows as usize,
                window_rows: leader.family.window_rows as usize,
            };
            load_rank(&dir, &cfg, topo, &mo, comm)
        },
    )?;
    eprintln!("rexl3 event=tp_follower_ready rank={} boot_s={:.1}", tp.rank, t0.elapsed().as_secs_f64());
    boot::mark("tp_follower_ready", None);
    let mut fc = FollowerConfig::new(t).with_rank(tp.rank);
    fc.stop = crate::serve::follower_stop_flag();
    fc.abort_hook = Some(Box::new(abort_group_comm));
    fc.health = Some(Arc::new(group_comm_health));
    let rank = tp.rank;
    fc.on_progress = Some(Box::new(move |s| {
        eprintln!(
            "rexl3 event=tp_follower_stats applied={} errors={} prefills={} windows={} rank={rank}",
            s.applied, s.errors, s.prefills, s.windows
        );
    }));
    match lockstep::run_follower(rt, link, fc)? {
        FollowerExit::Shutdown(why) => {
            eprintln!("rexl3 event=tp_follower_exit reason=\"leader shutdown: {why}\"");
            Ok(())
        }
        FollowerExit::Stopped => {
            eprintln!("rexl3 event=tp_follower_exit reason=\"stopped\"");
            Ok(())
        }
        FollowerExit::LeaderLost(why) => Err(ModelError::StateLost(format!("rank 0 was lost: {why}"))),
    }
}
