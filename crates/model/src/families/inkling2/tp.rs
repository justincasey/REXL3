//! The four-rank group (`inkling2_tp4`): the lockstep runtime of `crate::lockstep` instantiated for one Inkling 2 rank, its
//! communicator, its boot gate and the follower process.
//!
//! * **Lockstep.** Rank 0 serves HTTP and runs the engine around a [`TpLeader`] of its [`Inkling2Rank`]; ranks 1..3 replay its calls
//!   ([`follow`]). The family forwards the core calls (begin, end, prefill chunk, window, commit, flush) and its own ([`I2Call`], kinds
//!   32 and up): the DSpark proposal (every rank drafts, the drafter's all-reduces are the group's, the drafts are compared by digest),
//!   the prefill chunk that carries image rows (rank 0 encodes; the rows travel in the call and every rank splices the same bits), and
//!   the prefix cache's snapshot, restore and release (cache calls: each rank answers with its digest, rank 0 decides). Every rank
//!   computes the same gathered candidates, which the leader compares by digest.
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
use super::vision::{Inkling2ImageFeatures, Inkling2Splice};
use crate::error::ModelError;
use crate::forward::Candidates;
use crate::lockstep::{
    self, fact_differs, BootGate, CallReply, Dec, Enc, FamilyCall, FollowerConfig, FollowerExit, LockstepRuntime, Rendezvous,
    TpLeader, TpTimeouts, WireError,
};
use crate::rows::RowBatch;
use crate::serve::TpOptions;
use gb_cuda::inkling2::vision::OUT_HIDDEN;
use gb_cuda::nccl::{NcclComm, NcclUniqueId};
use gb_cuda::roce::RoceConfig;
use gb_cuda::roce_mesh::{self, RoceMesh};
use gb_engine::boot;
use std::path::Path;
use std::sync::{Arc, Mutex};

/// The group size this family runs at.
pub const RANKS: usize = 4;

/// The family's calls beyond the core ones (kinds from 32).
#[derive(Clone, Debug, PartialEq)]
pub enum I2Call {
    /// The DSpark drafter's block for each `(slot, anchor)` (kind 32). Answered with the digest of the drafts.
    Propose { reqs: Vec<(u32, u32)> },
    /// A prefill chunk of one prompt whose image rows take `splices` (kind 33): `Msg::Prefill` with the rows rank 0's tower made.
    PrefillImage { batch: RowBatch, want: Option<u32>, splices: Vec<SpliceWire> },
    /// Allocate the prefix cache's snapshot slots (kind 34). Answered with a snapshot slot's bytes.
    EnableSnapshots { slots: u32 },
    /// A snapshot of `slot` at `len` tokens (kind 35, a cache call): answered with the snapshot's digest, or
    /// [`lockstep::SNAPSHOT_SKIPPED`] when the rank had no free slot.
    Snapshot { slot: u32, len: u32 },
    /// Start `slot` over from snapshot `snap` (kind 36, a cache call): answered with the restored state's digest.
    Restore { slot: u32, snap: u32, len: u32, pages: Vec<u32> },
    /// Let go of snapshot `snap` and its pages (kind 37, a cache call nobody waits for).
    Release { snap: u32, pages: Vec<u32> },
}

/// One image splice on the wire: `n` bf16 rows of 4,608 for chunk rows `dst .. dst + n` (`data` little-endian, `n x 9,216` bytes).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpliceWire {
    pub dst: u32,
    pub n: u32,
    pub data: Vec<u8>,
}

impl SpliceWire {
    /// The wire form of a splice rank 0 runs.
    pub fn of(s: &Inkling2Splice) -> SpliceWire {
        let data = s.rows().iter().flat_map(|x| x.to_le_bytes()).collect();
        SpliceWire { dst: s.dst as u32, n: s.n as u32, data }
    }

    /// The splice a follower runs: the same rows at the same chunk rows (its features are the clipped rows alone).
    pub fn splice(&self) -> Result<Inkling2Splice, ModelError> {
        let n = self.n as usize;
        if self.data.len() != n * OUT_HIDDEN * 2 {
            return Err(ModelError::Request(format!("an image splice of {n} rows carries {} bytes", self.data.len())));
        }
        let rows = self.data.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        let feats = Inkling2ImageFeatures::from_rows(rows, (1, n), 0)?;
        Ok(Inkling2Splice { feats: Arc::new(feats), src: 0, dst: self.dst as usize, n })
    }
}

/// The digest of a proposal's drafts (FNV-1a of the token ids): what every rank's ack of a [`I2Call::Propose`] must carry.
pub fn drafts_digest(d: &[[u32; gb_cuda::inkling2::dspark::DRAFTS]]) -> u64 {
    d.iter().flatten().fold(0xcbf2_9ce4_8422_2325u64, |h, &t| {
        t.to_le_bytes().iter().fold(h, |h, &b| (h ^ b as u64).wrapping_mul(0x0100_0000_01b3))
    })
}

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
    /// The DSpark drafter and its layer-2 plane format (`none` when the group does not draft): every rank drafts or none does.
    pub drafter: String,
}

impl I2Facts {
    /// The drafter fact of a rank with these options.
    pub fn drafter_label(drafter: bool) -> String {
        if drafter {
            format!("dspark:plane={:?}", super::memory::DRAFT_PLANE)
        } else {
            "none".into()
        }
    }
}

impl FamilyCall for I2Call {
    type Facts = I2Facts;

    fn kind(&self) -> u8 {
        match self {
            I2Call::Propose { .. } => 32,
            I2Call::PrefillImage { .. } => 33,
            I2Call::EnableSnapshots { .. } => 34,
            I2Call::Snapshot { .. } => 35,
            I2Call::Restore { .. } => 36,
            I2Call::Release { .. } => 37,
        }
    }
    fn name(&self) -> &'static str {
        match self {
            I2Call::Propose { .. } => "inkling2_propose",
            I2Call::PrefillImage { .. } => "inkling2_prefill_image",
            I2Call::EnableSnapshots { .. } => "inkling2_enable_snapshots",
            I2Call::Snapshot { .. } => "inkling2_snapshot",
            I2Call::Restore { .. } => "inkling2_restore",
            I2Call::Release { .. } => "inkling2_release",
        }
    }
    fn encode(&self, e: &mut Enc) {
        match self {
            I2Call::Propose { reqs } => {
                e.u64(reqs.len() as u64);
                for &(s, a) in reqs {
                    e.u32(s);
                    e.u32(a);
                }
            }
            I2Call::PrefillImage { batch, want, splices } => {
                lockstep::enc_batch(e, batch);
                e.opt_u32(*want);
                e.u64(splices.len() as u64);
                for s in splices {
                    e.u32(s.dst);
                    e.u32(s.n);
                    e.bytes(&s.data);
                }
            }
            I2Call::EnableSnapshots { slots } => e.u32(*slots),
            I2Call::Snapshot { slot, len } => {
                e.u32(*slot);
                e.u32(*len);
            }
            I2Call::Restore { slot, snap, len, pages } => {
                e.u32(*slot);
                e.u32(*snap);
                e.u32(*len);
                e.u32s(pages);
            }
            I2Call::Release { snap, pages } => {
                e.u32(*snap);
                e.u32s(pages);
            }
        }
    }
    fn decode(kind: u8, d: &mut Dec<'_>) -> Result<Option<Self>, WireError> {
        Ok(Some(match kind {
            32 => {
                let n = d.len(8, "inkling2 proposals")?;
                let mut reqs = Vec::with_capacity(n);
                for _ in 0..n {
                    reqs.push((d.u32("inkling2 proposal slot")?, d.u32("inkling2 proposal anchor")?));
                }
                I2Call::Propose { reqs }
            }
            33 => {
                let batch = lockstep::dec_batch(d)?;
                let want = d.opt_u32("inkling2 prefill want")?;
                let n = d.len(12, "inkling2 image splices")?;
                let mut splices = Vec::with_capacity(n);
                for _ in 0..n {
                    let dst = d.u32("inkling2 splice row")?;
                    let n = d.u32("inkling2 splice rows")?;
                    splices.push(SpliceWire { dst, n, data: d.bytes("inkling2 splice data")? });
                }
                I2Call::PrefillImage { batch, want, splices }
            }
            34 => I2Call::EnableSnapshots { slots: d.u32("inkling2 snapshot slots")? },
            35 => I2Call::Snapshot { slot: d.u32("inkling2 snapshot slot")?, len: d.u32("inkling2 snapshot length")? },
            36 => I2Call::Restore {
                slot: d.u32("inkling2 restore slot")?,
                snap: d.u32("inkling2 restore snapshot")?,
                len: d.u32("inkling2 restore length")?,
                pages: d.u32s("inkling2 restore pages")?,
            },
            37 => I2Call::Release { snap: d.u32("inkling2 release snapshot")?, pages: d.u32s("inkling2 release pages")? },
            _ => return Ok(None),
        }))
    }
    fn counts_as_prefill(&self) -> bool {
        matches!(self, I2Call::PrefillImage { .. })
    }
    fn encode_facts(f: &I2Facts, e: &mut Enc) {
        e.str(&f.identity);
        e.str(&f.kv_dtype);
        e.u32(f.window_rows);
        e.str(&f.collective);
        e.str(&f.drafter);
    }
    fn decode_facts(d: &mut Dec<'_>) -> Result<I2Facts, WireError> {
        Ok(I2Facts {
            identity: d.str("inkling2 pack identity")?,
            kv_dtype: d.str("inkling2 KV dtype")?,
            window_rows: d.u32("inkling2 window rows")?,
            collective: d.str("inkling2 collective")?,
            drafter: d.str("inkling2 drafter")?,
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
            fact_differs("drafter (--spec)", &a.drafter, &b.drafter, who),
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
    fn has_mtp(&self) -> bool {
        self.has_drafter()
    }
    fn snapshots_supported() -> bool {
        true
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
        match call {
            I2Call::Propose { reqs } => {
                let reqs: Vec<(usize, u32)> = reqs.iter().map(|&(s, a)| (s as usize, a)).collect();
                self.propose(&reqs).map(|d| CallReply::digest(drafts_digest(&d)))
            }
            I2Call::PrefillImage { batch, want, splices } => {
                let splices = splices.iter().map(SpliceWire::splice).collect::<Result<Vec<_>, _>>()?;
                let c = self.prefill_chunk_mm(&batch, want.map(|w| w as usize), &splices)?;
                Ok(CallReply::digest(c.as_ref().map_or(0, lockstep::candidates_digest)))
            }
            I2Call::EnableSnapshots { slots } => {
                self.enable_snapshots(slots as usize).map(|()| CallReply::digest(self.snapshot_bytes() as u64))
            }
            I2Call::Snapshot { slot, len } => Ok(CallReply::digest(
                self.take_snapshot(slot as usize, len as usize)?
                    .map_or(lockstep::SNAPSHOT_SKIPPED, |(_, _, d)| lockstep::taken_digest(d)),
            )),
            I2Call::Restore { slot, snap, len, pages } => self
                .restore_prefix(slot as usize, snap, &pages, len as usize)
                .map(|d| CallReply::digest(lockstep::taken_digest(d))),
            I2Call::Release { snap, pages } => {
                self.release_prefix(snap, &pages);
                Ok(CallReply::NONE)
            }
        }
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
        if let Some(m) = c.mesh.as_ref() {
            m.abort(); // every kernel spinning on a flag returns within 256 polls
        }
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
    c.and_then(|c| {
        c.comm
            .async_error()
            .map(|code| format!("NCCL reports an asynchronous error (code {code}) on this rank's communicator"))
            .or_else(|| c.mesh.as_ref().and_then(|m| m.async_error()))
    })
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
    let mut g = GroupComm::new(comm, topo.ranks, max_bytes);
    match build_mesh(&g.comm, topo) {
        Ok(Some(m)) => {
            eprintln!(
                "rexl3 event=tp_mesh rank={} status=roce rails={} slot_bytes={} proxy_cpu={:?} isolated_threads={} setup_s={:.2}",
                topo.rank,
                m.rails(),
                m.cap_bytes(),
                m.config().proxy_cpu,
                m.isolated_threads(),
                t0.elapsed().as_secs_f64()
            );
            g.mesh = Some(m);
        }
        Ok(None) => eprintln!("rexl3 event=tp_mesh rank={} status=nccl_only", topo.rank),
        Err(e) => return Err(ModelError::Config(format!("rank {}: the RoCE mesh's setup failed on the group: {e}", topo.rank))),
    }
    let g = Arc::new(g);
    *GROUP_COMM.lock().unwrap_or_else(|p| p.into_inner()) = Some(g.clone());
    Ok(g)
}

/// Bytes a slot of the mesh holds: wire messages up to this size (the layer partials of up to 113 rows as bf16, the f32 vocabulary exchanges)
/// go over the mesh; larger ones stay on NCCL.
const MESH_SLOT_BYTES: usize = 1 << 20;

/// The RoCE mesh of the group (`REXL3_INKLING2_MESH=0` turns it off), set up with NCCL as the side channel and the group agreeing at every
/// step: any rank that cannot open, connect or start it makes every rank drop it and keep NCCL alone (the choice must be the same on every
/// rank, or the group deadlocks). `Ok(None)`: the group runs on NCCL.
fn build_mesh(comm: &NcclComm, topo: Tp) -> Result<Option<RoceMesh>, String> {
    let st = gb_cuda::Stream::new().map_err(|e| e.to_string())?;
    let agree = |flag: bool| -> Result<bool, String> {
        let all = roce_mesh::gather_blobs(comm, &[flag as u8], &st).map_err(|e| format!("mesh agreement: {e}"))?;
        Ok(all.iter().all(|b| b[0] == 1))
    };
    let wanted = std::env::var("REXL3_INKLING2_MESH").map_or(true, |v| v != "0");
    let mut mesh = None;
    if wanted {
        match roce_mesh::available()
            .and_then(|_| RoceConfig::from_env())
            .and_then(|cfg| RoceMesh::new(topo.rank, topo.ranks, &cfg, MESH_SLOT_BYTES))
        {
            Ok(m) => mesh = Some(m),
            Err(e) => eprintln!("rexl3 event=tp_mesh rank={} status=unavailable reason=\"{e}\"", topo.rank),
        }
    }
    // every rank offers [opened, blob]
    let mut mine = vec![0u8; 1 + roce_mesh::BLOB_BYTES];
    if let Some(m) = mesh.as_ref() {
        mine[0] = 1;
        mine[1..].copy_from_slice(&m.blob());
    }
    let all = roce_mesh::gather_blobs(comm, &mine, &st).map_err(|e| format!("mesh blobs: {e}"))?;
    if all.iter().any(|b| b[0] != 1) {
        return Ok(None);
    }
    let blobs: Vec<Vec<u8>> = all.iter().map(|b| b[1..].to_vec()).collect();
    let m = mesh.as_mut().expect("opened on every rank");
    let connected = match m.connect(&blobs) {
        Ok(()) => true,
        Err(e) => {
            eprintln!("rexl3 event=tp_mesh rank={} status=connect_failed reason=\"{e}\"", topo.rank);
            false
        }
    };
    if !agree(connected)? {
        return Ok(None);
    }
    // every rank is connected (its peers' QPs are ready to receive): the proxies may start
    let started = match m.start() {
        Ok(()) => true,
        Err(e) => {
            eprintln!("rexl3 event=tp_mesh rank={} status=start_failed reason=\"{e}\"", topo.rank);
            false
        }
    };
    if !agree(started)? {
        if let Some(m) = mesh.as_ref() {
            m.abort();
        }
        return Ok(None);
    }
    Ok(mesh)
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
    let dw = device::load(cfg, dir, &ck, &inv, &w, mo.drafter)?;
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
        drafter: I2Facts::drafter_label(mo.drafter),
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
                drafter: leader.family.drafter != I2Facts::drafter_label(false),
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

#[cfg(test)]
mod tests {
    use super::*;
    use gb_engine::RowRequest;

    fn round_trip(c: I2Call) {
        let mut e = Enc::new();
        c.encode(&mut e);
        let mut d = Dec::new(&e.0);
        let back = I2Call::decode(c.kind(), &mut d).unwrap().expect("a kind of this family");
        d.done("the call").unwrap();
        assert_eq!(back, c);
        assert!(c.kind() >= 32 && !lockstep::CORE_KINDS.contains(&c.kind()), "{}", c.name());
    }

    #[test]
    fn every_family_call_round_trips_the_wire() {
        let batch = RowBatch::from_requests(&[RowRequest { slot: 2, tokens: vec![5, 200_054, 200_054, 7], first_position: 40 }]);
        round_trip(I2Call::Propose { reqs: vec![(0, 11), (3, 200_000)] });
        round_trip(I2Call::Propose { reqs: vec![] });
        for want in [None, Some(3)] {
            round_trip(I2Call::PrefillImage {
                batch: batch.clone(),
                want,
                splices: vec![SpliceWire { dst: 1, n: 2, data: vec![7; 2 * OUT_HIDDEN * 2] }],
            });
        }
        round_trip(I2Call::EnableSnapshots { slots: 16 });
        round_trip(I2Call::Snapshot { slot: 1, len: 70_001 });
        round_trip(I2Call::Restore { slot: 3, snap: 1, len: 513, pages: vec![9, 4, 77] });
        round_trip(I2Call::Release { snap: 1, pages: vec![9, 4, 77] });
        // a kind that is not the family's is not decoded
        assert_eq!(I2Call::decode(31, &mut Dec::new(&[])).unwrap(), None);
    }

    #[test]
    fn a_splice_comes_back_as_the_rows_rank_0_sent() {
        let rows: Vec<u16> = (0..2 * OUT_HIDDEN).map(|i| i as u16).collect();
        let feats = Arc::new(Inkling2ImageFeatures::from_rows(rows.clone(), (1, 2), 9).unwrap());
        let s = Inkling2Splice { feats, src: 0, dst: 5, n: 2 };
        let w = SpliceWire::of(&s);
        let back = w.splice().unwrap();
        assert_eq!((back.dst, back.n, back.rows()), (5, 2, rows.as_slice()));
        let bad = SpliceWire { data: vec![0; 3], ..w };
        assert!(bad.splice().is_err());
    }
}
