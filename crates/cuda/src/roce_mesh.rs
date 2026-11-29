//! REXL3's RoCE mesh sum: the pair transport's idea (`crate::roce`: one-shot RDMA writes into the peers' pinned regions, signalled from inside
//! the kernel, a proxy thread posting the work requests) for a group of R ranks (the four DGX Sparks), decode-sized messages only. One
//! collective is ONE kernel (`csrc/roce_mesh.cu`): stage this rank's operand into its slot (f32, or the bf16 high halves of values that are exactly
//! bf16), publish, wait for every peer's flags, write the f32 sum of the R operands in rank order over the operand. It replaces NCCL's one-shot
//! (`NcclComm::oneshot_sum_f32` / `oneshot_sum_bf16_valued`: a pack kernel, six send/recv operations and a sum kernel) for messages the region holds.
//!
//! Setup, on every rank in the same order: [`RoceMesh::new`] (allocates and zeroes the region, opens the rails and a queue pair per peer and rail),
//! exchange every rank's [`RoceMesh::blob`] (e.g. through [`gather_blobs`], which uses an NCCL one-shot), [`RoceMesh::connect`] with all the blobs
//! in rank order, a barrier, [`RoceMesh::start`]. Every collective must be issued in the same order, with the same count and wire form, on every
//! rank, and from ONE stream at a time (the rule NCCL's one-shot staging has too).
//!
//! Exactness: the sum is `add.rn.f32` (no flush-to-zero, no fma) in rank order over the operands' f32 values, the expression of
//! `tp_oneshot.cu`; a bf16 half is shifted back into the high half of an f32. The results are bit-identical to NCCL's one-shot of the same operands
//! (`crates/cuda/tests/nccl_oneshot_quad.rs` checks it on four nodes).

use crate::roce::{RoceConfig, ERR_ABORTED, ERR_BAD_ARGUMENT, ERR_UNAVAILABLE};
use crate::rt::{Block, CudaError, DevBuf, Stream};
use core::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

pub const MESH_VERSION: u32 = 1;
pub const MESH_MAX_RANKS: usize = 8;
const HEADER_BYTES: usize = 4096;
const SLOTS_OFF: usize = 16384;
pub const BLOB_BYTES: usize = 1024;
const H_ABORT: usize = 64;
const H_ERROR: usize = 128;
const H_PROXY: usize = 1024;
const C_WORDS: usize = 16;

/// `GbMeshDev` of `roce_mesh.cu`: passed by value to the kernels.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GbMeshDev {
    pub region: usize,
    pub ctl: usize,
    pub gen_hi: u64,
    pub timeout_ns: u64,
    pub cap: u64,
    pub rails: u32,
    pub rank: u32,
    pub ranks: u32,
    pub stripe_min: u32,
}

#[repr(C)]
struct GbMeshOpen {
    region: *mut c_void,
    region_bytes: u64,
    layout_hash: u64,
    hcas: *const core::ffi::c_char,
    gid_index: i32,
    tclass: i32,
    sq_depth: i32,
    rank: i32,
    ranks: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct GbMeshError {
    code: u32,
    seq: u32,
    detail: u32,
    spare: u32,
}

/// What the proxy thread has done.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GbMeshProxyStat {
    pub descs: u64,
    pub wrs: u64,
    pub completions: u64,
    pub max_sq: u64,
    pub running: u32,
    pub cpu: u32,
}

#[cfg(not(gb_no_cuda))]
mod ffi {
    use super::*;
    extern "C" {
        pub fn gb_mesh_available(err: *mut core::ffi::c_char, errlen: i32) -> i32;
        pub fn gb_mesh_open(o: *const GbMeshOpen, out: *mut *mut c_void, err: *mut core::ffi::c_char, errlen: i32) -> i32;
        pub fn gb_mesh_blob(c: *mut c_void, blob: *mut c_void, len: i32) -> i32;
        pub fn gb_mesh_connect(
            c: *mut c_void,
            blobs: *const c_void,
            blob_len: i32,
            n: i32,
            generation: *mut u64,
            err: *mut core::ffi::c_char,
            errlen: i32,
        ) -> i32;
        pub fn gb_mesh_start(c: *mut c_void, cpu: i32, err: *mut core::ffi::c_char, errlen: i32) -> i32;
        pub fn gb_mesh_isolate(c: *mut c_void, err: *mut core::ffi::c_char, errlen: i32) -> i32;
        pub fn gb_mesh_stop(c: *mut c_void);
        pub fn gb_mesh_close(c: *mut c_void);
        pub fn gb_mesh_rails(c: *const c_void) -> i32;
        pub fn gb_mesh_sum(
            dev: *const c_void,
            io: *mut c_void,
            count: u32,
            wire_bf16: i32,
            check: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_mesh_abi(out: *mut u64, n: i32) -> i32;
    }
}

fn text(buf: &[u8]) -> String {
    let n = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..n]).into_owned()
}

/// Whether this build and host can run the transport (`Err` says why not).
pub fn available() -> Result<(), String> {
    #[cfg(not(gb_no_cuda))]
    {
        let mut e = [0u8; 256];
        // SAFETY: e is writable for its length
        let rc = unsafe { ffi::gb_mesh_available(e.as_mut_ptr() as *mut _, e.len() as i32) };
        if rc == 0 {
            Ok(())
        } else {
            Err(text(&e))
        }
    }
    #[cfg(gb_no_cuda)]
    Err("no CUDA in this build".into())
}

/// The C side's `sizeof` of the mirrored records: Dev, Open, Error, ProxyStat, Blob, Desc.
pub fn c_abi() -> Vec<u64> {
    #[cfg(not(gb_no_cuda))]
    {
        let mut v = vec![0u64; 16];
        // SAFETY: v holds 16 entries
        let n = unsafe { ffi::gb_mesh_abi(v.as_mut_ptr(), v.len() as i32) };
        v.truncate(n.max(0) as usize);
        v
    }
    #[cfg(gb_no_cuda)]
    Vec::new()
}

/// FNV-1a of what every rank must agree on: ranks and slot size (the offsets follow from them).
fn layout_hash(ranks: usize, cap: usize) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for w in [MESH_VERSION as u64, ranks as u64, cap as u64, SLOTS_OFF as u64] {
        for b in w.to_le_bytes() {
            h = (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// Bytes of the registered region of a mesh of `ranks` with slots of `cap` bytes.
pub fn region_bytes(ranks: usize, cap: usize) -> usize {
    SLOTS_OFF + 2 * ranks * cap
}

pub struct RoceMesh {
    rank: usize,
    ranks: usize,
    cfg: RoceConfig,
    cap: usize,
    region: Arc<Block>,
    _ctl: DevBuf,
    dev: GbMeshDev,
    ctx: *mut c_void,
    connected: bool,
    started: AtomicBool,
    aborted: AtomicBool,
    isolated: AtomicUsize,
}

// The shim context is used only through calls the shim makes thread-safe (the proxy thread is the only one that posts); the region and the
// control words are addresses.
unsafe impl Send for RoceMesh {}
unsafe impl Sync for RoceMesh {}

impl RoceMesh {
    /// Rank `rank` of `ranks` (2 to [`MESH_MAX_RANKS`]) with slots of `cap` bytes (the largest wire message; a multiple of 4,096).
    /// Allocates and zeroes the region (`cudaHostAlloc`) and opens the rails; call it before any graph capture.
    pub fn new(rank: usize, ranks: usize, cfg: &RoceConfig, cap: usize) -> Result<RoceMesh, String> {
        if !(2..=MESH_MAX_RANKS).contains(&ranks) || rank >= ranks {
            return Err(format!("rank {rank} of {ranks}: the mesh takes 2 to {MESH_MAX_RANKS} ranks"));
        }
        if cap == 0 || cap % 4096 != 0 {
            return Err(format!("slot size {cap}: a multiple of 4096"));
        }
        cfg.validate()?;
        available()?;
        let bytes = region_bytes(ranks, cap);
        let region = Arc::new(Block::alloc_mapped_host(bytes).map_err(|e| format!("cudaHostAlloc({bytes}): {e}"))?);
        let host = region.host_base().ok_or("the region has no host address")?;
        // SAFETY: the region is `bytes` of host memory just allocated
        unsafe { core::ptr::write_bytes(host as *mut u8, 0, bytes) };
        let ctl = DevBuf::zeroed(C_WORDS * 4).map_err(|e| format!("control words: {e}"))?;
        let hcas = std::ffi::CString::new(cfg.hcas.clone()).map_err(|_| "HCA list holds a NUL")?;
        let open = GbMeshOpen {
            region: host,
            region_bytes: bytes as u64,
            layout_hash: layout_hash(ranks, cap),
            hcas: hcas.as_ptr(),
            gid_index: cfg.gid_index.unwrap_or(-1),
            tclass: cfg.tclass,
            sq_depth: cfg.sq_depth,
            rank: rank as i32,
            ranks: ranks as i32,
        };
        #[cfg_attr(gb_no_cuda, allow(unused_mut))]
        let mut ctx: *mut c_void = core::ptr::null_mut();
        #[cfg(not(gb_no_cuda))]
        {
            let mut e = [0u8; 512];
            // SAFETY: `open` and its strings outlive the call; ctx and e are writable
            let rc = unsafe { ffi::gb_mesh_open(&open, &mut ctx, e.as_mut_ptr() as *mut _, e.len() as i32) };
            if rc != 0 {
                return Err(format!("rank {rank}: {}", text(&e)));
            }
        }
        #[cfg(gb_no_cuda)]
        let _ = &open;
        #[cfg(not(gb_no_cuda))]
        // SAFETY: ctx is the live context just opened
        let rails = unsafe { ffi::gb_mesh_rails(ctx) } as u32;
        #[cfg(gb_no_cuda)]
        let rails = 0u32;
        let dev = GbMeshDev {
            region: region.ptr_at(0) as usize,
            ctl: ctl.ptr() as usize,
            gen_hi: 0,
            timeout_ns: cfg.timeout_ms * 1_000_000,
            cap: cap as u64,
            rails,
            rank: rank as u32,
            ranks: ranks as u32,
            stripe_min: cfg.stripe_min as u32,
        };
        Ok(RoceMesh {
            rank,
            ranks,
            cfg: cfg.clone(),
            cap,
            region,
            _ctl: ctl,
            dev,
            ctx,
            connected: false,
            started: AtomicBool::new(false),
            aborted: AtomicBool::new(false),
            isolated: AtomicUsize::new(0),
        })
    }

    pub fn rank(&self) -> usize {
        self.rank
    }

    pub fn ranks(&self) -> usize {
        self.ranks
    }

    pub fn rails(&self) -> usize {
        self.dev.rails as usize
    }

    /// The largest message, in wire bytes, a collective carries.
    pub fn cap_bytes(&self) -> usize {
        self.cap
    }

    pub fn config(&self) -> &RoceConfig {
        &self.cfg
    }

    /// What the other ranks need to connect to this one.
    pub fn blob(&self) -> Vec<u8> {
        #[cfg_attr(gb_no_cuda, allow(unused_mut))]
        let mut b = vec![0u8; BLOB_BYTES];
        #[cfg(not(gb_no_cuda))]
        // SAFETY: b holds BLOB_BYTES; the context is live
        unsafe {
            ffi::gb_mesh_blob(self.ctx, b.as_mut_ptr() as *mut c_void, b.len() as i32);
        }
        b
    }

    /// Connect the queue pairs to every other rank's blob. `blobs[r]` is rank r's (this rank's own is read for its nonce). Every rank must have
    /// connected before any rank [`start`](Self::start)s.
    pub fn connect(&mut self, blobs: &[Vec<u8>]) -> Result<(), String> {
        if self.connected {
            return Err("already connected".into());
        }
        if blobs.len() != self.ranks || blobs.iter().any(|b| b.len() != BLOB_BYTES) {
            return Err(format!("connect needs {} blobs of {BLOB_BYTES} bytes", self.ranks));
        }
        #[cfg(not(gb_no_cuda))]
        {
            let flat: Vec<u8> = blobs.iter().flatten().copied().collect();
            let mut e = [0u8; 512];
            let mut gen = 0u64;
            // SAFETY: flat is readable for its length; gen and e are writable
            let rc = unsafe {
                ffi::gb_mesh_connect(
                    self.ctx,
                    flat.as_ptr() as *const c_void,
                    BLOB_BYTES as i32,
                    self.ranks as i32,
                    &mut gen,
                    e.as_mut_ptr() as *mut _,
                    e.len() as i32,
                )
            };
            if rc != 0 {
                return Err(format!("rank {}: {}", self.rank, text(&e)));
            }
            self.dev.gen_hi = gen << 32;
            self.connected = true;
            Ok(())
        }
        #[cfg(gb_no_cuda)]
        {
            Err("no CUDA in this build".into())
        }
    }

    /// Start the proxy thread (pinned to `config().proxy_cpu`, its core taken from the process's other threads when `isolate_proxy`).
    pub fn start(&self) -> Result<(), String> {
        if !self.connected {
            return Err("start before connect".into());
        }
        if self.started.swap(true, Ordering::AcqRel) {
            return Ok(());
        }
        #[cfg(not(gb_no_cuda))]
        {
            let mut e = [0u8; 256];
            let cpu = self.cfg.proxy_cpu.map_or(-1, |c| c as i32);
            // SAFETY: the context is live; e is writable
            let rc = unsafe { ffi::gb_mesh_start(self.ctx, cpu, e.as_mut_ptr() as *mut _, e.len() as i32) };
            if rc != 0 {
                return Err(text(&e));
            }
            if self.cfg.isolate_proxy && cpu >= 0 {
                // SAFETY: as above
                let n = unsafe { ffi::gb_mesh_isolate(self.ctx, e.as_mut_ptr() as *mut _, e.len() as i32) };
                if n < 0 {
                    return Err(text(&e));
                }
                self.isolated.store(n as usize, Ordering::Release);
            }
        }
        Ok(())
    }

    pub fn isolated_threads(&self) -> usize {
        self.isolated.load(Ordering::Acquire)
    }

    fn header<T: Copy>(&self, off: usize) -> T {
        let host = self.region.host_base().expect("host region");
        debug_assert!(off + core::mem::size_of::<T>() <= HEADER_BYTES);
        // SAFETY: the header page is inside the region; a racy read of words the GPU or the proxy writes is what the poll wants
        unsafe { core::ptr::read_volatile((host as *const u8).add(off) as *const T) }
    }

    /// The first error the GPU or the proxy recorded, as text, or `None` while healthy. Never blocks.
    pub fn async_error(&self) -> Option<String> {
        let e: GbMeshError = self.header(H_ERROR);
        let what = match e.code {
            0 => return None,
            1 => "a wait timed out (a peer did not deliver)",
            2 => "aborted",
            3 => "a send completed with an error (a peer or the link is gone)",
            4 => "ibv_post_send failed",
            5 => "the proxy refused a descriptor",
            6 => "the send queue did not drain",
            _ => "unknown",
        };
        Some(format!("roce mesh rank {}: {what} (code {}, seq {}, detail {})", self.rank, e.code, e.seq, e.detail))
    }

    pub fn proxy_stats(&self) -> GbMeshProxyStat {
        self.header(H_PROXY)
    }

    /// Give up: raise the abort word (every spinning kernel of this rank returns within 256 polls, skipping its result). From any thread;
    /// idempotent. The transport is unusable afterwards.
    pub fn abort(&self) {
        if self.aborted.swap(true, Ordering::AcqRel) {
            return;
        }
        let host = self.region.host_base().expect("host region");
        // SAFETY: the abort word is inside the header page
        unsafe {
            let w = (host as *mut u8).add(H_ABORT) as *mut u32;
            core::sync::atomic::AtomicU32::from_ptr(w).store(1, Ordering::Release);
        }
    }

    pub fn is_aborted(&self) -> bool {
        self.aborted.load(Ordering::Acquire) || self.header::<u32>(H_ABORT) != 0
    }

    /// The f32 sum, in rank order, of `count` f32 of `buf` from byte `off_bytes` (16-byte aligned) across the ranks, in place, queued on `st`:
    /// the same bits as `NcclComm::oneshot_sum_f32`. The message is `4 * count` bytes, at most [`cap_bytes`](Self::cap_bytes).
    pub fn sum_f32(&self, buf: &mut DevBuf, off_bytes: usize, count: usize, st: &Stream) -> Result<(), CudaError> {
        self.sum(buf, off_bytes, count, false, false, st)
    }

    /// [`sum_f32`](Self::sum_f32) for a range whose every f32 is exactly a bf16 (low 16 bits zero: a rank's layer partial): the message is the
    /// bf16 halves, `2 * count` bytes, and the result is bit-identical to the f32 sum. `check` traps on a value that is not bf16-valued (a lab guard).
    pub fn sum_bf16_valued(
        &self,
        buf: &mut DevBuf,
        off_bytes: usize,
        count: usize,
        check: bool,
        st: &Stream,
    ) -> Result<(), CudaError> {
        self.sum(buf, off_bytes, count, true, check, st)
    }

    fn sum(
        &self,
        buf: &mut DevBuf,
        off_bytes: usize,
        count: usize,
        bf16: bool,
        check: bool,
        st: &Stream,
    ) -> Result<(), CudaError> {
        let wire = count.checked_mul(if bf16 { 2 } else { 4 });
        let end = count.checked_mul(4).and_then(|b| b.checked_add(off_bytes));
        if count == 0
            || off_bytes % 16 != 0
            || count > u32::MAX as usize
            || wire.is_none_or(|w| w > self.cap)
            || end.is_none_or(|e| e > buf.bytes())
        {
            eprintln!(
                "roce mesh: a sum of {count} f32 at byte offset {off_bytes} (wire {} bytes, slot {}) does not fit a {}-byte buffer",
                wire.unwrap_or(usize::MAX),
                self.cap,
                buf.bytes()
            );
            return Err(CudaError(ERR_BAD_ARGUMENT));
        }
        if !self.connected || !self.started.load(Ordering::Acquire) {
            return Err(CudaError(ERR_UNAVAILABLE));
        }
        if self.is_aborted() {
            return Err(CudaError(ERR_ABORTED));
        }
        #[cfg(not(gb_no_cuda))]
        {
            // SAFETY: the range is `count` f32 inside `buf` (checked above); `dev` outlives the call (the kernel takes it by value at launch)
            CudaError::check(unsafe {
                ffi::gb_mesh_sum(
                    &self.dev as *const GbMeshDev as *const c_void,
                    buf.ptr_at(off_bytes),
                    count as u32,
                    bf16 as i32,
                    check as i32,
                    st.raw(),
                )
            })
        }
        #[cfg(gb_no_cuda)]
        {
            let _ = (st, check);
            Err(CudaError(-1))
        }
    }
}

impl Drop for RoceMesh {
    fn drop(&mut self) {
        #[cfg(not(gb_no_cuda))]
        // SAFETY: the context is live until here; stop joins the proxy before close frees the QPs; the region outlives both
        unsafe {
            if !self.ctx.is_null() {
                ffi::gb_mesh_stop(self.ctx);
                ffi::gb_mesh_close(self.ctx);
                self.ctx = core::ptr::null_mut();
            }
        }
    }
}

/// All-gather of one blob a rank over an NCCL group (every rank calls it at the same point, after the group's one-shot staging is reserved):
/// each byte travels as an f32 holding its value in a buffer of disjoint support (-0.0 elsewhere), so the one-shot's rank-order sum is a copy
/// of the owner's element. Returns the blobs in rank order.
pub fn gather_blobs(comm: &crate::nccl::NcclComm, blob: &[u8], st: &Stream) -> Result<Vec<Vec<u8>>, CudaError> {
    let n = blob.len();
    let ranks = comm.ranks();
    let mut host = vec![-0.0f32; ranks * n];
    for (i, &b) in blob.iter().enumerate() {
        host[comm.rank() * n + i] = b as f32;
    }
    let mut buf = DevBuf::zeroed(ranks * n * 4)?;
    buf.upload(&host)?;
    comm.oneshot_sum_f32(&mut buf, 0, ranks * n, st)?;
    st.sync()?;
    let got: Vec<f32> = buf.to_vec()?;
    Ok((0..ranks).map(|r| got[r * n..(r + 1) * n].iter().map(|&x| x as u8).collect()).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_records_match_the_c_layout() {
        let c = c_abi();
        if c.is_empty() {
            eprintln!("not run: no CUDA in this build");
            return;
        }
        assert_eq!(c[0], core::mem::size_of::<GbMeshDev>() as u64, "GbMeshDev");
        assert_eq!(c[1], core::mem::size_of::<GbMeshOpen>() as u64, "GbMeshOpen");
        assert_eq!(c[2], core::mem::size_of::<GbMeshError>() as u64, "GbMeshError");
        assert_eq!(c[3], core::mem::size_of::<GbMeshProxyStat>() as u64, "GbMeshProxyStat");
        assert_eq!(c[4], BLOB_BYTES as u64, "GbMeshBlob");
        assert_eq!(c[5], 64, "GbMeshDesc");
    }

    #[test]
    fn the_layout_is_a_function_of_ranks_and_slot() {
        assert_eq!(region_bytes(4, 1 << 20), 16384 + 8 * (1 << 20));
        assert_ne!(layout_hash(4, 1 << 20), layout_hash(3, 1 << 20));
        assert_ne!(layout_hash(4, 1 << 20), layout_hash(4, 2 << 20));
        assert_eq!(layout_hash(4, 1 << 20), layout_hash(4, 1 << 20));
    }
}
