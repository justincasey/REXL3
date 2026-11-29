//! The memory of a boot, stage by stage: `event=mem_stage` after each allocation step of the engine's boot, with the device's free
//! memory (`cudaMemGetInfo`), MemAvailable and the change since the previous stage. The plan's fixed items ([`super::memory`]) are
//! priced from these figures (recipe record `memory-plan`), and a plan that drifts from the machine shows up here first.

use crate::hostmem::MemInfo;
use std::sync::Mutex;

/// The device-free figure of the previous stage (`None` before the first).
static LAST: Mutex<Option<u64>> = Mutex::new(None);

/// One stage: the device's free bytes now, what the stage took since the previous one (negative when memory came back) and the host's
/// MemAvailable. Never fails a boot: a device that cannot be asked prints nothing.
pub fn stage(name: &str) {
    let Ok((free, _total)) = gb_cuda::rt::mem_info() else { return };
    let free = free as u64;
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let delta = last.map_or(0, |l| l as i64 - free as i64);
    *last = Some(free);
    let avail = MemInfo::read().map_or(0, |h| h.available);
    eprintln!(
        "rexl3 event=mem_stage stage={name} cuda_free_mib={} took_mib={:.1} mem_available_mib={}",
        free >> 20,
        delta as f64 / 1048576.0,
        avail >> 20
    );
}
