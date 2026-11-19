#![cfg(not(gb_no_cuda))]
//! A kernel launched with the programmatic-dependent-launch attribute after a `cudaStreamWaitEvent` or a memcpy does not start before them:
//! `griddepcontrol.wait` covers the previous KERNEL of the stream, so the engine's lane-mode prefill (a PDL conv right after the wait for a comm
//! stream's all-reduce) relies on the wait and the copy still gating the launch. Each iteration a producer spins 100 us and stores a fresh value;
//! the PDL reader must see it. A control without the wait must read the old value, which shows the test could see a violation.
#![allow(clippy::needless_range_loop)]
use core::ffi::c_void;
use gb_cuda::rt::Event;
use gb_cuda::{device_available, DevBuf, Stream};

extern "C" {
    fn gb_pdl_probe_store(x: *mut c_void, cycles: i64, v: i32, stream: *mut c_void) -> i32;
    fn gb_pdl_probe_noop(stream: *mut c_void, pdl: i32) -> i32;
    fn gb_pdl_probe_read(x: *const c_void, y: *mut c_void, stream: *mut c_void, pdl: i32) -> i32;
}

macro_rules! gpu {
    () => {
        if !device_available() {
            eprintln!("no GPU: not run");
            return;
        }
    };
}

const CYCLES: i64 = 220_000; // 100 us at 2.2 GHz

fn value(buf: &DevBuf) -> i32 {
    buf.to_vec::<i32>().unwrap()[0]
}

/// stale reads over `n` iterations of: [store v after a spin on sa, event] sb: [PDL noop] [wait the event unless `skip_wait`] [PDL read]
fn event_case(n: usize, pdl: i32, skip_wait: bool) -> usize {
    let (sa, sb) = (Stream::new_nonblocking().unwrap(), Stream::new_nonblocking().unwrap());
    let ev = Event::new().unwrap();
    let x = DevBuf::zeroed(64).unwrap();
    let y = DevBuf::zeroed(64).unwrap();
    let mut stale = 0;
    for i in 0..n {
        let v = i as i32 + 1;
        unsafe {
            assert_eq!(gb_pdl_probe_store(x.ptr(), CYCLES, v, sa.raw()), 0);
            ev.record(&sa).unwrap();
            assert_eq!(gb_pdl_probe_noop(sb.raw(), pdl), 0);
            if !skip_wait {
                gb_cuda::graph::wait(&sb, &ev).unwrap();
            }
            assert_eq!(gb_pdl_probe_read(x.ptr(), y.ptr(), sb.raw(), pdl), 0);
        }
        sa.sync().unwrap();
        sb.sync().unwrap();
        if value(&y) != v {
            stale += 1;
        }
    }
    stale
}

/// stale reads over `n` iterations of: [spin kernel] [copy v into x] [PDL read] on one stream (the copy takes a few microseconds after the spin)
fn copy_case(n: usize, pdl: i32) -> usize {
    let s = Stream::new_nonblocking().unwrap();
    let x = DevBuf::zeroed(64).unwrap();
    let scratch = DevBuf::zeroed(64).unwrap();
    let y = DevBuf::zeroed(64).unwrap();
    let mut stale = 0;
    for i in 0..n {
        let v = [i as i32 + 1; 16];
        unsafe {
            assert_eq!(gb_pdl_probe_store(scratch.ptr(), CYCLES, 7, s.raw()), 0);
            s.memcpy_h2d_async(x.ptr(), v.as_ptr() as *const u8, 64).unwrap();
            assert_eq!(gb_pdl_probe_read(x.ptr(), y.ptr(), s.raw(), pdl), 0);
        }
        s.sync().unwrap();
        if value(&y) != v[0] {
            stale += 1;
        }
    }
    stale
}

#[test]
fn a_pdl_launch_after_an_event_wait_or_a_copy_still_waits_for_them() {
    gpu!();
    let n = 2000;
    let control = event_case(200, 1, true);
    assert!(
        control > 150,
        "the control (no wait) read the fresh value {} times of 200: the probe cannot see a violation",
        200 - control
    );
    for pdl in [0, 1] {
        assert_eq!(event_case(n, pdl, false), 0, "pdl {pdl}: a kernel read before the event it waits for (stream wait)");
        assert_eq!(copy_case(n, pdl), 0, "pdl {pdl}: a kernel read before the copy in front of it landed");
    }
    eprintln!("pdl_order: {n} iterations each: event wait and copy honored with and without the PDL attribute; the control read stale {control} of 200");
}
