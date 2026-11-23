// SPDX-License-Identifier: Apache-2.0
//! A lab-only timeline of a decode round: `REXL3_ROUND_TRACE=1` makes the engine thread print one line per round with the host-clock
//! offset (microseconds from the round's start) of each mark the engine and the backend placed in it. Off (the default) a mark is one
//! relaxed atomic load. Nothing here changes a launch, a copy or a token.
//!
//! A line: `rexl3 event=round_trace gap_us=G streams=S rows=R tag=us ...`, `gap_us` the host time between the end of the previous round
//! and the start of this one (the server's loop, the streaming of the previous round's tokens, a prefill slice).

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::time::Instant;

/// The environment switch, read once.
pub const ENV: &str = "REXL3_ROUND_TRACE";

static STATE: AtomicU8 = AtomicU8::new(0); // 0 unread, 1 off, 2 on
static ON: AtomicBool = AtomicBool::new(false);

struct Trace {
    t0: Instant,
    last_end: Option<Instant>,
    marks: Vec<(&'static str, u64)>,
}

thread_local! {
    static TRACE: RefCell<Option<Trace>> = const { RefCell::new(None) };
}

/// Whether the trace is on (the environment is read on the first call).
#[inline]
pub fn enabled() -> bool {
    match STATE.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = std::env::var(ENV).is_ok_and(|v| !v.is_empty() && v != "0");
            ON.store(on, Ordering::Relaxed);
            STATE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
            on
        }
    }
}

/// Starts a round's line (the engine, at the top of `decode_round`).
pub fn begin() {
    if !enabled() {
        return;
    }
    TRACE.with(|t| {
        let now = Instant::now();
        let mut t = t.borrow_mut();
        let last_end = t.as_ref().and_then(|x| x.last_end);
        *t = Some(Trace { t0: now, last_end, marks: Vec::with_capacity(32) });
    });
}

/// A mark at the current host time, in the round `begin` opened.
#[inline]
pub fn mark(tag: &'static str) {
    if !enabled() {
        return;
    }
    TRACE.with(|t| {
        if let Some(t) = t.borrow_mut().as_mut() {
            let us = t.t0.elapsed().as_nanos() as u64 / 1000;
            t.marks.push((tag, us));
        }
    });
}

/// Prints the round's line and remembers its end (the engine, when the round has accounted its sequences).
pub fn end(streams: usize, rows: usize) {
    if !enabled() {
        return;
    }
    TRACE.with(|t| {
        let mut t = t.borrow_mut();
        let Some(x) = t.as_mut() else { return };
        let now = Instant::now();
        let gap = x.last_end.map_or(0, |e| x.t0.saturating_duration_since(e).as_micros());
        let mut line = format!("rexl3 event=round_trace gap_us={gap} streams={streams} rows={rows}");
        for (tag, us) in &x.marks {
            line.push_str(&format!(" {tag}={us}"));
        }
        line.push_str(&format!(" end={}", now.duration_since(x.t0).as_micros()));
        eprintln!("{line}");
        x.last_end = Some(now);
    });
}
