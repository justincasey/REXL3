//! CUDA graphs of the Mini's decode windows: one captured graph per window shape, replayed with the step's new inputs.
//!
//! A window (`Inkling2LoopRank::window_candidates`: the 48 visits, the final norm, and with candidates the unembed and the top-k) is the
//! same list of launches every step; what changes between two steps of one shape is only what the kernels READ from device memory, and
//! `prepare` writes all of it before the replay: the token ids (`b.ids`), the rows' slots and positions and the plan built from them
//! (`Rows::upload_for`), the per-row conv descriptors (`b.desc`) and the block table (`ensure_pages`). The commits of the previous window
//! (`apply_pending`) stay outside the graph, as eager launches before it. The audit of what the captured region hands a launcher that is
//! NOT read from a device buffer:
//!
//! | host value | what it decides | in the key |
//! |---|---|---|
//! | `rows` | every launch's row count and grid, the plan's row block (`Shape::default_rb`) | key |
//! | row blocks of the plan | the attention grid's first dimension (a CTA past the plan's count returns at once) | key (exact) |
//! | global chunk bound | the attention grid's chunk dimension on a global visit (a CTA past a row's last chunk returns) | key, as a power-of-two bucket |
//! | `count` | the top-k's candidate count; `0`: no tail, the graph ends at the final norm (`window_logits`) | key |
//!
//! A bucket's grid is launched for more chunks than a row needs; the extra CTAs exit at their first line, so the bits are the eager
//! launch's (`Rows::set_bounds`: "a launch made for more gives the same bits"; pinned by `crates/model/tests/inkling2_loop_rank.rs`).
//! Everything else the region touches is constant for the rank's life (the layer shapes, the buffer addresses, the partial capacity: a
//! window of at most 128 rows is always the partial-merge mode).
//!
//! **Policy** (`window_graph::WindowGraphs`). The first step of a shape runs eagerly (it also warms the launchers' lazy one-time setup),
//! the second captures it and replays it, every later one replays. A capture that fails for a non-sticky reason (the runtime refusing a
//! call, a launcher's argument error) marks the shape eager for the rest of the process and the step runs eagerly, counted; a sticky
//! device error is a hard error by name. `REXL3_INKLING2_LOOP_GRAPHS=0` (also `off`, `false`, `no`) turns the graphs off: every window
//! runs eagerly, the same launches in the same order. `REXL3_INKLING2_LOOP_GRAPH_AT=0` captures a shape at its first sighting (tests).

use crate::error::ModelError;
use crate::window_graph::WindowGraphStats;
use gb_cuda::graph::is_capture_code;
use gb_cuda::inkling2_attn::CHUNK_GLOBAL;

/// The environment variable that switches the window graphs: `0` / `off` / `false` / `no` is off, anything else (and unset) is on.
pub const ENV: &str = "REXL3_INKLING2_LOOP_GRAPHS";

/// `REXL3_INKLING2_LOOP_GRAPH_AT=0` captures a window shape on its first sighting instead of its second.
pub const ENV_AT: &str = "REXL3_INKLING2_LOOP_GRAPH_AT";

/// `REXL3_INKLING2_LOOP_OVERLAP=0` (also `off`, `false`, `no`) runs the independent chains of a window one after another on the rank's stream (the
/// default runs them on side streams, forked and joined inside the window, captured into its graph): the same launches, the same bits.
pub const ENV_OVERLAP: &str = "REXL3_INKLING2_LOOP_OVERLAP";

/// `REXL3_INKLING2_LOOP_PRIORITY=0` (also `off`, `false`, `no`) gives the rank's streams the default priority instead of the device's greatest.
pub const ENV_PRIORITY: &str = "REXL3_INKLING2_LOOP_PRIORITY";

/// Whether the rank's streams take the device's greatest priority ([`ENV_PRIORITY`]).
pub fn priority_on() -> bool {
    !matches!(std::env::var(ENV_PRIORITY).as_deref(), Ok("0" | "off" | "false" | "no"))
}

/// `REXL3_INKLING2_LOOP_TIMING=1` logs, every [`TIMING_EVERY`] windows, where a window's wall time goes on the host: `prepare` (the uploads), the
/// enqueue of its launches (the eager launches, or the one graph launch) and the wait for the device with the download of the candidates.
pub const ENV_TIMING: &str = "REXL3_INKLING2_LOOP_TIMING";

/// Windows between two timing lines.
pub const TIMING_EVERY: u64 = 64;

/// The sums behind a timing line.
#[derive(Default)]
pub struct WindowTiming {
    windows: u64,
    prepare: std::time::Duration,
    enqueue: std::time::Duration,
    wait: std::time::Duration,
}

impl WindowTiming {
    /// Adds a window; every [`TIMING_EVERY`]th returns the line with the means of the last stretch (microseconds) and resets.
    pub fn record(
        &mut self,
        prepare: std::time::Duration,
        enqueue: std::time::Duration,
        wait: std::time::Duration,
        rows: usize,
        graph_nodes: usize,
        replays: u64,
    ) -> Option<String> {
        self.windows += 1;
        self.prepare += prepare;
        self.enqueue += enqueue;
        self.wait += wait;
        if self.windows < TIMING_EVERY {
            return None;
        }
        let n = self.windows as f64;
        let us = |d: std::time::Duration| d.as_secs_f64() * 1e6 / n;
        let line = format!(
            "rexl3 event=inkling2_loop_window_timing windows={} rows={rows} prepare_us={:.0} enqueue_us={:.0} wait_us={:.0} total_us={:.0} graph_nodes={graph_nodes} replays_total={replays}",
            self.windows,
            us(self.prepare),
            us(self.enqueue),
            us(self.wait),
            us(self.prepare + self.enqueue + self.wait),
        );
        *self = Self::default();
        Some(line)
    }
}

/// What identifies a captured window (see the module table).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LoopGraphKey {
    pub rows: usize,
    /// Row blocks of the plan (`Rows::bounds().0`).
    pub blocks: usize,
    /// The global chunk bound's bucket ([`chunk_bucket`]).
    pub chunks: usize,
    /// Candidates per row; `0`: the graph ends at the final norm.
    pub count: usize,
}

/// The chunks of global attention a graph is built for: the next power of two over what the rows need, at most the context's own chunk
/// count `cap`.
pub fn chunk_bucket(needed: usize, cap: usize) -> usize {
    needed.max(1).next_power_of_two().min(cap.max(needed.max(1)))
}

/// The most global chunks a position below `max_context` reaches.
pub fn chunk_cap(max_context: usize) -> usize {
    max_context.div_ceil(CHUNK_GLOBAL).max(1)
}

/// The engine's counters of a rank's graph cache.
pub fn counters_of(s: &WindowGraphStats) -> gb_engine::GraphCounters {
    gb_engine::GraphCounters {
        replays: s.replays,
        captures: s.captures,
        eager_windows: s.eager_windows,
        capture_failures: s.capture_failures,
        evictions: s.evictions,
        capture_ms: s.capture_ms,
        ..Default::default()
    }
}

/// Whether an error from the launches inside a capture is fatal to the process: a capture's own refusals (the 900-series and the argument
/// codes) only spoil the capture.
pub fn closure_is_fatal(e: &ModelError) -> bool {
    match e {
        ModelError::Cuda(c) if is_capture_code(c.0) => false,
        other => other.is_fatal(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_bucket_covers_what_the_rows_need_and_never_passes_the_context() {
        // 4K of context is 8 chunks; a position of 4,095 needs 8
        assert_eq!(chunk_bucket(1, 512), 1);
        assert_eq!(chunk_bucket(2, 512), 2);
        assert_eq!(chunk_bucket(3, 512), 4);
        assert_eq!(chunk_bucket(8, 512), 8);
        assert_eq!(chunk_bucket(9, 512), 16);
        for need in 1..=512 {
            let b = chunk_bucket(need, 512);
            assert!(b >= need && b <= 512, "need {need} bucket {b}");
        }
        // the context's own count is the ceiling (262,144 tokens = 512 chunks; 3 chunks of 1,536 tokens stay 3)
        assert_eq!(chunk_cap(262_144), 512);
        assert_eq!(chunk_cap(1_536), 3);
        assert_eq!(chunk_bucket(3, chunk_cap(1_536)), 3);
        assert_eq!(chunk_bucket(2, chunk_cap(1_536)), 2);
        assert_eq!(chunk_cap(1), 1);
    }

    #[test]
    fn a_timing_line_comes_every_sixty_four_windows_with_the_means() {
        use std::time::Duration as D;
        let mut t = WindowTiming::default();
        for i in 1..TIMING_EVERY {
            assert!(t.record(D::from_micros(10), D::from_micros(100), D::from_micros(200), 1, 3000, i).is_none());
        }
        let line = t.record(D::from_micros(10), D::from_micros(100), D::from_micros(200), 1, 3000, 64).expect("the 64th window reports");
        assert!(line.contains("windows=64") && line.contains("prepare_us=10") && line.contains("enqueue_us=100"), "{line}");
        assert!(line.contains("wait_us=200") && line.contains("total_us=310") && line.contains("graph_nodes=3000"), "{line}");
        assert!(t.record(D::ZERO, D::ZERO, D::ZERO, 1, 0, 0).is_none(), "the sums restart");
    }

    #[test]
    fn the_counters_carry_every_cache_statistic() {
        let s = WindowGraphStats {
            replays: 9,
            captures: 2,
            eager_windows: 3,
            capture_failures: 1,
            evictions: 4,
            capture_ms: 12.5,
            last_failure: Some("x".into()),
        };
        let c = counters_of(&s);
        assert_eq!((c.replays, c.captures, c.eager_windows, c.capture_failures, c.evictions), (9, 2, 3, 1, 4));
        assert_eq!(c.capture_ms, 12.5);
        assert_eq!((c.draft_replays, c.draft_captures, c.draft_eager), (0, 0, 0));
    }

    #[test]
    fn only_a_sticky_closure_error_is_fatal() {
        use gb_cuda::CudaError;
        assert!(!closure_is_fatal(&ModelError::Cuda(CudaError(901))), "a capture refusal spoils the capture only");
        assert!(!closure_is_fatal(&ModelError::Request("bad".into())));
        assert!(closure_is_fatal(&ModelError::StateLost("gone".into())));
    }
}
