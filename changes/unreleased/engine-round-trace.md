## New features and improvements

- Added `REXL3_ROUND_TRACE=1`, a lab switch that prints one `event=round_trace` line per drafted decode round with the host-clock offset of
  each phase (the plan, the drafter's commit, the proposal, the window's upload, launch and read-back, the acceptance) and the host time
  between two rounds. Off, a mark is one relaxed atomic load; no launch, copy or token changes.
