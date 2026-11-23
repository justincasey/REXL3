## New features and improvements

- Inkling 2 Mini (`inkling2_loop`): a round now chooses, per stream, between the block drafter's draft and a copy of the stream's own text (the
  continuation of the longest earlier match of its last tokens, 16 or more), by the expected committed tokens per millisecond of the whole round
  (`Engine::with_copy_hybrid`, `gb_sched::plan_round_free`). A copy draft is made on the host and costs the draft round nothing, so a round in
  which every stream copies skips the block drafter's proposal. The copy's acceptance is learnt by sampling mode and match length (a stream's own
  copies, and the copy drafts the block drafter's rounds test for free). Every draft is still verified against the target's own samples: replies
  are the same bytes. On by default; `REXL3_INKLING2_LOOP_SPEC_COPY=off` runs the block drafter alone, `REXL3_INKLING2_LOOP_SPEC_COPY_MATCH`
  sets the shortest match (16). `/metrics` gains `rexl3_spec_copy_*` (rounds and per-position counters of the copy rounds).
