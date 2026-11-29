## Bug fixes

- `Inkling2LoopRank::flush` also releases the drafter's staging buffers: they were released only by a proposal's sync, so a stream that never
  proposed (a prose stream whose learnt budget is 0 drafts, or `draft:false`) left a few host buffers a window queued for ever.
- `set_overlap` drains the stream and forgets the captured graphs when the setting changes: a graph holds the structure it was captured with.
- Commits of a window that cannot be applied are `ModelError::StateLost` (fatal), not a retryable error of whichever request called next: the
  slots' state is behind their lengths and nothing is left to retry.
- The boot refuses by layer and widths an expert band the softcapped prefill kernel has no instantiation for, instead of failing the first prefill
  chunk with a bare invalid-value error.
- Test hooks of the overlap (`Mutant::SlowLane`, `FailAfterFork`, `InvalidateBefore`, `inject_commit_failure`): slow-side mutants for the K, V and
  MoE band lane joins, a capture that fails after the fork, a capture invalidated inside the prologue or top-k wrapper.
