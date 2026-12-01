## New features and improvements

- The Inkling 2 Mini's trained DFlash2 draft now runs with the prefix cache. A snapshot carries the draft's context window beside the
  target's rings and conv state: the K and V rows of the 2,048 positions before the cut (`Draft::save_window`), in per-layer
  `[snapshots][2048][kv_heads x head_dim]` bf16 buffers, and the per-slot context length is restored from the snapshot's `len`. The
  window is priced in `memory::snapshot_bytes` (41,943,040 B a snapshot, beside the pack drafter's 8,458,752 B when both are attached)
  and the rank's `enable_snapshots` compares its allocation against the plan as before; the prefix namespace names the DFlash2 layout,
  so a snapshot of one drafter set is never read by another. A snapshot is not taken while an attached drafter's context is not at the
  snapshot's length (a refused slot), so the rank never restores a stale ring; a restore into a rank whose draft holds no snapshot state
  leaves that slot drafting nothing from it until its next sequence. The boot refusal of `--spec dflash2` with a prefix cache is removed.
- `a_dflash2_snapshot_restores_the_context_window` (needs `REXL3_INKLING2_LOOP_DRAFT_DIR`): a 3,000-token prefill's snapshot, whose
  window wraps the draft's 2,560-row ring, restores the window bit for bit into another slot, and the restored slot's proposals equal
  the original's.
