## Bug fixes
- An explicit `--prefix-cache-mib N` on the Inkling 2 Mini was subtracted from the memory twice in the plan's prediction and the floor check, so a valid
  plan (for example 12 GiB of cache at four 1,048,576-token lanes with the drafter) was refused and the capacity line's
  `predicted_ready_available_gib` read low by the cache size. A fixed cache is now taken out only once. The floor check could never fire for any other
  cache request (the planner already refuses a box that cannot hold the floor, the reserve and the pool), so it is removed.
- The server turned `--spec auto` into `none` for the Inkling 2 Mini whether it was the default or given, so the engine's `auto` (the block drafter with the
  copy drafter as fallback) could not be reached. The family's default drafter is now the block drafter (`dspark`) when `--spec` is not given;
  an explicit `--spec auto|copy|dspark|none` and `--no-drafts` reach the engine as given.
- The Inkling 2 Mini checks its pack and its settings before it reads a byte of the 14 GiB: the target's geometry and every constant the kernels hard-code
  (heads, KV heads, head width, the relative bias, hidden width, experts, the log scaling, the clips, the softcaps, the vocabulary, the route scale, the
  end-of-sampling id) are refused by name with both values when they differ (a pack with 32 query heads used to boot on 24-head kernels); the drafter's and
  the tower's geometry are checked then too; the spec environment knobs are validated there (`REXL3_INKLING2_LOOP_SPEC_LEARN` no longer reads garbage as
  on) and `--draft DIR` is refused by name. A loader that holds more bytes than the plan priced is a boot error instead of a warning, and the plan prices the
  unembed's 201,088 columns and the top-k partials the rank allocates.
- A pack without the tower's tensors is refused by name with the true reason: the loader binds `model.visual.*` whether or not images are served, so
  the old advice to pass `--no-vision` led to a second refusal.
