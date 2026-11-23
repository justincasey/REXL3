## Bug fixes
- An explicit `--prefix-cache-mib N` on the Inkling 2 Mini was subtracted from the memory twice in the plan's prediction and the floor check, so a valid
  plan (for example 12 GiB of cache at four 1,048,576-token lanes with the drafter) was refused and the capacity line's
  `predicted_ready_available_gib` read low by the cache size. A fixed cache is now taken out only once. The floor check could never fire for any other
  cache request (the planner already refuses a box that cannot hold the floor, the reserve and the pool), so it is removed.
- The server turned `--spec auto` into `none` for the Inkling 2 Mini whether it was the default or given, so the engine's `auto` (the block drafter with the
  copy drafter as fallback) could not be reached. The family's default drafter is now the block drafter (`dspark`) when `--spec` is not given;
  an explicit `--spec auto|copy|dspark|none` and `--no-drafts` reach the engine as given.
