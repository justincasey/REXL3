## New features and improvements

- Added the host half of a new model family, `inkling2` (`Inkling2ForConditionalGeneration`), for Inkling 2 Small: a strict config
  parser (unknown keys and unsupported switches are refused by name), the tensor inventory (read from the pack's index and the unindexed
  `mtp.safetensors` header, or from a committed table), a closed-world bind of target, drafter and vision onto one tensor-parallel rank's
  typed tree (12 query heads, 2 KV heads and 50,256 vocabulary rows a rank at TP4, experts by `E mod 4`), and a per-rank memory model (only
  the 8 global layers and drafter layer 2 page their KV, 9 KiB a token a rank; a 1M-token lane is 9.04 GiB a rank). `build` and the follower
  entry point refuse by name the components still to be built. GLM's pack inventory now groups the `mcg` marker as it groups `mul1`; the
  GLM and Flash-Next tables carry none, so they parse as before.
