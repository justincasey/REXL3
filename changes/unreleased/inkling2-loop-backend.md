## New features and improvements

- Added the serving backend of the Inkling 2 Mini family: prompts are sliced on an absolute grid of the prefill chunk, each slot's
  window and commit are tracked, and a failed call is answered with NaN rows and a latched error the engine reads. The backend
  carries the image splices, the block drafter's proposals and the prefix cache's snapshots, restores and releases (added by the changes below).
- Added the boot of the Inkling 2 Mini engine: the one-rank memory plan (KV pool in int8 pages, per-slot state, step buffers), its
  capacity line, and the engine over the rank. A tensor-parallel group, `--prefix-cache pool`, an MTP head (`--spec mtp`) and `--draft DIR` are
  each refused by name when asked for. The kernels (mixed-width experts, dense EXL3, attention, the attention-residual mix and the loop
  controllers), the short convolutions and the 48-visit forward are listed as built, each after its oracle comparison on the real
  pack; a component that is required and not built still stops the build by name, and `REXL3_ALLOW_UNGATED_COMPONENTS=1` stays the
  one bring-up override, which names the ungated components at boot.

## Known issues

- The vision tower, the block drafter and the prefix cache are served (see their own entries); `--prefix-cache pool` and a tensor-parallel group are not.
- Connected the Inkling 2 Mini image tower to the serving path: with images on, the engine loads the tower after the rank's weights
  (its weights and encode buffers come out of the memory plan, and the features of the images in flight are held back), publishes
  the encoder once the engine exists, and splices each image's 2,304-wide feature rows over its placeholder rows in the prefill
  chunks that meet it. A pack without the tower's tensors is refused by name (the loader binds them whether or not images are served).
- The Inkling 2 Mini memory plan prices the image tower's encode buffers from the measured allocation of a loaded tower (568.5 MiB at the
  4,096-token cap) instead of an estimate that was 27 MiB short.
- The Inkling 2 Mini plan now prices the weights the loader holds to the byte (the 4-byte codebook marker each EXL3 group carries on disk
  is not kept on the device; the loader keeps f32 copies of two norm vectors), and the boot event that reports a plan that disagrees with
  the loader says by how much.
- The Inkling 2 Mini declares its own reasoning levels: each level carries the number the template renders, and no level suppresses
  reasoning (`none` is short reasoning, as the model card says); the Small's declaration is unchanged.
- The Inkling 2 Mini boot logs the device's free memory after each allocation stage (`event=mem_stage`: the context, the weights, the KV
  pool and rings, the slot state, the step buffers, the scratches, the tower, the cache arena, each graph capture), so the memory plan can
  be priced from measured figures. The server raises the Mini's request, prefill, decision and queue timeouts to 14,400 s at a window above
  524,288 tokens, as it does for the Small.
- The Inkling 2 Mini memory plan now prices what the boot measured: the weights' allocation padding (every routed expert tensor is its own
  2 MiB-granular allocation: 6.7 GiB), the loop's, the attention's and the MoE's step buffers (the attention partials grow with the
  window), and a 2 GiB variable part for graph captures and the first requests, instead of a 5 GiB blanket over everything unpriced.
  The capacity line prints the fixed overhead and the MemAvailable the plan predicts at ready (within 1 GiB of the measured at three
  profiles), `--prefix-cache auto` leaves at least the floor plus that variable part, and a plan that would leave less is refused by name.
- The Inkling 2 Mini loader carves every expert trellis, scale stack and table from 64 MiB arena blocks instead of making one allocation of
  each (the driver rounded each of the 9,216 expert tensors up to 2 MiB): the weights now take 13.7 GiB of the device instead of 20.3 GiB,
  the computation is byte for byte unchanged, and the memory plan's weight padding is the arena's one unused block. The Small's loader
  is unchanged (its experts still use plain allocations).
