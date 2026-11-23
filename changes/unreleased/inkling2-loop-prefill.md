## New features and improvements

- Added a GPU timing test for the Inkling 2 Mini family's prefill (`inkling2_loop_prefill_perf`): the host time of every 4,096-row chunk along one long
  prompt, and a digest of the last row's candidates (every chunk's with `PF_EVERY=1`) that must not change when a prefill kernel is made faster.
- Made the Inkling 2 Mini's prefill MoE gate/up and down GEMMs run as 2-tile blocks (two to a 64-row group) for the 4-bit mul1 experts: two blocks an SM instead of one
  (16 warps for 8), the same rows and sums bit for bit (decode == prefill tests, the real-layer oracle test and the model's logits digests are unchanged).
