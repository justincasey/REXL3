## New features and improvements

- Added a GPU timing test for the Inkling 2 Mini family's prefill (`inkling2_loop_prefill_perf`): the host time of every 4,096-row chunk along one long
  prompt, and a digest of the last row's candidates (every chunk's with `PF_EVERY=1`) that must not change when a prefill kernel is made faster.
- Made the Inkling 2 Mini's prefill MoE gate/up and down GEMMs run as 2-tile blocks (two to a 64-row group) for the 4-bit mul1 experts: two blocks an SM instead of one
  (16 warps for 8), the same rows and sums bit for bit (decode == prefill tests, the real-layer oracle test and the model's logits digests are unchanged).
- Let the Inkling 2 Mini's prefill chunk be up to 8,192 rows (`--prefill-chunk 8192`; the default stays 4,096): the MoE prefill scratch and the family's cap take it, and the dense EXL3
  large-row kernel now runs the column strips of one 64-row group together (the A fragments, 295 KB, are read once and the layer's trellis comes from L2) instead of every group's rows once a
  strip, which at 8,192 rows no longer fitted L2 (the dense kernels took 1.9x as long a row). Same arithmetic: a 32K prompt's last-row digest is the same at 4,096 and 8,192 rows.
- The Mini's 2-tile MoE prefill blocks (4 and 5 bits) now place an item's two halves next to each other in the grid, so they share the strip's weights through L2 instead of reading them from
  DRAM twice; the 5-bit class is split as well. One MoE layer of 4,096 rows is about 3% faster than with the 4-bit split alone at 4 bits and 3.5% at 5 bits, bit for bit the same.
