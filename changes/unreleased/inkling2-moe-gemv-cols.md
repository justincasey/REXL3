## New features and improvements

- The Inkling 2 rank's decode MoE GEMV runs 64-column blocks (`inkling2::moe::MOE_GEMV_COLS`, `gb_moe_gemv`'s new `cols` argument,
  `moe_gemv_kernel<K2, CB, WK, NC>`): the block tile is a template parameter, so a launch has twice the blocks for the same bytes (gate/up 108 an
  expert instead of 54, down 36 instead of 18) and half the reduction buffer. An output column's sum still runs over k alone — `WK`, `SK` and
  the mma chains are untouched — so the bits are the plan's 128-column kernel's: `mul1_prefill_equals_decode_at_k4_and_k5` holds it at both
  widths, with the golden MoE hashes and the float64 reference tests. Prefill (`moe_prefill.cu`) and the other families keep 128 columns (`cols`
  0). Measured on one node at 3,800 positions: the 4-bit gate/up launch 67.25 -> 59.58 us, the window's summed GEMV time 12.0 -> 11.1 ms, the
  step 19.087 -> 18.959 ms at one row and 32.763 -> 32.594 ms at eight (100 replayed windows). `REXL3_MOE_GEMV_COLS=32|64|128` overrides the
  width for a boot (the A/B; 32 was measured and is worse at eight rows).
