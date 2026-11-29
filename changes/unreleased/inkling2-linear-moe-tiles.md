## New features and improvements

- Inkling 2 kernels, same bits: the narrow bf16 linear gets 8-column thin tiles for grids under 4,096 warps (decode small-n and w_o shapes),
  the wide bf16 linear stages 64-wide k tiles with `cp.async` and walks the weight columns in row-block groups of 8 for L2 reuse, and the
  4-bit MCG expert prefill loads its A fragments one k step ahead.
