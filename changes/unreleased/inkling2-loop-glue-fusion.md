## New features and improvements

- The loop controller's `gain` and `forget` run as one launch (`linear_pair`, `csrc/inkling2_linear.cu: gb_inkling2_lin2`): the two matrices
  take the one `hdn`, so `lin_narrow2_kernel` runs the narrow decode kernel's own body with block z picking the weight and its epilogue, and
  every output tile is the block (x, y) of that matrix's single launch — the bits are the two launches'. A chain of a controller drops from
  five launches to four: pair-norm, `down`, `gain`+`forget`, blend. `REXL3_INKLING2_LOOP_GLUE=gainforget` (or `all`) enables it, default off
  (the A/B switch: one boot each side); above 64 rows `linear_pair` makes the two launches the wide kernel needs, so prefill is unchanged.
  `gb_cuda::inkling2::loop_ctl::{glue, set_glue, GLUE_*}` read the switch once; `crates/cuda/tests/inkling2_ops.rs`:
  `mini_linear_pair_equals_two_launches` and `mini_loop_controller_glue_fusions_are_byte_exact` hold every stage's bits (pair, hdn, gain,
  forget, blend, out) at 1, 8, 64 and 70 rows.
