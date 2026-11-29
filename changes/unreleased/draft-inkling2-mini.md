## New features and improvements

- Added the Inkling-2-Mini DFlash2 draft geometry to the draft module: four taps (the partial entering visits 5, 23 and 41 and the
  final-norm output), hidden 2,304, intermediate 6,912, mask token 200,056, a bidirectional block, and codebooks over the 201,024 padded
  rows of a target head padded to 201,088 columns. `DraftGeom::tap_layers` is now a slice, so a draft taps what its config says rather
  than five layers, and the head's top-k reads `vocab` valid columns of rows `head.n` columns apart (`glue::topk_valid`), which the
  padded head needs.
- A published bf16 draft can be quantised at load (`Draft::load_geom_quant`): E4M3 with an E8M0 scale a 32x32 tile (8 bits) or E2M1 with
  an E8M0 scale a row and 32 inputs (4 bits), through the block-scaled linear kernels the trunk already runs. Their fp16 output is
  converted to the pipeline's bf16 by `gb_f16_to_bf16` (a new elementwise kernel, `csrc/draft_quant.cu`); a context absorb projects in
  row chunks so the fp4 kernel's 128-row bound holds.
