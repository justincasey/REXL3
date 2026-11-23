## New features and improvements

- Added the dense kernels of the Inkling 2 Mini family (`inkling2_loop`): a launch path for its 6-bit EXL3 attention, unembed and
  vision tensors (decode and large-row paths that give every row the same bits), the unembed's soft cap and vocabulary mask on fp32
  logits, an AttnRes mix that returns the unrounded fp32 value for up to four queries (the loop's message mix), and the loop's message
  controllers (pair-norm, gated blend fused with the RMSNorm). The tests check them against a reference forward on the real tensors
  of the Mini pack. The family does not serve yet: its attention, MoE and loop assembly are separate changes.
