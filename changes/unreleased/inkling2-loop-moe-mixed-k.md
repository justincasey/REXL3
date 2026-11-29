## New features and improvements

- Added mixed-width routed experts to the softcapped mixture-of-experts path used by the `inkling2_loop` family (Inkling 2 Mini): a
  layer whose experts are a mix of 4- and 5-bit tensors now runs decode and prefill over its width bands, one chain of launches per
  band and one combine over all picks, with the same bits per pair as a uniform layer of the same width. The softcapped prefill
  gate/up kernel gained the `mul1` codebook at 4 and 5 bits (the existing `mcg` instantiations are unchanged). The family does not
  serve yet.
