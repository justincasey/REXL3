## New features and improvements

- Added the Inkling 2 Mini rank (`inkling2_loop`): the loader that puts the 14 GiB pack on one device (the embedding, the six 6-bit
  EXL3 attention tensors of every layer, the experts as bands of one K each, the loop controllers and queries, the EXL3 unembed) and the
  forward of a step over the 48 layer passes of one token, as a prefill chunk or a decode window, with commit and rollback of the
  per-pass state. Oracle dumps of every pass can be written for a prefill (`REXL3_INKLING2_LOOP_DUMP`). The engine does not serve yet:
  its backend wiring is a separate change.
