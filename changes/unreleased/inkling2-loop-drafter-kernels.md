## New features and improvements

- Added the block drafter of the Inkling 2 Mini family (`inkling2_loop`): the drafter kernels take the model's width, tap count and
  query heads per KV head as parameters (the Small's drafter computes the same bits as before), a Mini drafter runs the three-layer
  drafter over 4-bit EXL3 linears (the global layer on the target's int8 page format) with the Markov head folded into the target's
  EXL3 unembed at load, and the family's host half checks the drafter's configuration against the kernels and reads
  `mtp.safetensors`. The tests compare it with a reference forward on the real drafter weights, and check that a commit in pieces,
  a rollback, a restored slot and a graph replay give the bits of the plain run. The engine does not draft with it yet.
