## New features and improvements

- Added Inkling 2's DSpark drafter of one tensor-parallel rank (`gb_cuda::inkling2::dspark`): the feature mix, the context K/V, the block
  attention and the Markov RNN head, with commit and propose entries; golden hashes pin a TP4-emulated run on the real drafter weights.
  The drafter's layer-2 plane is int8, slots can be snapshotted, and the memory plan's bytes equal what the drafter allocates.
