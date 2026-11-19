## New features and improvements

- Inkling 2 kernels, same arithmetic order and bits: the drafter's Markov walk (a step kernel with 128-bit weight loads and a logits
  kernel that shares each loaded row among up to four requests, both with PDL) and the narrow bf16 linear (12 consecutive k-chunk loads
  issued before their multiply-accumulates; the 8-column kernel is the default for every narrow launch).
