## New features and improvements
- The Mini drafter's attention partial (`attn_part_mini_kernel`, the Mini's instantiation only: the Small's kernel is unchanged) stages the V
  rows of a tile in shared memory with double-buffered `cp.async`, reads the query vectors four at a time and gives each thread 3 query vectors by
  4 columns of the P V product: every score and every accumulator is the same fp32 chain in the same order as before. A proposal at 4,096
  positions took 7.9 ms and takes 6.8 ms; the replies are unchanged.
