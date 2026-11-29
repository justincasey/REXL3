## New features and improvements

- The Inkling 2 Mini's prefill runs its dense attention projections (q, gate, r, k, v, o) through a pipelined path (`csrc/inkling2_dense_pipe.cu`,
  `REXL3_INKLING2_LOOP_DENSE_PIPE=0` keeps the previous kernels). The input of the tensors that share one (q, gate and r; k and v on a visit
  whose inputs are q's) is rotated once for all of them instead of once a tensor, and the GEMM gives each of 8 warps one 16-column tile of a
  128-column strip and the whole of K: the decode plan's 16 chains are added in registers in the plan's order (no cross-warp reduction in shared
  memory), the A fragments of the 64 rows come through a `cp.async` ring coupled by mbarriers (no block-wide barrier in the k loop). Every output
  element's fp32 sequence and every rounding site are the previous kernels', so the rank dump, the chunk digests of a 135,168-token prompt, the
  prefix-cache cuts and the replies are unchanged. A visit's six projections take 4.85 ms instead of 5.82 ms at 4,096 rows (L2 flushed); a
  4,096-row chunk of the Mini's prefill takes about 56 ms less. The pipe's workspace holds three rotated inputs (+30 MiB at 4,096 rows).
