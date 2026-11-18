## New features and improvements

- Added the non-attention kernels of Inkling 2 (`gb_cuda::inkling2`), each row-invariant (a row's bits do not depend on the row count,
  the chunking, its neighbours or graph capture) and checked against a float64 reference and against the oracle on the real pack: the
  bf16 linear (narrow decode and wide prefill kernels give the same bits), the sigmoid-and-bias top-8 router, the softcapped SwiGLU
  experts (an epilogue variant of the decode and prefill MoE paths: the SiLU instantiations and their goldens are unchanged), the
  residual mix with RMSNorm, the static 4-tap short convolution with window records and rollback, and the softcapped vocabulary-sharded
  unembed with its distributed top-k. Measured gates: linear fp32 error at most 1.7e-7 of sum|x w|; router picks equal to the oracle on
  layers 0 and 47; MoE partial against the oracle at cosine 0.999998 (max error 2.5% of the row RMS); mix within one bf16 step.
