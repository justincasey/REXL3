## New features and improvements

- The Inkling 2 Mini's attention prologue makes the relative-bias tables of a row (24 heads x 1,024 keys, 16 fused multiply-adds an entry) in
  a kernel of its own (`bias_kernel`, a grid of rows x 4 head groups x 4 key blocks) instead of in the prologue's two CTAs, where they took
  about 30 us of a visit's prologue. The entry's arithmetic is unchanged (the prologue's r-warp expression, then the same chain of
  `__fmaf_rn`), so the Mini's golden hashes and the whole `mini::` and `small::` attention batteries are unchanged; the Small's prologue is
  not touched (the split is compiled for the Mini's shape only). A decode step at 3.8K of context drops from 20.4 ms to 19.2 ms.
