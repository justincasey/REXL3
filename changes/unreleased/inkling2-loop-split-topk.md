## New features and improvements

- The Inkling 2 Mini rank selects its candidates with a split top-k (`gb_inkling2_vocab_topk_split`): a first stage over blocks of 2,048
  columns (a sorted best 64 each, held in registers) and a second stage over a row's block lists, instead of the single-block 64-round scan
  of 200,058 columns that took 3.1 ms a token. The order is total (a larger value first, the lower index among equals, NaN as -inf), so the
  selected pairs equal the single-block scan's bit for bit (`split_topk_equals_the_local_scan_and_merge`: tie-heavy values, NaN, -inf, both
  zeros, padding columns, 1 to 8 rows, k 1 to 64, a shard narrower than k). A decode step at 3.8K of context drops from 26.7 ms to 23.5 ms.
