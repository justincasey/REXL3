## New features and improvements

- The Inkling 2 Mini's block drafter picks the winner of each of its seven Markov steps without reading the whole folded table (`REXL3_INKLING2_LOOP_DRAFT_SLIM=0`
  restores the full read). Every step read the 103 MB `fold_w` (about 0.45 ms a step, 3.1 ms of a 6.5 ms proposal at 4,096 positions); now a scan scores
  all 200,058 rows with a rank-16 principal-axes proxy of `fold_w` (6.4 MB, `base + fold_b + proxy . latent`), a threshold from the blocks' two best scores
  keeps about the best 130 rows by that score, and those rows are evaluated exactly with the full kernel's arithmetic (the same fmaf chain, reduction tree and
  epilogue, so a candidate's logit is the full kernel's bits; ties go to the lower index). The pick equals the full argmax unless the true winner's proxy
  rank is past the threshold: 1 step of 8,379 on the real-feature cases (`slim_picks_the_full_heads_winner`). A draft that differs is still verified by the
  target, so replies are unchanged. One proposal at 4,096 positions: 7.08 ms to 4.03 ms (1 request), 9.08 to 5.03 ms (4).
- The Mini's draft attention splits its context finer: a local layer takes a 256-key tile a partial (up to 6 CTAs a KV head instead of 1) and the global layer
  2 tiles a partial, never more than 32 partials (`max(2, ceil(tiles / 32))`), where both took 16 tiles: the global layer's attention at 4,096 positions
  drops from 600 us to about 165 us and each local layer's from 130 us. The partial boundaries move, so the block rows `hd` differ from before in the last bf16
  bits (the golden hashes of `inkling2_dspark` for the Mini are regenerated; every tolerance against the float64 reference holds). The Small keeps 16.
