## New features and improvements

- Added the Inkling 2 Mini block drafter's unfolded Markov head as a lab switch (`REXL3_INKLING2_LOOP_MARKOV=c`): each of the seven
  steps applies `hidden_out` and then the target's EXL3 unembed instead of reading the fold of the two made at load. It exists to measure
  whether the fold costs acceptance; the default is the fold, and the folded path's bytes are unchanged.
