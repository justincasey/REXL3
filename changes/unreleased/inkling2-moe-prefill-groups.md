## New features and improvements

- Inkling 2 MoE prefill sizes each class's launch by the blocks its picks can fill instead of the scratch's 4,096-row capacity, and runs
  one list of expert groups (an expert's 4-tile groups and its remainder adjacent) so an expert's weights are read from DRAM once. The
  empty 1- and 2-tile launches stay: skipping them measured 3% slower, cause not found. Same items, same sums.
