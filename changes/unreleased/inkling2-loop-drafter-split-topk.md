## New features and improvements
- The Mini's block drafter picks each draft with the split top-k (many blocks, then one merge) instead of the single-block scans of the shard
  path: a proposal at 4,096 positions took 8.47 ms and takes 7.92 ms with this change alone (seven steps). The pick is the same token (the
  order is total: value, then the lower index), so every proposal is unchanged.
