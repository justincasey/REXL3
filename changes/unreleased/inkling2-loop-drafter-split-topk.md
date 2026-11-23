## New features and improvements
- The Mini's block drafter picks each draft with the split top-k (many blocks, then one merge) instead of the single-block scans of the shard
  path: 165 us a draft step become about 100, seven steps a proposal. The pick is the same token (the order is total: value, then the lower
  index), so every proposal is unchanged.
