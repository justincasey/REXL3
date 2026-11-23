## New features and improvements

- Added a prefix cache to the Inkling 2 Mini engine (`--prefix-cache on|auto|<MiB>`): a prompt's state is snapshotted between prefill
  chunks (the 40 sliding visits' rings and every visit's short-convolution state, 170,835,968 bytes a snapshot, copied into a pool of
  snapshot slots; the 8 global visits' int8 pages are held by reference and the partial last page is copied on a restore), and a new
  request resumes from the longest stored prefix. The snapshot slots and the cache's pages come out of what the KV pool leaves spare
  (the window rule: the pages of one full window first, then `max(8, 4 x slots)` snapshot slots), and the capacity line reports them
  (`prefix_entries`, `prefix_pages`, `prefix_gib`, `prefix_reach_tokens`). A cache with images (`--prefix-cache on` or a size without
  `--no-vision`), with a drafter and a pool-page cache (`--prefix-cache pool`) are refused by name; `auto` with images boots without a
  cache and says so.

## Known issues

- The Mini's prefix cache serves text only: with images on, the default (`auto`) is no cache.
