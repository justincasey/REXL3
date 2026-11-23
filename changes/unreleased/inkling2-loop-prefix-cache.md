## New features and improvements

- Added a prefix cache to the Inkling 2 Mini engine (`--prefix-cache on|auto|<MiB>`): a prompt's state is snapshotted between prefill
  chunks (the 40 sliding visits' rings and every visit's short-convolution state, 170,835,968 bytes a snapshot, copied into a pool of
  snapshot slots; the 8 global visits' int8 pages are held by reference and the partial last page is copied on a restore), and a new
  request resumes from the longest stored prefix. The snapshot slots and the cache's pages come out of what the KV pool leaves spare
  (the window rule: the pages of one full window first, then `max(8, 4 x slots)` snapshot slots), and the capacity line reports them
  (`prefix_entries`, `prefix_pages`, `prefix_gib`, `prefix_reach_tokens`). A pool-page cache (`--prefix-cache pool`) is refused by name; the cache works with the
  block drafter (its rings and `f_rnn` ride in the snapshot).
- The cache serves prompts with images too: a prompt's key replaces each image's placeholder run with tokens derived from the image's
  content, a cut is never inside an image, and a restore skips the images before it and splices the later ones at their rows, whatever
  the chunk grid. The tower's weights and reserve come out of the spare memory before the cache is carved.
