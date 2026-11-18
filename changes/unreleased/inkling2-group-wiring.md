## New features and improvements

- Wired Inkling 2's DSpark drafter, the prefix cache and the vision splice through the four-rank group. `--spec dspark|auto` runs the
  block drafter on every rank in lockstep (the forward taps its features, the window's kept rows feed it) and the family offers `dspark`
  beside `copy`; the prefix cache snapshots and restores a slot (rings, conv state of all four streams, pages, drafter state) on every
  rank; rank 0 encodes an image and a chunk that meets one carries its rows to every rank, which all splice the same bits.
