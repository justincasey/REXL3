## New features and improvements

- The Inkling 2 Mini accepts packs whose attention, vision or drafter groups mix EXL3 widths. `PackBits` carries the widths per group
  (the six attention linears of every layer, the tower's block and projector linears, the drafter's linears and Markov head) instead of
  one width per kind, and `weights::weight_bytes` prices each group at its own width. The bind's census still reports each kind's
  width histogram; only the single-width restriction the weight model imposed is gone. A pack that mixes 6- and 7-bit attention groups
  now binds, plans and serves, and the plan's text bytes still match the loader's to the byte (the boot's weights-differ check stays
  fail-closed).
