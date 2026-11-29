## New features and improvements
- The rank captures the Mini drafter's proposal in a CUDA graph per request count (the second sighting of a count captures, later ones replay;
  `REXL3_INKLING2_LOOP_GRAPHS=0` and `set_graphs(false)` run it eagerly as before): about 120 launches a proposal become one graph launch.
  The staging (slots, positions, the anchor column) stays an eager upload before the replay; the proposals are unchanged.
