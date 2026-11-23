## New features and improvements

- The Inkling 2 Mini decode window runs the chains of a layer that do not depend on each other on side streams, forked and joined inside the
  window (and captured into its graph): the MoE bands of a mixed layer (`MoeExperts::run_softcap_bands_par`: each band on its own scratch and
  lane, all writing their picks' y into one buffer, then the one combine in slot order). The bits are the sequential path's
  (`graph_replay_equals_eager`: the sequential eager window, the overlapped eager window and the replayed graph give equal logits and
  candidates). `REXL3_INKLING2_LOOP_OVERLAP=0` runs everything on the rank's stream. A decode step at 3.8K of context: 23.5 ms to 22.4 ms.
