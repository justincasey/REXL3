## New features and improvements

- Inkling 2 decode chains launch with programmatic dependent launch (on by default; `REXL3_GLM_PDL` overrides, 0 turns it off), and a
  decode window loads the next layer's `w_q` (`REXL3_INKLING2_WARM_MB`, default 16) and the layer's router gate
  (`REXL3_INKLING2_WARM_ROUTER=0` turns it off) through L2 on a second stream during the all-reduces. Timing only: the bits are unchanged.
