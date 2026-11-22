## New features and improvements

- Inkling 2 launches fewer kernels, same bits: a local layer's K and V projections ride in its `w_q` launch (`REXL3_INKLING2_FUSE_KV`,
  default on; 40 of 48 layers drop two launches), the per-round conv-state commits are three launches in all
  (`REXL3_INKLING2_COMMIT_LAYERS=0` keeps the per-layer launches), and the drafter chain's remaining nine kernels launch with PDL.
