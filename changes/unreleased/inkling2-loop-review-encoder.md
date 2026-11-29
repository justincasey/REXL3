## Bug fixes

- An image encode no longer stalls the engine thread's decode windows. The Mini's tower stages its inputs (`HostStage`) and reads its rows back with
  stream-ordered copies instead of legacy `cudaMemcpy`, whose implicit synchronisation with every blocking stream made one decode window wait for
  the whole encode (2.86 s of a 3.19 s encode of 4,096 tokens, measured: `crates/model/tests/inkling2_loop_stall.rs`), and `LoopEncoder` runs on
  a non-blocking stream. The rank's streams (the window, its lanes, the capture stream, the MoE band lanes) take the device's greatest priority
  (`REXL3_INKLING2_LOOP_PRIORITY=0` for the default), so a window sharing the device with the tower waits 147 ms instead of 410 ms.
