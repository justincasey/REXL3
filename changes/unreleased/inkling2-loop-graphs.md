## New features and improvements

- The Inkling 2 Mini rank replays its decode windows as CUDA graphs (`families::inkling2_loop::graphs`): one graph per window shape (rows, the
  plan's row blocks, a power-of-two bucket of the global attention's chunk bound, the candidate count), captured on the second sighting of the
  shape and replayed after that. A window is 2,830 launches (about 59 a visit over 48 visits, 2,835 with the top-k); a replay is one graph launch.
  The step's token ids, rows, plan, conv descriptors and block table are written to the same device buffers before every replay, so a replayed
  window equals the eager one bit for bit (`crates/model/tests/inkling2_loop_graphs.rs`: logits of every row and the top-64 candidates, across
  the chunk-bucket boundaries, 1-, 3-, 5- and 8-row windows and four slots). A capture the runtime refuses runs the shape eagerly for the rest
  of the process and is counted; a sticky device error is an error by name. `REXL3_INKLING2_LOOP_GRAPHS=0` runs every window eagerly (the
  same launches, the A/B and debugging switch); `REXL3_INKLING2_LOOP_GRAPH_AT=0` captures at the first sighting;
  `REXL3_INKLING2_LOOP_TIMING=1` logs, every 64 windows, the host microseconds of the uploads, the enqueue and the wait. The counters are on
  `Backend::graph_counters` (the server's `/metrics`). `window_graph::WindowGraphs` takes the key type as a parameter (the Qwen windows keep
  `GraphKey`); `gb_cuda::graph::Graph::nodes` reports a captured graph's node count.
