## New features and improvements

- Inkling 2 prefill: the all-reduce of a chunk runs as a reduce-scatter and an all-gather (same rank-order sum, same bits, half the network
  bytes), the MoE plan is built by the multi-block planner (same plan, 2.2 ms a layer saved), and chunks of 1,024 rows or more run as two
  lanes, one lane's all-reduces on a comm stream under the other lane's compute (same bits). `REXL3_INKLING2_DUMP_LOGITS_ONLY` keeps
  the two-lane prefill on and writes only the logits shards.
