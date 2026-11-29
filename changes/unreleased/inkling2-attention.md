## New features and improvements

- Added the attention of one Inkling 2 tensor-parallel rank (`inkling2_attn_prologue` and `inkling2_window_sink_attention`): 12 query heads
  over 2 KV heads, head dimension 128, no RoPE. The prologue does the K/V short convolution over a per-slot 3-tap state, the clips and
  norms, the position scaling and the relative-bias table, and on global layers the int8 KV write; the attention is a bf16 flash kernel
  with a ring of 1,031 rows a slot on local layers and the int8 pages on global ones, a sink and a per-element gate. Chunks are fixed by
  absolute position, so chunked, whole, serial and partial/fold runs, verify windows with rejected rows, and graph replay give the same
  bits. Measured on one rank and layer: global decode attention 33 us at 4K and 2.5 ms at 1M of context, against the oracle at cosine
  0.999992 (local) and 0.99966 (global, int8 KV).
