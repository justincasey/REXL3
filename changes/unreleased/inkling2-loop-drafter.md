## New features and improvements

- Wired the Inkling 2 Mini block drafter (`mtp.safetensors`) into the Mini family's rank and engine and listed it as built
  (`dspark_inkling2_loop`): the forward writes the four tap planes of every row (the partial block entering visits 5, 23 and 41, and the
  final-norm output) into a buffer the drafter reads, inside the captured window graphs and only when a drafter is attached; prefill
  chunks and the rows a verify window keeps feed the drafter's context; the backend proposes a block per stream; the prefix cache's
  snapshots carry the drafter's two rings, its `f_rnn` and its plane pages. `--spec dspark|auto|copy|none` is served (`dspark` is the server's default
  for this family; `--spec mtp` is refused by name). Drafts only propose: every committed token is still the target's, so a drafted reply equals the serial
  one, and the serial path's bytes are unchanged (the forward's dump and logits hashes, the 37 graph windows).
- The Mini's draft budget is the engine's `plan` policy with learnt priors over a round cost measured on the GB10 (verify windows by
  streams and rows, the proposal by requests): it drafts where the drafter pays (code 2.24x, tool calls 2.3x, structured output 1.66x,
  reasoning 1.43x at one stream, 1.10x aggregate at four) and stops where it does not (prose 0.98x). `REXL3_INKLING2_LOOP_SPEC_POLICY`
  (`fixed`, `curve`, ...), `REXL3_INKLING2_LOOP_SPEC_LEARN=0` and `REXL3_INKLING2_LOOP_SPEC_TOKENS=1..7` select the others.
- The block drafter now serves image prompts and runs with the prefix cache over images: an image's rows are ordinary rows of the forward,
  so the taps the forward writes for them feed the drafter's context exactly as a text row's do, a restore from a snapshot taken after an
  image carries the drafter's rings and `f_rnn` with the rest, and `--spec dspark` with images is no longer refused. The memory plan prices
  the drafter inside the staged plan (its weights in the weight bytes, its plane and slot state in the KV and slot items, its taps and
  scratch among the step buffers), so the capacity line's `predicted_ready_available_gib` includes it.
