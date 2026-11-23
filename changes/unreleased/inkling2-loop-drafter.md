## New features and improvements

- Wired the Inkling 2 Mini block drafter (`mtp.safetensors`) into the Mini family's rank and engine: the forward writes the four
  tap planes of every row (the partial block entering visits 5, 23 and 41, and the final-norm output) into a buffer the drafter reads,
  inside the captured window graphs and only when a drafter is attached; prefill chunks and the rows a verify window keeps feed the
  drafter's context; the backend proposes a block per stream; the prefix cache's snapshots carry the drafter's two rings, its `f_rnn`
  and its plane pages. `--spec dspark|auto|copy|none` is served; `--spec dspark` with images is refused by name. Drafts only propose:
  every committed token is still the target's, so a drafted reply equals the serial one.
