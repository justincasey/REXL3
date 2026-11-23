## New features and improvements

- Added the host half of a new model family, `inkling2_loop` (`Inkling2LoopForConditionalGeneration`), for Inkling 2 Mini: a looped
  24-layer mixture-of-experts model whose middle twelve layers run three times (48 layer visits a token) on one rank, with EXL3
  weights whose width differs per tensor (4- and 5-bit routed experts, 6-bit attention, unembed and vision, a 4-bit block drafter).
  The family probes a pack, parses and validates its config (the loop, the drafter's taps over visits), binds every tensor with its
  width read from its own trellis, and plans its memory on one rank. The family does not serve yet: `build` refuses by name until its
  kernels and the loop assembly land.

## Known issues

- The Mini pack's chat template uses a `{% generation %}` block that the server's template engine does not support, so the chat
  format cannot open it yet.
