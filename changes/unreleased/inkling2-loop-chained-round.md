## New features and improvements

- Added `Backend::chained_round`, a drafted decode round as one chain: with the `Plan` budget the draft counts are fixed before the draft,
  so a backend that can draft natively takes the round whole, enqueues the proposal and the verify window on its stream with no host
  wait between them (the window's draft rows are copied from the proposal's buffer on the device) and waits once for both. The Inkling 2
  Mini rank implements it (`Inkling2LoopRank::chain_round`): the window starts when the proposal ends instead of after the host has read
  the proposal back, planned and launched. A backend that does not implement it, or declines a round (a stream its drafter cannot serve),
  runs the propose-then-verify path as before. Replies, rounds and drafted/accepted counts are those of the unchained path.
