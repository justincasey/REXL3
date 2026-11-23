## New features and improvements

- The Inkling 2 Mini's draft budget is priced at what a verify window of served text costs (by streams and total rows, measured on a node
  with `REXL3_ROUND_TRACE=1`: 18.9 ms for one row, 41 for eight, 4 streams x 1 row 37.7, 4 x 8 rows 94) and what its proposal costs behind the
  drafter graph (6.4 ms for one request, 8.3 for four). The earlier table came from synthetic ids that touch fewer experts and priced a window
  of real text at 55 to 70 % of its cost, so the budget drafted prose at depth and over-drafted at four streams.
- Added `Engine::with_idle_relax(factor)` (default off, every other family unchanged): a stream the budget stopped drafting forgets what stopped
  it by `factor` a round instead of its curve's own 0.9, so a stream whose drafts keep missing is retried rarely. The Mini sets 0.99
  (`REXL3_INKLING2_LOOP_SPEC_RELAX`, a number in (0, 1]): prose runs at 50 tok/s against 52 serial instead of 42, with no change to a reply.
