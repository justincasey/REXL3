## Bug fixes

- With the learning budget (`with_learning`), the class prior of the draft acceptance (what a stream's own history is blended with) no
  longer stays collapsed for the life of the process. It was read from lifetime counters that only a round that verifies drafts moves, so once
  prose had pushed the first position under break-even every stream of that sampling mode was given zero drafts, nothing it could learn from
  was ever verified again, and code arriving later got no speed-up (the text was never affected). A round that drafts nothing now halves the
  weight of the mode's class counters once every 2,048 such rounds (`SpecStats::class`, `ClassCounts`): the ratios are untouched, so traffic
  that drafts is read exactly as before. Under 30 tests the class is back to the cold-start prior, drafts are given again (about 0.04 a round
  on prose that never lands), and a code stream that lands re-opens the class within one request: on the mock engine's prose-then-code
  trace, code gets 1.6 tokens per round in its first request after 9,600 prose rounds, 6.4 or more from its second (6.9 on a fresh engine,
  1.0 for ever before this change). The telemetry counters (`/metrics`, `SpecStats::by`) remain lifetime counts.
