## New features and improvements
- The Mini's round-cost timing test takes `LOOP_REAL_IDS_FILE` (a JSON list of token lists, one text a slot): its prompts and the rows of
  its windows are real texts, so the experts a window touches are a real routing's. With the synthetic cycled list a 1 x 8 window read 29.5 ms
  where real texts read 41.9 ms, and 4 x 8 read 52.8 ms against 96.1 ms.
