## New features and improvements

- Added a GPU timing test for the Inkling 2 Mini family's prefill (`inkling2_loop_prefill_perf`): the host time of every 4,096-row chunk along one long
  prompt, and a digest of the last row's candidates (every chunk's with `PF_EVERY=1`) that must not change when a prefill kernel is made faster.
