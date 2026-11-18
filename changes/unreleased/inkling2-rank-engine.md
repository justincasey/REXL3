## New features and improvements

- Added the Inkling 2 four-rank engine (`inkling2_tp4`): one rank's forward over the kernels, the lockstep group runtime with the one-shot
  collective that sums bf16 partials in rank order, an int8 KV plan, and a split pack identity. The group serves text (`--no-vision`)
  with the copy drafter or none; the drafter and the vision splice follow as separate changes.
