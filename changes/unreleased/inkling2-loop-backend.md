## New features and improvements

- Added the serving backend of the Inkling 2 Mini family: prompts are sliced on an absolute grid of the prefill chunk, each slot's
  window and commit are tracked, and a failed call is answered with NaN rows and a latched error the engine reads. The Mini serves
  text without drafts and without a prefix cache; the backend reports neither.
