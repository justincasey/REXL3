## Bug fixes

- The Inkling 2 plan now logs its memory view, as one line, and the numbers it used before it refuses a plan.
- The family's group calls encode their counts as `u64`, as the decoder reads them; wire round-trip tests pin it.
