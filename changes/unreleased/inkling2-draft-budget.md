## New features and improvements

- Inkling 2 prices its draft budget from a measured round cost (`BudgetPolicy::Curve`): whole-round milliseconds by the rows of the verify
  window on one stream (62.4, 75.0, 84.1 and 92.5 ms for 2, 4, 6 and 8 rows, the 1-row point extrapolated). From two streams the curve is
  flat, so every offered draft is verified as before. Replies are unchanged.
