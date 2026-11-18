## Bug fixes

- The follower entry point of a tensor-parallel group now accepts every rank above 0 (ranks 1 to 3 of four) instead of one fixed rank;
  rank 0 alone serves the HTTP front end.
