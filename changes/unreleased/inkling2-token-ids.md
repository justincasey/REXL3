## New features and improvements

- A non-streamed `/v1/completions` request with `return_token_ids` set now returns the generated token ids in its choice (`token_ids`);
  a streamed one is still refused.
