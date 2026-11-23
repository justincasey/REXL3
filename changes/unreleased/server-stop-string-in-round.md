## Bug fixes

- A stop string (or a closed tool-call block) that is completed in the middle of a round of drafted tokens now ends the reply at the
  token that completed it: `usage.completion_tokens` and the returned `token_ids` stop there, as they do without drafts. The text and the
  finish reason were already cut correctly; the ids and the count carried the rest of the round.
