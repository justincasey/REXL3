## New features and improvements

- The Inkling 2 attention kernels now run at the Mini's shape (24 query heads over 8 KV heads, GQA 3) beside the Small's (12 over 2,
  GQA 6): one template family chooses the shape from the call. The prologue takes two CTAs a row at the Mini (the Small's single
  1,280-thread map would exceed the 1,024-thread limit), the attention row block is 16 or 32 rows, the int8 KV page holds 8 heads
  (264,192 bytes a K or V page of 256 tokens), the ring write and the KV conv commit take the 2,048-channel rows, and the log
  scaling's floor and alpha come from the model config (8,192 and 0.1 for the Mini). The Small's outputs and state are bit for bit
  those of before (the golden hashes are unchanged). `VisitState` holds the looped model's conv state, window records, rings and
  page pools sized by layer visit rather than by layer.
