## Bug fixes

- The Mini's two-launch wrappers (the attention prologue with its bias kernel, and the split top-k) return the real code of a failed first launch
  instead of the constant of a device fault: a capture refused inside them (a 900-series code) runs the shape eagerly, as the graph cache promises,
  instead of stopping the engine as a sticky error.
- `Scratch::partials_for` bounds a sliding row's five chunks of 256 keys at any context: at `--max-model-len` 1,024 a graph captured in the
  partial-merge mode at one position and replayed at another of its key (a 5-row window from p = 768) overran the partial scratch, and the merge
  produced NaN. `block_sums` of the AttnRes mix strides over its totals, so a block narrower than its count (9 sources, 3 queries, hidden 256)
  writes every total; `enqueue_proposal` refuses 0 or more requests than the drafter's scratch holds; the drafter's `ctx_kv` ring check is the
  attention wrapper's (`WINDOW + BLK`); the split gate/up prefill kernel always sets its dynamic shared-memory attribute (its 49,152 bytes sit on
  the default limit) and asserts its size; `struct Args` of the attention kernels has `static_assert(offsetof)` mirrors of the Rust offsets.
