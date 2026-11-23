//! Inkling 2 Mini (`Inkling2LoopForConditionalGeneration`): the host half of the looped one-rank family, built beside the Small's
//! four-rank `inkling2` and sharing none of its code paths.
//!
//! * [`config`]: the pack's `config.json`, parsed strictly (the loop, the drafter's taps over visits, the vision tower);
//! * [`dims`]: every size a kernel, a buffer or a bind needs, as a function of the config (and the Small's device constants it changes);
//! * [`weights`], [`memory`]: the resident weight bytes by component and the TP1 memory model (KV pages per global visit, rings per
//!   sliding visit, conv state per visit, step buffers), reproducing the lab's the memory-fit notes;
//! * [`inventory`], [`bind`]: what a pack holds, and its claim onto typed weights with the EXL3 width of every group read from its own
//!   trellis (mixed K inside a layer and inside an expert) and reported as a census;
//! * [`schedule`]: the 48 visits of one token over the 24 layers, each with its layer, loop pass, global ordinal or ring slot.

pub mod bind;
pub mod config;
pub mod dims;
pub mod inventory;
pub mod memory;
pub mod schedule;
pub mod weights;
