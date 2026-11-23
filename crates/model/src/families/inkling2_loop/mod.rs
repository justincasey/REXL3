//! Inkling 2 Mini (`Inkling2LoopForConditionalGeneration`): the host half of the looped one-rank family, built beside the Small's
//! four-rank `inkling2` and sharing none of its code paths.
//!
//! * [`config`]: the pack's `config.json`, parsed strictly (the loop, the drafter's taps over visits, the vision tower);
//! * [`schedule`]: the 48 visits of one token over the 24 layers, each with its layer, loop pass, global ordinal or ring slot.

pub mod config;
pub mod schedule;
