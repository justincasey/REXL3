//! Inkling 2 Small's non-attention kernels (the port spec §2-§3 of the lab notes, the numerics notes for the rounding points), each
//! row-invariant: a row's bits are a function of that row's inputs (and, for the conv, its slot's state) alone, the same at every row
//! count, chunking, batch composition and under graph capture.
//!
//! | module | kernel file | component |
//! |---|---|---|
//! | [`linear`] | `csrc/inkling2_linear.cu` | `bf16_linear_bf16_in` (q/k/v/r/gate/sink/wo, router logits, unembed) |
//! | [`router`] | `csrc/inkling2_router.cu` | `router_sigmoid_bias_f32` |
//! | [`moe`] | `csrc/moe_experts.cu`, `csrc/moe_prefill.cu` (`inkling2_act.cuh`) | `moe_softcap_swiglu` |
//! | [`mix`] | `csrc/inkling2_mix.cu` | `inkling2_attn_res_mix` |
//! | [`conv`] | `csrc/inkling2_conv.cu` | `inkling2_short_conv` |
//! | [`vocab`] | `csrc/inkling2_vocab.cu` (+ [`linear`] mode `F32Softcap`) | `logit_softcap_vocab_tp` |
//! | [`vision`] | `csrc/inkling2_vision.cu` (+ [`linear`]) | `vision_inkling2` |
//! | [`dspark`] | `csrc/inkling2_dspark.cu` (+ [`linear`], [`vocab`]) | `dspark_inkling2` (the drafter of one rank) |
//! | [`loop_ctl`] | `csrc/inkling2_loop.cu` (+ [`linear`], [`mix::mix_raw`]) | the Mini's loop message controllers (pair-norm, blend + RMSNorm) |
//!
//! The Mini (`inkling2_loop`) reuses these kernels with its own dimensions ([`mini`]): the bf16 ops take every size as a parameter, the dense
//! EXL3 projections go through [`linear::exl3_project`] and [`vocab::unembed_exl3`]. The constants below are the Small's and unchanged.
//!
//! [`reference`] holds the float64 CPU references of every op (the oracle's formulas, the Python reference oracle) the tests compare with.

pub mod conv;
pub mod dense_pipe;
pub mod dspark;
pub mod linear;
pub mod loop_ctl;
pub mod mix;
pub mod moe;
pub mod reference;
pub mod router;
pub mod vision;
pub mod vocab;

use crate::rt::CudaError;

/// Model width.
pub const HIDDEN: usize = 4608;
/// Expert width.
pub const INTER: usize = 2304;
/// Routed experts.
pub const EXPERTS: usize = 384;
/// Experts a token picks.
pub const TOPK: usize = 8;
/// Router weight scale (`route_scale`).
pub const ROUTE_SCALE: f32 = 8.0;
/// Expert activation caps: `softcap(g, 4) * sigmoid(g) * softcap(u, 25)`.
pub const GATE_CAP: f32 = 4.0;
pub const UP_CAP: f32 = 25.0;
/// Final logit softcap.
pub const LOGIT_CAP: f32 = 30.0;
/// Unpadded vocabulary (rows `>= VOCAB_VALID` of the 201,024-row unembed are padding).
pub const VOCAB_VALID: usize = 200_058;
/// Padded vocabulary and a TP4 rank's shard of it.
pub const VOCAB_PADDED: usize = 201_024;
pub const VOCAB_SHARD_TP4: usize = 50_256;
/// RMSNorm epsilon.
pub const EPS: f32 = 1e-6;

pub(crate) const INVALID: CudaError = CudaError(1);

pub(crate) fn check(rc: i32) -> Result<(), CudaError> {
    CudaError::check(rc)
}

/// The Mini's dimensions the dense ops in this directory use (`config.json` of the pack, the port spec A.1; the host half's `dims.rs` holds the
/// whole table). The Small's constants above stay as they are: its family and kernels use them.
pub mod mini {
    /// Model width.
    pub const HIDDEN: usize = 2304;
    /// Columns of the 6-bit EXL3 unembed (the 201,024-token vocabulary padded to a multiple of 128).
    pub const VOCAB_EXL3: usize = 201_088;
    /// Message queries of a loop layer (q, k, v, mlp).
    pub const MESSAGE_QUERIES: usize = 4;
    /// Width of a controller's hidden layer (`loop_config.gate_rank`).
    pub const GATE_RANK: usize = 64;
}
