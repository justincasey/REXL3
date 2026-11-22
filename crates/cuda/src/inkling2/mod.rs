//! Inkling 2 Small's non-attention kernels (docs/PORT-SPEC.md §2-§3 of the recipe, NUMERICS.md for the rounding points), each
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
//! | [`mxint8`] | `csrc/inkling2_linear.cu` (`gb_inkling2_lin_i8`, `gb_inkling2_dequant_i8`) | MXINT8 weights of the dense core (Segment B), host quantizer |
//!
//! [`reference`] holds the float64 CPU references of every op (the oracle's formulas, `oracle/inkling2_ref.py`) the tests compare with.

pub mod conv;
pub mod dspark;
pub mod linear;
pub mod mix;
pub mod moe;
pub mod mxint8;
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
