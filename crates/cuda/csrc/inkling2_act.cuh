// Inkling 2's softcapped expert activation (the port spec §3.14, the numerics notes U11), shared by the decode epilogue (moe_experts.cu) and the
// prefill gate/up GEMM (moe_prefill.cu) so the two paths compute it with one expression:
//
//   act = bf16( ((gate_cap * tanh(g / gate_cap)) * sigmoid(g)) * (up_cap * tanh(u / up_cap)) )
//
// g, u the fp32 gate/up outputs, the sigmoid on the RAW g (1 / (1 + exp(-g))), the result rounded to bf16 (the oracle's bf16(act) before
// the down projection); the caller continues with REXL3's own down-input path (* suh_down, H, fp16). Both files compile --fmad=false.
#pragma once
#include <cuda_bf16.h>

__device__ __forceinline__ float inkling2_softcap_act(float g, float u, float gate_cap, float up_cap) {
    const float sg = 1.0f / (1.0f + expf(-g));
    const float a = ((gate_cap * tanhf(g / gate_cap)) * sg) * (up_cap * tanhf(u / up_cap));
    return __bfloat162float(__float2bfloat16_rn(a));
}
