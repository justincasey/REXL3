// gb-nvcc: --fmad=false
// Inkling 2's MoE router selection (the port spec §3.13, the numerics notes "Router"), fp32 throughout, on the fp32 logits the bf16-input linear
// writes (gb_inkling2_lin mode 1: logit = fp32(x . W_gate^T)):
//
//   score_e = 1 / (1 + exp(-logit_e))                 fp32 (expf, IEEE division)
//   sel_e   = score_e + bias_e                         fp32; a NaN sel counts as -inf
//   top-k   by sel descending, ties to the LOWER expert index (the oracle's stable sort)
//   w_j     = (score_j / (sum_j score_j + 1e-20)) * scale   the sum in selection order, fp32
//
// One warp a row; the arithmetic of a row reads that row alone, so it is the same at every row count (decode == prefill rows).

#include <stdint.h>

#include "common.cuh"
#include "pdl.cuh"

namespace {

constexpr int kMaxE = 512;
constexpr int kMaxK = 16;
constexpr int kPer = kMaxE / 32;

// a before b in selection order
__device__ __forceinline__ bool better(float av, int ai, float bv, int bi) { return av > bv || (av == bv && ai < bi); }

__global__ void __launch_bounds__(128) select_kernel(const float* __restrict__ logits, const float* __restrict__ bias, int* __restrict__ pick,
                                                     float* __restrict__ wts, float* __restrict__ sel_out, int rows, int E, int K,
                                                     float scale) {
    gbp_pdl::pdl_wait();     // PDL: nothing is read or written before the predecessor has completed
    gbp_pdl::pdl_trigger();
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= rows) return;
    const float ninf = __int_as_float(0xff800000);
    float score[kPer], sel[kPer];
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
        const int e = lane + 32 * i;
        score[i] = 0.f;
        sel[i] = ninf;
        if (e < E) {
            const float l = logits[(size_t)row * E + e];
            score[i] = 1.0f / (1.0f + expf(-l));
            const float s = score[i] + bias[e];
            sel[i] = s != s ? ninf : s;
        }
    }
    float ws[kMaxK];
    int we[kMaxK];
    float sum = 0.f;
    unsigned taken = 0u;   // bit i: slot i of this lane is already picked
    for (int j = 0; j < K; ++j) {
        // this lane's best not yet taken (the sentinel loses to any expert, -inf included), then the warp's best: the order is total
        // (value, then index), so exactly one lane holds the winner
        float bv = ninf;
        int bi = 0x7fffffff, bs = -1;
#pragma unroll
        for (int i = 0; i < kPer; ++i) {
            const int e = lane + 32 * i;
            if (e < E && !(taken >> i & 1u) && better(sel[i], e, bv, bi)) {
                bv = sel[i];
                bi = e;
                bs = i;
            }
        }
        float v = bv;
        int id = bi;
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, v, o);
            const int oi = __shfl_xor_sync(0xffffffffu, id, o);
            if (better(ov, oi, v, id)) {
                v = ov;
                id = oi;
            }
        }
        // the owner lane takes it out of the running and broadcasts its score
        float sc = 0.f;
        if (bs >= 0 && id == bi) {
            taken |= 1u << bs;
#pragma unroll
            for (int i = 0; i < kPer; ++i)
                if (i == bs) sc = score[i];
        }
        sc = __shfl_sync(0xffffffffu, sc, id & 31);
        ws[j] = sc;
        we[j] = id;
        sum += sc;
        if (sel_out && lane == 0) sel_out[(size_t)row * K + j] = v;
    }
    if (lane == 0) {
        const float den = sum + 1e-20f;
        for (int j = 0; j < K; ++j) {
            pick[(size_t)row * K + j] = we[j];
            wts[(size_t)row * K + j] = (ws[j] / den) * scale;
        }
    }
}

}  // namespace

// pick [rows, k] i32 (global expert ids, selection order) and wts [rows, k] f32 from logits [rows, E] f32 and bias [E] f32. sel (optional,
// may be null) [rows, k] f32: the selection score of each pick (fixtures check near-ties with it). E <= 512, k <= 16, k <= E.
GB_EXPORT int gb_inkling2_router_select(const void* logits, const void* bias, void* pick, void* wts, void* sel, int rows, int E, int k,
                                        float scale, void* stream) {
    if (rows < 0 || E < 1 || E > kMaxE || k < 1 || k > kMaxK || k > E || !logits || !bias || !pick || !wts) return (int)cudaErrorInvalidValue;
    if (rows == 0) return 0;
    const int warps = 4;
    gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kInk2), select_kernel, dim3((unsigned)((rows + warps - 1) / warps)), dim3(32 * warps), 0,
                        gb_stream(stream), static_cast<const float*>(logits), static_cast<const float*>(bias), static_cast<int*>(pick),
                        static_cast<float*>(wts), static_cast<float*>(sel), rows, E, k, scale);
    return GB_CHECK_LAUNCH();
}
