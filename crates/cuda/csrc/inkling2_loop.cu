// gb-nvcc: --fmad=false
// The loop's message controllers (the port spec 3.4, the numerics notes "Loop messages" and rule 2 and 3): per core layer and stream, on the fp32 destination
// `dest` (the unrounded AttnRes mix) and the fp32 message `msg`:
//
//   pair   = bf16([ dest * rsqrt(mean(dest^2) + 1e-6), msg * rsqrt(mean(msg^2) + 1e-6) ])      [2H]      pair_kernel
//   hdn    = bf16(pair . down^T)                                                                [64]      the bf16 linear (inkling2_linear.cu)
//   gain   = fp32(hdn . W_gain^T), forget = fp32(hdn . W_forget^T)                              [H]       the bf16 linear, fp32 out
//   blend  = (1 - tanh(forget)) * dest + tanh(gain) * msg                                       fp32, no FMA
//   out    = bf16((blend * rsqrt(mean(blend^2) + 1e-6)) * gamma)                                the layer's RMSNorm   blend_kernel
//
// The two kernels here are the pair-norm and the blend fused with the RMSNorm that consumes it; the three GEMVs are the existing bf16 linear
// (the audit's row 33), so the fixed K order of that kernel is the controllers' summation order.
//
// One block a row, thread i the 8 columns 8i..8i+7 (H / 8 threads, H % 256 == 0, H <= 4608). Every sum is a fixed tree: 8 columns in order
// (fmaf), a shfl_xor tree in the warp, then the warps in order. A row reads that row alone: the result is the same at every row count.

#include <stdint.h>

#include "common.cuh"
#include "pdl.cuh"

namespace {

constexpr int kMaxThreads = 576;   // H = 4608
constexpr int kMaxWarps = kMaxThreads / 32;

__device__ __forceinline__ void load8f(const float* p, float (&v)[8]) {
    const float4 a = *reinterpret_cast<const float4*>(p);
    const float4 b = *reinterpret_cast<const float4*>(p + 4);
    v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}

__device__ __forceinline__ void load8b(const __nv_bfloat16* p, float (&v)[8]) {
    const uint4 u = *reinterpret_cast<const uint4*>(p);
    const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(b[i]);
        v[2 * i] = f.x;
        v[2 * i + 1] = f.y;
    }
}

// Sums CNT per-thread values over the block in a fixed order; the totals land in tot[0..CNT).
template <int CNT>
__device__ __forceinline__ void block_sums(const float (&vals)[CNT], float (*red)[2], float* tot) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
#pragma unroll
    for (int v = 0; v < CNT; ++v) {
        float s = vals[v];
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0) red[warp][v] = s;
    }
    __syncthreads();
    if (threadIdx.x < CNT) {
        float s = red[0][threadIdx.x];
        for (int w = 1; w < nw; ++w) s += red[w][threadIdx.x];
        tot[threadIdx.x] = s;
    }
    __syncthreads();
}

__device__ __forceinline__ float sumsq8(const float (&x)[8]) {
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) s = fmaf(x[j], x[j], s);
    return s;
}

// pair [rows, 2H] bf16: the first H columns the normalized dest, the next H the normalized msg.
__global__ void __launch_bounds__(kMaxThreads) pair_kernel(const float* __restrict__ dest, const float* __restrict__ msg,
                                                           __nv_bfloat16* __restrict__ pair, int H, float eps) {
    gbp_pdl::pdl_wait();     // PDL: nothing is read or written before the predecessor has completed
    gbp_pdl::pdl_trigger();
    __shared__ float red[kMaxWarps][2];
    __shared__ float tot[2];
    const int row = blockIdx.x, c0 = 8 * threadIdx.x;
    float d[8], m[8];
    load8f(dest + (size_t)row * H + c0, d);
    load8f(msg + (size_t)row * H + c0, m);
    float vals[2] = {sumsq8(d), sumsq8(m)};
    block_sums<2>(vals, red, tot);
    const float inv_h = 1.0f / (float)H;
    const float rd = 1.0f / sqrtf(tot[0] * inv_h + eps), rm = 1.0f / sqrtf(tot[1] * inv_h + eps);
    __nv_bfloat162 od[4], om[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        od[i] = __floats2bfloat162_rn(d[2 * i] * rd, d[2 * i + 1] * rd);
        om[i] = __floats2bfloat162_rn(m[2 * i] * rm, m[2 * i + 1] * rm);
    }
    __nv_bfloat16* p = pair + (size_t)row * 2 * H;
    *reinterpret_cast<uint4*>(p + c0) = *reinterpret_cast<const uint4*>(od);
    *reinterpret_cast<uint4*>(p + H + c0) = *reinterpret_cast<const uint4*>(om);
}

// blend = (1 - tanh(forget)) * dest + tanh(gain) * msg: each product and the sum an own rounded fp32 operation (no contraction), stored fp32 when
// `blend_out` is given; out = bf16((blend * r) * gamma) with r the RMSNorm factor of the blend row.
__global__ void __launch_bounds__(kMaxThreads) blend_kernel(const float* __restrict__ dest, const float* __restrict__ msg,
                                                            const float* __restrict__ gain, const float* __restrict__ forget,
                                                            const __nv_bfloat16* __restrict__ gamma, __nv_bfloat16* __restrict__ out,
                                                            float* __restrict__ blend_out, int H, int ldo, float eps) {
    gbp_pdl::pdl_wait();     // PDL: nothing is read or written before the predecessor has completed
    gbp_pdl::pdl_trigger();
    __shared__ float red[kMaxWarps][2];
    __shared__ float tot[2];
    const int row = blockIdx.x, c0 = 8 * threadIdx.x;
    float d[8], m[8], g[8], f[8], b[8];
    load8f(dest + (size_t)row * H + c0, d);
    load8f(msg + (size_t)row * H + c0, m);
    load8f(gain + (size_t)row * H + c0, g);
    load8f(forget + (size_t)row * H + c0, f);
#pragma unroll
    for (int j = 0; j < 8; ++j) b[j] = __fadd_rn(__fmul_rn(__fsub_rn(1.0f, tanhf(f[j])), d[j]), __fmul_rn(tanhf(g[j]), m[j]));
    if (blend_out) {
        float4* o = reinterpret_cast<float4*>(blend_out + (size_t)row * H + c0);
        o[0] = make_float4(b[0], b[1], b[2], b[3]);
        o[1] = make_float4(b[4], b[5], b[6], b[7]);
    }
    float vals[1] = {sumsq8(b)};
    block_sums<1>(vals, red, tot);
    const float r = 1.0f / sqrtf(tot[0] * (1.0f / (float)H) + eps);
    float gv[8];
    load8b(gamma + c0, gv);
    __nv_bfloat162 o[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) o[i] = __floats2bfloat162_rn((b[2 * i] * r) * gv[2 * i], (b[2 * i + 1] * r) * gv[2 * i + 1]);
    *reinterpret_cast<uint4*>(out + (size_t)row * ldo + c0) = *reinterpret_cast<const uint4*>(o);
}

bool shape_ok(int rows, int H) { return rows >= 0 && H > 0 && H % 256 == 0 && H / 8 <= kMaxThreads; }

}  // namespace

// pair [rows, 2H] bf16 = bf16([rms(dest), rms(msg)]) from dest, msg f32 [rows, H] (16-byte aligned, rows contiguous).
GB_EXPORT int gb_inkling2_loop_pair(const void* dest, const void* msg, void* pair, int rows, int H, void* stream) {
    if (!shape_ok(rows, H) || !dest || !msg || !pair) return (int)cudaErrorInvalidValue;
    if (rows == 0) return 0;
    gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kInk2), pair_kernel, dim3((unsigned)rows), dim3((unsigned)(H / 8)), 0, gb_stream(stream),
                        static_cast<const float*>(dest), static_cast<const float*>(msg), static_cast<__nv_bfloat16*>(pair), H, 1e-6f);
    return GB_CHECK_LAUNCH();
}

// out [rows, ldo] bf16 = RMSNorm(blend(dest, msg, gain, forget)) with gamma [H] bf16; blend_out (null: not stored) f32 [rows, H] = the blend.
GB_EXPORT int gb_inkling2_loop_blend_norm(const void* dest, const void* msg, const void* gain, const void* forget, const void* gamma, void* out,
                                          void* blend_out, int rows, int H, int ldo, void* stream) {
    if (!shape_ok(rows, H) || ldo < H || ldo % 8 || !dest || !msg || !gain || !forget || !gamma || !out) return (int)cudaErrorInvalidValue;
    if (rows == 0) return 0;
    gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kInk2), blend_kernel, dim3((unsigned)rows), dim3((unsigned)(H / 8)), 0, gb_stream(stream),
                        static_cast<const float*>(dest), static_cast<const float*>(msg), static_cast<const float*>(gain),
                        static_cast<const float*>(forget), static_cast<const __nv_bfloat16*>(gamma), static_cast<__nv_bfloat16*>(out),
                        static_cast<float*>(blend_out), H, ldo, 1e-6f);
    return GB_CHECK_LAUNCH();
}
