// gb-nvcc: --fmad=false
// Inkling 2's block attention residual mix fused with the following RMSNorm (the port spec §3.2, the numerics notes rounding table), one launch for
// Q = 1..3 pseudo-queries (a global layer's q/k/v inputs share the sources):
//
//   x_n   = fp32(src_n)                               n < N (<= 9); the last source + addend when given: fp32(P) + fp32(a), rounded to
//                                                     fp32 once and never to bf16 (the P + a of a non-boundary MLP mix)
//   rho_n = 1 / sqrt(sum(x_n^2) / H + 1e-6)
//   l_qn  = (q'_q . x_n) * rho_n                      q' the fp32 query pre-scaled by fp32(H^-1/2) at load (U10)
//   p_qn  = exp(l_qn - max_n l_qn) / sum_n exp(...)
//   m_q   = sum_n (p_qn * rho_n) * x_n                fmaf chain over n ascending, from 0
//   out_q = bf16((m_q * (1 / sqrt(sum(m_q^2) / H + 1e-6))) * gamma_q)
//
// One block a row, thread i the 8 columns 8i..8i+7 (H / 8 threads). Every sum is a fixed tree: 8 columns in order, a shfl_xor tree in the
// warp, then the warps in order. A row reads that row alone: the result is the same at every row count and in every batch.

#include <stdint.h>

#include "common.cuh"
#include "pdl.cuh"

namespace {

constexpr int kMaxN = 9;
constexpr int kMaxQ = 3;
constexpr int kMaxThreads = 576;   // H = 4608
constexpr int kMaxWarps = kMaxThreads / 32;
constexpr int kVals = kMaxN + kMaxQ * kMaxN;

struct MixArgs {
    const __nv_bfloat16* src[kMaxN];
    const __nv_bfloat16* addend;   // null: none
    const float* q;                // [Q, H]
    const __nv_bfloat16* gamma[kMaxQ];
    __nv_bfloat16* out[kMaxQ];     // [rows, ldo]
    int n, nq, H, lds, ldo;
};

__device__ __forceinline__ void load8(const __nv_bfloat16* p, float (&v)[8]) {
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
__device__ __forceinline__ void block_sums(const float (&vals)[CNT], float (*red)[kVals], float* tot) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
#pragma unroll
    for (int v = 0; v < CNT; ++v) {
        float s = vals[v];
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0) red[warp][v] = s;
    }
    __syncthreads();
    // a block narrower than CNT strides: every total is written whatever the width (the sum order over warps is the same)
    for (int i = threadIdx.x; i < CNT; i += blockDim.x) {
        float s = red[0][i];
        for (int w = 1; w < nw; ++w) s += red[w][i];
        tot[i] = s;
    }
    __syncthreads();
}

// N sources and Q queries as template parameters: every per-thread array is indexed by constants (registers, no local memory).
template <int N, int Q>
__global__ void __launch_bounds__(kMaxThreads) mix_kernel(MixArgs a) {
    gbp_pdl::pdl_wait();     // PDL: nothing is read or written before the predecessor has completed
    gbp_pdl::pdl_trigger();
    __shared__ float red[kMaxWarps][kVals];
    __shared__ float tot[kVals];
    const int row = blockIdx.x, c0 = 8 * threadIdx.x;
    const float inv_h = 1.0f / (float)a.H;
    float x[N][8];
#pragma unroll
    for (int n = 0; n < N; ++n) load8(a.src[n] + (size_t)row * a.lds + c0, x[n]);
    if (a.addend) {
        float ad[8];
        load8(a.addend + (size_t)row * a.lds + c0, ad);
#pragma unroll
        for (int j = 0; j < 8; ++j) x[N - 1][j] = x[N - 1][j] + ad[j];
    }
    // per-thread partials: sum x_n^2 (N values), then q_q . x_n (Q * N values)
    float vals[N + Q * N];
#pragma unroll
    for (int n = 0; n < N; ++n) {
        float s = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) s = fmaf(x[n][j], x[n][j], s);
        vals[n] = s;
    }
#pragma unroll
    for (int q = 0; q < Q; ++q) {
        float qv[8];
        const float4 q0 = *reinterpret_cast<const float4*>(a.q + (size_t)q * a.H + c0);
        const float4 q1 = *reinterpret_cast<const float4*>(a.q + (size_t)q * a.H + c0 + 4);
        qv[0] = q0.x; qv[1] = q0.y; qv[2] = q0.z; qv[3] = q0.w; qv[4] = q1.x; qv[5] = q1.y; qv[6] = q1.z; qv[7] = q1.w;
#pragma unroll
        for (int n = 0; n < N; ++n) {
            float s = 0.f;
#pragma unroll
            for (int j = 0; j < 8; ++j) s = fmaf(qv[j], x[n][j], s);
            vals[N + q * N + n] = s;
        }
    }
    block_sums<N + Q * N>(vals, red, tot);
    float rho[N];
#pragma unroll
    for (int n = 0; n < N; ++n) rho[n] = 1.0f / sqrtf(tot[n] * inv_h + 1e-6f);
    float m[Q][8];
    float ssq[Q];
#pragma unroll
    for (int q = 0; q < Q; ++q) {
        float l[N], mx = __int_as_float(0xff800000);
#pragma unroll
        for (int n = 0; n < N; ++n) {
            l[n] = tot[N + q * N + n] * rho[n];
            mx = fmaxf(mx, l[n]);
        }
        float den = 0.f;
#pragma unroll
        for (int n = 0; n < N; ++n) {
            l[n] = expf(l[n] - mx);
            den += l[n];
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) m[q][j] = 0.f;
#pragma unroll
        for (int n = 0; n < N; ++n) {
            const float c = (l[n] / den) * rho[n];
#pragma unroll
            for (int j = 0; j < 8; ++j) m[q][j] = fmaf(c, x[n][j], m[q][j]);
        }
        float s = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) s = fmaf(m[q][j], m[q][j], s);
        ssq[q] = s;
    }
    block_sums<Q>(ssq, red, tot);
#pragma unroll
    for (int q = 0; q < Q; ++q) {
        const float r = 1.0f / sqrtf(tot[q] * inv_h + 1e-6f);
        float gv[8];
        load8(a.gamma[q] + c0, gv);
        __nv_bfloat162 o[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) o[i] = __floats2bfloat162_rn((m[q][2 * i] * r) * gv[2 * i], (m[q][2 * i + 1] * r) * gv[2 * i + 1]);
        *reinterpret_cast<uint4*>(a.out[q] + (size_t)row * a.ldo + c0) = *reinterpret_cast<const uint4*>(o);
    }
}

template <int N>
int launch_n(const MixArgs& a, int rows, cudaStream_t st) {
    const dim3 grid((unsigned)rows), block((unsigned)(a.H / 8));
    switch (a.nq) {
        case 1: gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kInk2), mix_kernel<N, 1>, grid, block, 0, st, a); break;
        case 2: gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kInk2), mix_kernel<N, 2>, grid, block, 0, st, a); break;
        default: gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kInk2), mix_kernel<N, 3>, grid, block, 0, st, a); break;
    }
    return GB_CHECK_LAUNCH();
}


// ---- the raw (fp32, no norm) mix: the loop's message mix and the controllers' `dest` -----------------------------------------------------
// m_q = sum_n (p_qn * rho_n) * x_n, stored fp32 and unrounded (the numerics notes: a message and a controller's destination are fp32 values that
// reach the pair-norm / blend as they are). The arithmetic up to m_q is the normed kernel's, line for line (same sums, same trees); only the
// tail differs (no RMSNorm, no gamma, an fp32 store). A separate kernel, so the normed one the Small runs is untouched.
constexpr int kMaxQRaw = 4;      // the loop message mix: q, k, v, mlp
constexpr int kMaxNRaw = 5;      // sources a mix has at most (the port spec A.13)
static_assert(kMaxNRaw + kMaxQRaw * kMaxNRaw <= kVals, "the raw mix's partial sums fit the shared reduction arrays");

struct MixRawArgs {
    const __nv_bfloat16* src[kMaxNRaw];
    const __nv_bfloat16* addend;   // null: none
    const float* q;                // [Q, H]
    float* out[kMaxQRaw];          // [rows, ldo]
    int n, nq, H, lds, ldo;
};

template <int N, int Q>
__global__ void __launch_bounds__(kMaxThreads) mix_raw_kernel(MixRawArgs a) {
    gbp_pdl::pdl_wait();     // PDL: nothing is read or written before the predecessor has completed
    gbp_pdl::pdl_trigger();
    __shared__ float red[kMaxWarps][kVals];
    __shared__ float tot[kVals];
    const int row = blockIdx.x, c0 = 8 * threadIdx.x;
    const float inv_h = 1.0f / (float)a.H;
    float x[N][8];
#pragma unroll
    for (int n = 0; n < N; ++n) load8(a.src[n] + (size_t)row * a.lds + c0, x[n]);
    if (a.addend) {
        float ad[8];
        load8(a.addend + (size_t)row * a.lds + c0, ad);
#pragma unroll
        for (int j = 0; j < 8; ++j) x[N - 1][j] = x[N - 1][j] + ad[j];
    }
    float vals[N + Q * N];
#pragma unroll
    for (int n = 0; n < N; ++n) {
        float s = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) s = fmaf(x[n][j], x[n][j], s);
        vals[n] = s;
    }
#pragma unroll
    for (int q = 0; q < Q; ++q) {
        float qv[8];
        const float4 q0 = *reinterpret_cast<const float4*>(a.q + (size_t)q * a.H + c0);
        const float4 q1 = *reinterpret_cast<const float4*>(a.q + (size_t)q * a.H + c0 + 4);
        qv[0] = q0.x; qv[1] = q0.y; qv[2] = q0.z; qv[3] = q0.w; qv[4] = q1.x; qv[5] = q1.y; qv[6] = q1.z; qv[7] = q1.w;
#pragma unroll
        for (int n = 0; n < N; ++n) {
            float s = 0.f;
#pragma unroll
            for (int j = 0; j < 8; ++j) s = fmaf(qv[j], x[n][j], s);
            vals[N + q * N + n] = s;
        }
    }
    block_sums<N + Q * N>(vals, red, tot);
    float rho[N];
#pragma unroll
    for (int n = 0; n < N; ++n) rho[n] = 1.0f / sqrtf(tot[n] * inv_h + 1e-6f);
#pragma unroll
    for (int q = 0; q < Q; ++q) {
        float l[N], mx = __int_as_float(0xff800000);
#pragma unroll
        for (int n = 0; n < N; ++n) {
            l[n] = tot[N + q * N + n] * rho[n];
            mx = fmaxf(mx, l[n]);
        }
        float den = 0.f;
#pragma unroll
        for (int n = 0; n < N; ++n) {
            l[n] = expf(l[n] - mx);
            den += l[n];
        }
        float m[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) m[j] = 0.f;
#pragma unroll
        for (int n = 0; n < N; ++n) {
            const float c = (l[n] / den) * rho[n];
#pragma unroll
            for (int j = 0; j < 8; ++j) m[j] = fmaf(c, x[n][j], m[j]);
        }
        float4* o = reinterpret_cast<float4*>(a.out[q] + (size_t)row * a.ldo + c0);
        o[0] = make_float4(m[0], m[1], m[2], m[3]);
        o[1] = make_float4(m[4], m[5], m[6], m[7]);
    }
}

template <int N>
int launch_raw_n(const MixRawArgs& a, int rows, cudaStream_t st) {
    const dim3 grid((unsigned)rows), block((unsigned)(a.H / 8));
    switch (a.nq) {
        case 1: gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kInk2), mix_raw_kernel<N, 1>, grid, block, 0, st, a); break;
        case 2: gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kInk2), mix_raw_kernel<N, 2>, grid, block, 0, st, a); break;
        case 3: gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kInk2), mix_raw_kernel<N, 3>, grid, block, 0, st, a); break;
        default: gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kInk2), mix_raw_kernel<N, 4>, grid, block, 0, st, a); break;
    }
    return GB_CHECK_LAUNCH();
}

}  // namespace

// out[q] [rows, ldo] bf16 = the mix of src[0..n) (each [rows, lds] bf16; addend, when not null, [rows, lds] bf16 added to the LAST source in
// fp32) under query q [nq, H] fp32 (pre-scaled), normed with gamma[q] [H] bf16. 1 <= n <= 9, 1 <= nq <= 3, H % 256 == 0, H <= 4608,
// lds and ldo multiples of 8. Pointers are passed by value (graph capture bakes them).
GB_EXPORT int gb_inkling2_mix(const void* const* src, int n, const void* addend, const void* q, int nq, const void* const* gamma,
                              void* const* out, int rows, int H, int lds, int ldo, void* stream) {
    if (rows < 0 || n < 1 || n > kMaxN || nq < 1 || nq > kMaxQ || H <= 0 || H % 256 || H / 8 > kMaxThreads || lds < H || lds % 8 ||
        ldo < H || ldo % 8 || !src || !q || !gamma || !out)
        return (int)cudaErrorInvalidValue;
    MixArgs a{};
    for (int i = 0; i < n; ++i) {
        if (!src[i]) return (int)cudaErrorInvalidValue;
        a.src[i] = static_cast<const __nv_bfloat16*>(src[i]);
    }
    for (int i = 0; i < nq; ++i) {
        if (!gamma[i] || !out[i]) return (int)cudaErrorInvalidValue;
        a.gamma[i] = static_cast<const __nv_bfloat16*>(gamma[i]);
        a.out[i] = static_cast<__nv_bfloat16*>(out[i]);
    }
    a.addend = static_cast<const __nv_bfloat16*>(addend);
    a.q = static_cast<const float*>(q);
    a.n = n;
    a.nq = nq;
    a.H = H;
    a.lds = lds;
    a.ldo = ldo;
    if (rows == 0) return 0;
    cudaStream_t st = gb_stream(stream);
    switch (n) {
        case 1: return launch_n<1>(a, rows, st);
        case 2: return launch_n<2>(a, rows, st);
        case 3: return launch_n<3>(a, rows, st);
        case 4: return launch_n<4>(a, rows, st);
        case 5: return launch_n<5>(a, rows, st);
        case 6: return launch_n<6>(a, rows, st);
        case 7: return launch_n<7>(a, rows, st);
        case 8: return launch_n<8>(a, rows, st);
        default: return launch_n<9>(a, rows, st);
    }
}

// out[q] [rows, ldo] f32 = the unrounded mix of src[0..n) under query q [nq, H] fp32 (pre-scaled): no norm, no gamma. 1 <= n <= 5,
// 1 <= nq <= 4, H % 256 == 0, H <= 4608, lds % 8 == 0, ldo % 8 == 0 (the f32 rows are written in 16-byte pieces: out 16-byte aligned).
GB_EXPORT int gb_inkling2_mix_raw(const void* const* src, int n, const void* addend, const void* q, int nq, void* const* out, int rows,
                                  int H, int lds, int ldo, void* stream) {
    if (rows < 0 || n < 1 || n > kMaxNRaw || nq < 1 || nq > kMaxQRaw || H <= 0 || H % 256 || H / 8 > kMaxThreads || lds < H || lds % 8 ||
        ldo < H || ldo % 8 || !src || !q || !out)
        return (int)cudaErrorInvalidValue;
    MixRawArgs a{};
    for (int i = 0; i < n; ++i) {
        if (!src[i]) return (int)cudaErrorInvalidValue;
        a.src[i] = static_cast<const __nv_bfloat16*>(src[i]);
    }
    for (int i = 0; i < nq; ++i) {
        if (!out[i]) return (int)cudaErrorInvalidValue;
        a.out[i] = static_cast<float*>(out[i]);
    }
    a.addend = static_cast<const __nv_bfloat16*>(addend);
    a.q = static_cast<const float*>(q);
    a.n = n;
    a.nq = nq;
    a.H = H;
    a.lds = lds;
    a.ldo = ldo;
    if (rows == 0) return 0;
    cudaStream_t st = gb_stream(stream);
    switch (n) {
        case 1: return launch_raw_n<1>(a, rows, st);
        case 2: return launch_raw_n<2>(a, rows, st);
        case 3: return launch_raw_n<3>(a, rows, st);
        case 4: return launch_raw_n<4>(a, rows, st);
        default: return launch_raw_n<5>(a, rows, st);
    }
}
