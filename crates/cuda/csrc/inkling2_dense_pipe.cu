// gb-nvcc: --expt-relaxed-constexpr
// The Mini's dense EXL3 prefill path (6-bit mul1 tensors, 64-row groups, 4 warps a block), LAB build: a bit-exact replica of exl3_big.cu's rotation and
// GEMM kernels with switches that take one part of the work out (garbage outputs on purpose), to see where a chunk's dense time goes.
// Compiled with the flags of exl3_big.cu (no --fmad=false) so that `finish` compiles as it does there.

#include <stdint.h>

#include "common.cuh"
#include "exl3_grouped.cuh"

using namespace gbx;
using namespace gbp;

namespace {

constexpr int kK2 = 12, kCB = 2, kWK = 4, kNT = 4, kH = 2, kJN = 4;
constexpr int kTW = tile_words<kK2>();

enum : int { F_NOMMA = 1, F_NOREDUCE = 2, F_ASAME = 4, F_BSAME = 8, F_NODECODE = 16, F_NOLOOP = 32, F_NOSYNC = 64, F_NOTRMW = 128, F_NOCP = 256 };

__device__ __forceinline__ void load4(const void* p, int dtype, size_t i, float (&v)[4]) {
    if (dtype == 2) {
        const float4 u = *reinterpret_cast<const float4*>(static_cast<const float*>(p) + i);
        v[0] = u.x; v[1] = u.y; v[2] = u.z; v[3] = u.w;
    } else if (dtype == 1) {
        const uint2 u = *reinterpret_cast<const uint2*>(static_cast<const __nv_bfloat16*>(p) + i);
        const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
    } else {
        const uint2 u = *reinterpret_cast<const uint2*>(static_cast<const half*>(p) + i);
        const float2 a = __half22float2(*reinterpret_cast<const half2*>(&u.x));
        const float2 b = __half22float2(*reinterpret_cast<const half2*>(&u.y));
        v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
    }
}

__device__ __forceinline__ void store4(void* p, int dtype, size_t i, const float (&v)[4]) {
    if (dtype == 2) {
        *reinterpret_cast<float4*>(static_cast<float*>(p) + i) = make_float4(v[0], v[1], v[2], v[3]);
    } else if (dtype == 1) {
        __nv_bfloat162 a = __floats2bfloat162_rn(v[0], v[1]), b = __floats2bfloat162_rn(v[2], v[3]);
        uint2 u;
        u.x = *reinterpret_cast<uint32_t*>(&a);
        u.y = *reinterpret_cast<uint32_t*>(&b);
        *reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(p) + i) = u;
    } else {
        half2 a = __floats2half2_rn(v[0], v[1]), b = __floats2half2_rn(v[2], v[3]);
        uint2 u;
        u.x = *reinterpret_cast<uint32_t*>(&a);
        u.y = *reinterpret_cast<uint32_t*>(&b);
        *reinterpret_cast<uint2*>(static_cast<half*>(p) + i) = u;
    }
}

__device__ __forceinline__ void finish(float (&v)[4], int lane, const half* svh, const half* bias, int col) {
    fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = v[j] * HAD_SCALE * __half2float(__ldg(svh + col + j));
        if (bias) v[j] += __half2float(__ldg(bias + col + j));
    }
}

// exl3_big.cu's rot_in_frag_kernel, verbatim.
__global__ void __launch_bounds__(128) rot_kernel(const void* __restrict__ x, int x_dtype, const half* __restrict__ suh, uint32_t* __restrict__ xf, int K,
                                                  int M) {
    const int blk = blockIdx.y * 4 + (threadIdx.x >> 5), row = blockIdx.x, lane = threadIdx.x & 31;
    if (blk * 128 >= K) return;
    const int k = blk * 128 + 4 * lane;
    float v[4], s[4];
    load4(x, x_dtype, (size_t)min(row, M - 1) * K + k, v);
    load4(suh, 0, k, s);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= s[j];
    fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
    const half2 pair[2] = {__floats2half2_rn(v[0], v[1]), __floats2half2_rn(v[2], v[3])};
    const int mt = row >> 4, g = row & 7, rh = (row >> 3) & 1, KT = K >> 4;
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int col = k + 2 * q, kt = col >> 4, kk = col & 15;
        xf[(((size_t)mt * KT + kt) * 32 + g * 4 + ((kk & 7) >> 1)) * 4 + 2 * (kk >> 3) + rh] = *reinterpret_cast<const uint32_t*>(&pair[q]);
    }
}

// exl3_grouped.cuh's ksweep with the lab switches (FL = 0 is the header's, instruction for instruction as far as the source goes).
template <int PD, int AP, int FL>
__device__ __forceinline__ void ksweep_x(float (&acc)[kNT][kJN][2][4], const uint32_t* tile, long long stride_k, const uint32_t* const (&xp)[kNT], int kt0,
                                         int per_warp, int nt, int lane, bool prev) {
    constexpr int TW = kTW;
    constexpr int LW = lane_words<kK2>();
    constexpr int SR = step_regs<kK2, kJN>();
    constexpr int RD = PD + 1;
    uint32_t ring[RD][SR];
    uint4 anx[AP ? kNT : 1];
    int lane_word = 0, lane_offset = 0;
    lane_start<kK2>(lane, lane_word, lane_offset);
    const long long sk = (FL & F_BSAME) ? 0 : stride_k;
#pragma unroll
    for (int d = 0; d < PD; ++d)
        if (d < per_warp) load_step<kK2, kJN>(tile + (size_t)d * sk, lane, ring[d]);
    if constexpr (AP) {
#pragma unroll
        for (int p = 0; p < kNT; ++p)
            if (p < nt) anx[p] = __ldg(reinterpret_cast<const uint4*>(xp[p] + (size_t)((FL & F_ASAME) ? 0 : kt0) * 128));
    }
#pragma unroll 1
    for (int i = 0; i < per_warp; ++i) {
        const int kt = (FL & F_ASAME) ? 0 : kt0 + i;
        uint32_t a[kNT][4];
#pragma unroll
        for (int p = 0; p < kNT; ++p) {
            if (p < nt) {
                uint4 v;
                if constexpr (AP) v = anx[p];
                else v = __ldg(reinterpret_cast<const uint4*>(xp[p] + (size_t)kt * 128));
                a[p][0] = v.x; a[p][1] = v.y; a[p][2] = v.z; a[p][3] = v.w;
            }
        }
        if constexpr (AP) {
            if (i + 1 < per_warp) {
#pragma unroll
                for (int p = 0; p < kNT; ++p)
                    if (p < nt) anx[p] = __ldg(reinterpret_cast<const uint4*>(xp[p] + (size_t)((FL & F_ASAME) ? 0 : kt + 1) * 128));
            }
        }
        if (i + PD < per_warp) load_step<kK2, kJN>(tile + (size_t)(i + PD) * sk, lane, ring[PD]);
#pragma unroll
        for (int j = 0; j < kJN; ++j) {
            uint32_t w[LW];
            step_lane_words<kK2, kJN>(ring[0], j, lane, prev, w);
            uint32_t b0[2], b1[2];
            if constexpr (FL & F_NODECODE) {
                b0[0] = w[0]; b0[1] = w[1]; b1[0] = w[2]; b1[1] = w[0] ^ w[1];
            } else {
                decode_lane_at<kK2, kCB>(w, lane_offset, b0, b1);
            }
#pragma unroll
            for (int p = 0; p < kNT; ++p) {
                if (p < nt) {
                    if constexpr (FL & F_NOMMA) {
                        acc[p][j][0][0] += __uint_as_float((a[p][0] ^ b0[0]) & 0x3fffffffu);
                        acc[p][j][1][1] += __uint_as_float((a[p][1] ^ b1[1]) & 0x3fffffffu);
                    } else {
                        mma16816(acc[p][j][0], a[p], b0);
                        mma16816(acc[p][j][1], a[p], b1);
                    }
                }
            }
        }
#pragma unroll
        for (int d = 0; d < PD; ++d)
#pragma unroll
            for (int q = 0; q < SR; ++q) ring[d][q] = ring[d + 1][q];
    }
}

template <int PD, int AP, int FL>
__device__ __forceinline__ void group_sums_x(const uint32_t* tiles, long long stride_k, const uint32_t* const (&xp)[kNT], int per_warp, int SK, int nt,
                                             float* red, float* stage, int tt) {
    const int warp = tt >> 5, lane = tt & 31;
    const int g = lane >> 2, t = lane & 3;
    const bool prev = lane_prev<kK2>(lane);
    for (int split = 0; split < SK; ++split) {
        const int kt0 = split * (per_warp * kWK) + warp * per_warp;
#pragma unroll 1
        for (int hh = 0; hh < kH; ++hh) {
            float acc[kNT][kJN][2][4];
#pragma unroll
            for (int p = 0; p < kNT; ++p)
#pragma unroll
                for (int i = 0; i < kJN; ++i)
#pragma unroll
                    for (int h = 0; h < 2; ++h)
#pragma unroll
                        for (int c = 0; c < 4; ++c) acc[p][i][h][c] = 0.f;
            ksweep_x<PD, AP, FL>(acc, tiles + (size_t)kt0 * stride_k + (size_t)(hh * kJN) * kTW, stride_k, xp, kt0, per_warp, nt, lane, prev);
            if constexpr (FL & F_NOREDUCE) {
                float s = 0.f;
#pragma unroll
                for (int p = 0; p < kNT; ++p)
#pragma unroll
                    for (int i = 0; i < kJN; ++i)
#pragma unroll
                        for (int h = 0; h < 2; ++h)
#pragma unroll
                            for (int c = 0; c < 4; ++c) s += acc[p][i][h][c];
                stage[(tt * 2 + hh) % (16 * kNT * 128)] = s;
                __syncthreads();
            } else {
                reduce_sweep<kWK, kNT, kJN>(acc, red, stage, hh, split == 0, nt, warp, g, t, tt);
            }
        }
    }
    __syncthreads();
}

template <int PD, int AP, int FL>
__global__ void __launch_bounds__(kWK * 32, 1) gemm_kernel(const uint32_t* __restrict__ xf, const uint32_t* __restrict__ T, const half* __restrict__ svh,
                                                           const half* __restrict__ bias, void* __restrict__ y, int y_dtype, int M, int K, int N, int SK) {
    constexpr int RC = (8 / kH) * 16;
    extern __shared__ __align__(16) float smem[];
    float* red = smem;
    float* stage = smem + kWK * 8 * RC;
    const int m0 = blockIdx.y * 16 * kNT, nb = blockIdx.x;
    const int nt = min(kNT, (M - m0 + 15) >> 4);
    const int rows = min(16 * nt, M - m0);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int KT = K >> 4;
    const uint32_t* xp[kNT];
#pragma unroll
    for (int p = 0; p < kNT; ++p) xp[p] = xf + (size_t)((m0 >> 4) + (p < nt ? p : 0)) * KT * 128 + lane * 4;
    group_sums_x<PD, AP, FL>(T + (size_t)nb * 8 * kTW, (long long)(N >> 4) * kTW, xp, (FL & F_NOLOOP) ? 0 : KT / SK / kWK, SK, nt, red, stage, threadIdx.x);
    const int col0 = nb * 128;
    for (int r = warp; r < rows; r += kWK) {
        const float4 u = *reinterpret_cast<const float4*>(stage + r * 128 + 4 * lane);
        float v[4] = {u.x, u.y, u.z, u.w};
        finish(v, lane, svh, bias, col0 + 4 * lane);
        store4(y, y_dtype, (size_t)(m0 + r) * N + col0 + 4 * lane, v);
    }
}

struct Plan { int sk, wk; };

Plan plan_for(int k, int n) {
    const int blocks = 192, min_tiles = 8;
    const int kt = k / 16, nb = n / 128;
    int sk = 1, wk = nb >= 64 ? 8 : 4;
    if (nb < 64) {
        while (nb * sk < blocks && sk < 64) sk *= 2;
    }
    while ((wk > 4 || sk > 1) && (kt % (sk * wk) || kt / (sk * wk) < min_tiles)) {
        if (wk > 4) wk = 4;
        else if (sk > 1) sk /= 2;
        else break;
    }
    return {sk, wk};
}

template <int PD, int AP, int FL>
int launch_gemm(const uint32_t* xf, const uint32_t* T, const half* svh, const half* bias, void* y, int y_dtype, int M, int K, int N, int SK, cudaStream_t st) {
    constexpr int RC = (8 / kH) * 16;
    const size_t smem = ((size_t)kWK * 8 * RC + (size_t)16 * kNT * 128) * sizeof(float);
    const dim3 grid((unsigned)(N / 128), (unsigned)((M + 16 * kNT - 1) / (16 * kNT)));
    gemm_kernel<PD, AP, FL><<<grid, kWK * 32, smem, st>>>(xf, T, svh, bias, y, y_dtype, M, K, N, SK);
    return GB_CHECK_LAUNCH();
}


// ---------------------------------------------------------------------------------------------------------------------------------
// Warp-owned columns: a warp owns JNW 16-column tiles of the strip and runs the whole K itself, so the decode plan's 16 chains (SK splits x 4 warps,
// each `per_warp` k tiles from a fresh zero) are added in registers in the decode kernel's order, (((c0 + c1) + c2) + c3) per split and then split
// after split, with no cross-warp reduction through shared memory. A chain, an addition and the fragments are the old kernel's.
template <int JNW, int PD, int AP>
__device__ __forceinline__ void w_epilogue_rows(const float* stage, int rows, int warp, int nwarp, int lane, const half* svh, const half* bias, void* y,
                                                int y_dtype, int m0, int N, int col0) {
    for (int r = warp; r < rows; r += nwarp) {
        const float4 u = *reinterpret_cast<const float4*>(stage + r * 128 + 4 * lane);
        float v[4] = {u.x, u.y, u.z, u.w};
        finish(v, lane, svh, bias, col0 + 4 * lane);
        store4(y, y_dtype, (size_t)(m0 + r) * N + col0 + 4 * lane, v);
    }
}

template <int JNW, int PD, int AP, int MINB, int FL>
__global__ void __launch_bounds__(8 / JNW * 32, MINB) w_kernel(const uint32_t* __restrict__ xf, const uint32_t* __restrict__ T, const half* __restrict__ svh,
                                                              const half* __restrict__ bias, void* __restrict__ y, int y_dtype, int M, int K, int N,
                                                              int SK) {
    constexpr int NWARP = 8 / JNW;
    constexpr int TW = kTW, LW = lane_words<kK2>(), SR = step_regs<kK2, JNW>();
    extern __shared__ __align__(16) float smem[];
    float* stage = smem;                                      // 16 * kNT * 128 floats
    const int m0 = blockIdx.y * 16 * kNT, nb = blockIdx.x;
    const int nt = min(kNT, (M - m0 + 15) >> 4);
    const int rows = min(16 * nt, M - m0);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int KT = K >> 4;
    const int per_warp = KT / SK / kWK;
    const uint32_t* xp[kNT];
#pragma unroll
    for (int p = 0; p < kNT; ++p) xp[p] = xf + (size_t)((m0 >> 4) + (p < nt ? p : 0)) * KT * 128 + lane * 4;
    const long long stride_k = (long long)(N >> 4) * TW;
    const uint32_t* tile = T + (size_t)nb * 8 * TW + (size_t)(warp * JNW) * TW;
    const bool prev = lane_prev<kK2>(lane);
    int lane_word = 0, lane_offset = 0;
    lane_start<kK2>(lane, lane_word, lane_offset);
    (void)lane_word;

    uint32_t ring[PD + 1][SR];
#pragma unroll
    for (int d = 0; d < PD; ++d) load_step<kK2, JNW>(tile + (size_t)d * stride_k, lane, ring[d]);
    uint4 anx[AP ? kNT : 1];
    if constexpr (AP) {
#pragma unroll
        for (int p = 0; p < kNT; ++p)
            if (p < nt) anx[p] = __ldg(reinterpret_cast<const uint4*>(xp[p]));
    }
    float Z[kNT][JNW][2][4];
    int kt = 0;
#pragma unroll 1
    for (int s = 0; s < SK; ++s) {
#pragma unroll 1
        for (int w = 0; w < kWK; ++w) {
            float acc[kNT][JNW][2][4];
#pragma unroll
            for (int p = 0; p < kNT; ++p)
#pragma unroll
                for (int i = 0; i < JNW; ++i)
#pragma unroll
                    for (int h = 0; h < 2; ++h)
#pragma unroll
                        for (int c = 0; c < 4; ++c) acc[p][i][h][c] = 0.f;
#pragma unroll 1
            for (int i = 0; i < per_warp; ++i, ++kt) {
                uint32_t a[kNT][4];
#pragma unroll
                for (int p = 0; p < kNT; ++p) {
                    if (p < nt) {
                        uint4 v;
                        if constexpr (AP) v = anx[p];
                        else v = __ldg(reinterpret_cast<const uint4*>(xp[p] + (size_t)((FL & F_ASAME) ? 0 : kt) * 128));
                        a[p][0] = v.x; a[p][1] = v.y; a[p][2] = v.z; a[p][3] = v.w;
                    }
                }
                if constexpr (AP) {
                    if (kt + 1 < KT) {
#pragma unroll
                        for (int p = 0; p < kNT; ++p)
                            if (p < nt) anx[p] = __ldg(reinterpret_cast<const uint4*>(xp[p] + (size_t)((FL & F_ASAME) ? 0 : (kt + 1)) * 128));
                    }
                }
                if (kt + PD < KT) load_step<kK2, JNW>(tile + (size_t)((FL & F_BSAME) ? 0 : (kt + PD)) * stride_k, lane, ring[PD]);
#pragma unroll
                for (int j = 0; j < JNW; ++j) {
                    uint32_t wd[LW];
                    step_lane_words<kK2, JNW>(ring[0], j, lane, prev, wd);
                    uint32_t b0[2], b1[2];
                    decode_lane_at<kK2, kCB>(wd, lane_offset, b0, b1);
#pragma unroll
                    for (int p = 0; p < kNT; ++p) {
                        if (p < nt) {
                            mma16816(acc[p][j][0], a[p], b0);
                            mma16816(acc[p][j][1], a[p], b1);
                        }
                    }
                }
#pragma unroll
                for (int d = 0; d < PD; ++d)
#pragma unroll
                    for (int q = 0; q < SR; ++q) ring[d][q] = ring[d + 1][q];
            }
            if (w == 0) {
#pragma unroll
                for (int p = 0; p < kNT; ++p)
#pragma unroll
                    for (int i = 0; i < JNW; ++i)
#pragma unroll
                        for (int h = 0; h < 2; ++h)
#pragma unroll
                            for (int c = 0; c < 4; ++c) Z[p][i][h][c] = acc[p][i][h][c];
            } else {
#pragma unroll
                for (int p = 0; p < kNT; ++p)
#pragma unroll
                    for (int i = 0; i < JNW; ++i)
#pragma unroll
                        for (int h = 0; h < 2; ++h)
#pragma unroll
                            for (int c = 0; c < 4; ++c) Z[p][i][h][c] += acc[p][i][h][c];
            }
        }
        // the split's sum joins the running sum over the splits in the strip's fp32 tile
#pragma unroll
        for (int p = 0; p < kNT; ++p) {
            if (p >= nt) break;
#pragma unroll
            for (int i = 0; i < JNW; ++i)
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int half_ = 0; half_ < 2; ++half_) {
                        float2* dst = reinterpret_cast<float2*>(stage + (16 * p + 8 * half_ + g) * 128 + (warp * JNW + i) * 16 + h * 8 + 2 * t);
                        float2 z = make_float2(Z[p][i][h][2 * half_], Z[p][i][h][2 * half_ + 1]);
                        if (s > 0) {
                            const float2 d = *dst;
                            z.x = d.x + z.x;
                            z.y = d.y + z.y;
                        }
                        *dst = z;
                    }
        }
    }
    __syncthreads();
    w_epilogue_rows<JNW, PD, AP>(stage, rows, warp, NWARP, lane, svh, bias, y, y_dtype, m0, N, nb * 128);
}

template <int JNW, int PD, int AP, int MINB, int FL = 0>
int launch_w(const uint32_t* xf, const uint32_t* T, const half* svh, const half* bias, void* y, int y_dtype, int M, int K, int N, int SK, cudaStream_t st) {
    const size_t smem = (size_t)16 * kNT * 128 * sizeof(float);
    const dim3 grid((unsigned)(N / 128), (unsigned)((M + 16 * kNT - 1) / (16 * kNT)));
    w_kernel<JNW, PD, AP, MINB, FL><<<grid, 8 / JNW * 32, smem, st>>>(xf, T, svh, bias, y, y_dtype, M, K, N, SK);
    return GB_CHECK_LAUNCH();
}


// LAB: every block streams the buffer `reps` times from a block-dependent start (L2 read bandwidth when the buffer fits L2).
__global__ void __launch_bounds__(256) l2read_kernel(const uint4* __restrict__ buf, size_t nvec, int reps, uint32_t* __restrict__ out) {
    uint32_t sink = 0;
    const size_t start = ((size_t)blockIdx.x * 7919u * 256u) % nvec;
    for (int r = 0; r < reps; ++r) {
        for (size_t i = threadIdx.x; i < nvec; i += 256) {
            const uint4 v = __ldg(buf + (start + i) % nvec);
            sink ^= v.x ^ v.y ^ v.z ^ v.w;
        }
    }
    if (sink == 0x9e3779b9u) out[blockIdx.x] = sink;
}


// ---------------------------------------------------------------------------------------------------------------------------------
// Warp-owned columns with the A fragments staged in shared memory by cp.async (one L2 read a block instead of one a warp): a block is MT 16-row tiles
// x one 128-column strip, 8 / JNW warps own JNW column tiles each and walk the whole K in the decode plan's 16 chains (see w_kernel).
__device__ __forceinline__ void cp_async16(void* smem_ptr, const void* gptr) {
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gptr));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

template <int MT, int JNW, int ASTEP, int NS, int PD, int MINB, int FL>
__global__ void __launch_bounds__(8 / JNW * 32, MINB) p_kernel(const uint32_t* __restrict__ xf, const uint32_t* __restrict__ T, const half* __restrict__ svh,
                                                              const half* __restrict__ bias, void* __restrict__ y, int y_dtype, int M, int K, int N,
                                                              int SK) {
    constexpr int NWARP = 8 / JNW, NTHR = NWARP * 32;
    constexpr int TW = kTW, LW = lane_words<kK2>(), SR = step_regs<kK2, JNW>();
    extern __shared__ __align__(16) float smem[];
    uint4* aring = reinterpret_cast<uint4*>(smem);                           // [NS][MT][ASTEP][32]
    float* stage = smem + NS * MT * ASTEP * 32 * 4;                           // 16 * MT * 128 floats
    const int m0 = blockIdx.y * 16 * MT, nb = blockIdx.x;
    const int nt = min(MT, (M - m0 + 15) >> 4);
    const int rows = min(16 * nt, M - m0);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int KT = K >> 4;
    const int per_warp = KT / SK / kWK;
    const int nstages = KT / ASTEP;
    const long long stride_k = (long long)(N >> 4) * TW;
    const uint32_t* tile = T + (size_t)nb * 8 * TW + (size_t)(warp * JNW) * TW;
    const bool prev = lane_prev<kK2>(lane);
    int lane_word = 0, lane_offset = 0;
    lane_start<kK2>(lane, lane_word, lane_offset);
    (void)lane_word;

    auto issue = [&](int sidx) {
        if (sidx < nstages) {
            const int slot = sidx % NS;
#pragma unroll
            for (int c0 = 0; c0 < MT * ASTEP * 32; c0 += NTHR) {
                const int c = c0 + threadIdx.x;
                if (c < MT * ASTEP * 32) {
                    const int mt = c / (ASTEP * 32), r = c % (ASTEP * 32);
                    const uint32_t* src = xf + ((size_t)((m0 >> 4) + (mt < nt ? mt : 0)) * KT + (size_t)((FL & F_ASAME) ? 0 : sidx * ASTEP)) * 128 + r * 4;
                    cp_async16(aring + ((slot * MT + mt) * ASTEP * 32 + r), src);
                }
            }
        }
        cp_commit();
    };
#pragma unroll
    for (int d = 0; d < NS - 1; ++d) issue(d);

    uint32_t ring[PD + 1][SR];
#pragma unroll
    for (int d = 0; d < PD; ++d) load_step<kK2, JNW>(tile + (size_t)d * stride_k, lane, ring[d]);
    float Z[MT][JNW][2][4];
    int kt = 0;
#pragma unroll 1
    for (int s = 0; s < SK; ++s) {
#pragma unroll 1
        for (int w = 0; w < kWK; ++w) {
            float acc[MT][JNW][2][4];
#pragma unroll
            for (int p = 0; p < MT; ++p)
#pragma unroll
                for (int i = 0; i < JNW; ++i)
#pragma unroll
                    for (int h = 0; h < 2; ++h)
#pragma unroll
                        for (int c = 0; c < 4; ++c) acc[p][i][h][c] = 0.f;
#pragma unroll 1
            for (int i = 0; i < per_warp; ++i, ++kt) {
                const int kk = kt % ASTEP;
                if (kk == 0 && !(FL & F_NOCP)) {
                    cp_wait<NS - 2>();
                    if constexpr (!(FL & F_NOSYNC)) __syncthreads();
                    issue(kt / ASTEP + NS - 1);
                }
                const int slot = (kt / ASTEP) % NS;
                uint32_t a[MT][4];
#pragma unroll
                for (int p = 0; p < MT; ++p) {
                    const uint4 v = aring[(slot * MT + p) * ASTEP * 32 + kk * 32 + lane];
                    a[p][0] = v.x; a[p][1] = v.y; a[p][2] = v.z; a[p][3] = v.w;
                }
                if (kt + PD < KT) load_step<kK2, JNW>(tile + (size_t)((FL & F_BSAME) ? 0 : (kt + PD)) * stride_k, lane, ring[PD]);
#pragma unroll
                for (int j = 0; j < JNW; ++j) {
                    uint32_t wd[LW];
                    step_lane_words<kK2, JNW>(ring[0], j, lane, prev, wd);
                    uint32_t b0[2], b1[2];
                    if constexpr (FL & F_NODECODE) {
                        b0[0] = wd[0]; b0[1] = wd[1]; b1[0] = wd[2]; b1[1] = wd[0] ^ wd[1];
                    } else {
                        decode_lane_at<kK2, kCB>(wd, lane_offset, b0, b1);
                    }
#pragma unroll
                    for (int p = 0; p < MT; ++p) {
                        if (p < nt) {
                            if constexpr (FL & F_NOMMA) {
                                acc[p][j][0][0] += __uint_as_float((a[p][0] ^ b0[0]) & 0x3fffffffu);
                                acc[p][j][1][1] += __uint_as_float((a[p][1] ^ b1[1]) & 0x3fffffffu);
                            } else {
                                mma16816(acc[p][j][0], a[p], b0);
                                mma16816(acc[p][j][1], a[p], b1);
                            }
                        }
                    }
                }
#pragma unroll
                for (int d = 0; d < PD; ++d)
#pragma unroll
                    for (int q = 0; q < SR; ++q) ring[d][q] = ring[d + 1][q];
            }
            if (w == 0) {
#pragma unroll
                for (int p = 0; p < MT; ++p)
#pragma unroll
                    for (int i = 0; i < JNW; ++i)
#pragma unroll
                        for (int h = 0; h < 2; ++h)
#pragma unroll
                            for (int c = 0; c < 4; ++c) Z[p][i][h][c] = acc[p][i][h][c];
            } else {
#pragma unroll
                for (int p = 0; p < MT; ++p)
#pragma unroll
                    for (int i = 0; i < JNW; ++i)
#pragma unroll
                        for (int h = 0; h < 2; ++h)
#pragma unroll
                            for (int c = 0; c < 4; ++c) Z[p][i][h][c] += acc[p][i][h][c];
            }
        }
        if (!(FL & F_NOTRMW) || s == SK - 1) {
#pragma unroll
        for (int p = 0; p < MT; ++p) {
            if (p >= nt) break;
#pragma unroll
            for (int i = 0; i < JNW; ++i)
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int half_ = 0; half_ < 2; ++half_) {
                        float2* dst = reinterpret_cast<float2*>(stage + (16 * p + 8 * half_ + g) * 128 + (warp * JNW + i) * 16 + h * 8 + 2 * t);
                        float2 z = make_float2(Z[p][i][h][2 * half_], Z[p][i][h][2 * half_ + 1]);
                        if (s > 0 && !(FL & F_NOTRMW)) {
                            const float2 d = *dst;
                            z.x = d.x + z.x;
                            z.y = d.y + z.y;
                        }
                        *dst = z;
                    }
        }
        }
    }
    cp_wait<0>();
    __syncthreads();
    w_epilogue_rows<JNW, PD, 0>(stage, rows, warp, NWARP, lane, svh, bias, y, y_dtype, m0, N, nb * 128);
}

template <int MT, int JNW, int ASTEP, int NS, int PD, int MINB, int FL = 0>
int launch_p(const uint32_t* xf, const uint32_t* T, const half* svh, const half* bias, void* y, int y_dtype, int M, int K, int N, int SK, cudaStream_t st) {
    const size_t smem = ((size_t)NS * MT * ASTEP * 32 * 4 + (size_t)16 * MT * 128) * sizeof(float);
    auto kern = p_kernel<MT, JNW, ASTEP, NS, PD, MINB, FL>;
    if (smem > 48 * 1024) cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    const dim3 grid((unsigned)(N / 128), (unsigned)((M + 16 * MT - 1) / (16 * MT)));
    kern<<<grid, 8 / JNW * 32, smem, st>>>(xf, T, svh, bias, y, y_dtype, M, K, N, SK);
    return GB_CHECK_LAUNCH();
}



// ---------------------------------------------------------------------------------------------------------------------------------
// Warp-specialised: one producer warp streams the A fragments of the block's rows into a shared-memory ring with bulk copies (one lane, completion on
// an mbarrier); the consumer warps (8 / JNW, JNW column tiles each) wait on the stage's barrier, read their fragments, decode their own trellis tiles
// and run the decode plan's 16 chains in registers (see w_kernel); no block-wide barrier is crossed while the k loop runs.
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
    asm volatile(
        "{\n\t.reg .pred P1;\n\tLAB_WAIT:\n\tmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n\t@P1 bra DONE;\n\tbra LAB_WAIT;\n\tDONE:\n\t}\n" ::"r"(
            smem_u32(bar)),
        "r"(parity)
        : "memory");
}
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(smem_u32(dst)), "l"(src), "r"(bytes),
                 "r"(smem_u32(bar))
                 : "memory");
}

constexpr int kTS = 128;                                   // row stride of the fp32 strip tile (the fragment stores are swizzled in float2 units: conflict-free, 49,152 B a block with the ring)

template <int MT, int JNW, int ASTEP, int NS, int PD, int MINB, int FL>
__global__ void __launch_bounds__((8 / JNW + 1) * 32, MINB) q_kernel(const uint32_t* __restrict__ xf, const uint32_t* __restrict__ T, const half* __restrict__ svh,
                                                                  const half* __restrict__ bias, void* __restrict__ y, int y_dtype, int M, int K, int N,
                                                                  int SK) {
    constexpr int NWARP = 8 / JNW, NCONS = NWARP * 32;
    constexpr int TW = kTW, LW = lane_words<kK2>(), SR = step_regs<kK2, JNW>();
    extern __shared__ __align__(128) unsigned char smem_raw[];
    uint64_t* full = reinterpret_cast<uint64_t*>(smem_raw);                   // [NS]
    uint64_t* empty = full + NS;                                              // [NS]
    uint4* aring = reinterpret_cast<uint4*>(smem_raw + 128);                  // [NS][MT][ASTEP][32]
    float* stage = reinterpret_cast<float*>(smem_raw + 128 + NS * MT * ASTEP * 512);   // 16 * MT rows of kTS floats
    const int m0 = blockIdx.y * 16 * MT, nb = blockIdx.x;
    const int nt = min(MT, (M - m0 + 15) >> 4);
    const int rows = min(16 * nt, M - m0);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int KT = K >> 4;
    const int nstages = KT / ASTEP;
    if (threadIdx.x == 0) {
        for (int i = 0; i < NS; ++i) {
            mbar_init(full + i, 1);
            mbar_init(empty + i, NWARP);
        }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();
    if (warp == NWARP) {                                                      // the producer
        if (lane == 0) {
            for (int sidx = 0; sidx < nstages; ++sidx) {
                const int slot = sidx % NS;
                if (sidx >= NS) mbar_wait(empty + slot, ((sidx / NS) - 1) & 1);
                mbar_expect_tx(full + slot, MT * ASTEP * 512);
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const uint32_t* src = xf + ((size_t)((m0 >> 4) + (mt < nt ? mt : 0)) * KT + (size_t)sidx * ASTEP) * 128;
                    bulk_g2s(aring + (slot * MT + mt) * ASTEP * 32, src, ASTEP * 512, full + slot);
                }
            }
        }
        return;
    }
    const int g = lane >> 2, t = lane & 3;
    const int per_warp = KT / SK / kWK;
    const long long stride_k = (long long)(N >> 4) * TW;
    const uint32_t* tile = T + (size_t)nb * 8 * TW + (size_t)(warp * JNW) * TW;
    const bool prev = lane_prev<kK2>(lane);
    int lane_word = 0, lane_offset = 0;
    lane_start<kK2>(lane, lane_word, lane_offset);
    (void)lane_word;

    uint32_t ring[PD + 1][SR];
#pragma unroll
    for (int d = 0; d < PD; ++d) load_step<kK2, JNW>(tile + (size_t)d * stride_k, lane, ring[d]);
    float Z[MT][JNW][2][4];
    int kt = 0;
#pragma unroll 1
    for (int s = 0; s < SK; ++s) {
#pragma unroll 1
        for (int w = 0; w < kWK; ++w) {
            float acc[MT][JNW][2][4];
#pragma unroll
            for (int p = 0; p < MT; ++p)
#pragma unroll
                for (int i = 0; i < JNW; ++i)
#pragma unroll
                    for (int h = 0; h < 2; ++h)
#pragma unroll
                        for (int c = 0; c < 4; ++c) acc[p][i][h][c] = 0.f;
#pragma unroll 1
            for (int i = 0; i < per_warp; ++i, ++kt) {
                const int kk = kt % ASTEP, sidx = kt / ASTEP, slot = sidx % NS;
                if (kk == 0) mbar_wait(full + slot, (sidx / NS) & 1);
                uint32_t a[MT][4];
#pragma unroll
                for (int p = 0; p < MT; ++p) {
                    const uint4 v = aring[(slot * MT + p) * ASTEP * 32 + kk * 32 + lane];
                    a[p][0] = v.x; a[p][1] = v.y; a[p][2] = v.z; a[p][3] = v.w;
                }
                if (kk == ASTEP - 1) {
                    __syncwarp();
                    if (lane == 0) mbar_arrive(empty + slot);
                }
                if (kt + PD < KT) load_step<kK2, JNW>(tile + (size_t)(kt + PD) * stride_k, lane, ring[PD]);
#pragma unroll
                for (int j = 0; j < JNW; ++j) {
                    uint32_t wd[LW];
                    step_lane_words<kK2, JNW>(ring[0], j, lane, prev, wd);
                    uint32_t b0[2], b1[2];
                    decode_lane_at<kK2, kCB>(wd, lane_offset, b0, b1);
#pragma unroll
                    for (int p = 0; p < MT; ++p) {
                        if (p < nt) {
                            mma16816(acc[p][j][0], a[p], b0);
                            mma16816(acc[p][j][1], a[p], b1);
                        }
                    }
                }
#pragma unroll
                for (int d = 0; d < PD; ++d)
#pragma unroll
                    for (int q = 0; q < SR; ++q) ring[d][q] = ring[d + 1][q];
            }
            if (w == 0) {
#pragma unroll
                for (int p = 0; p < MT; ++p)
#pragma unroll
                    for (int i = 0; i < JNW; ++i)
#pragma unroll
                        for (int h = 0; h < 2; ++h)
#pragma unroll
                            for (int c = 0; c < 4; ++c) Z[p][i][h][c] = acc[p][i][h][c];
            } else {
#pragma unroll
                for (int p = 0; p < MT; ++p)
#pragma unroll
                    for (int i = 0; i < JNW; ++i)
#pragma unroll
                        for (int h = 0; h < 2; ++h)
#pragma unroll
                            for (int c = 0; c < 4; ++c) Z[p][i][h][c] += acc[p][i][h][c];
            }
        }
#pragma unroll
        for (int p = 0; p < MT; ++p) {
            if (p >= nt) break;
#pragma unroll
            for (int i = 0; i < JNW; ++i)
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int half_ = 0; half_ < 2; ++half_) {
                        float2* dst = reinterpret_cast<float2*>(stage + (16 * p + 8 * half_ + g) * kTS + (warp * JNW + i) * 16 + h * 8 + 2 * t);
                        float2 z = make_float2(Z[p][i][h][2 * half_], Z[p][i][h][2 * half_ + 1]);
                        if (s > 0) {
                            const float2 d = *dst;
                            z.x = d.x + z.x;
                            z.y = d.y + z.y;
                        }
                        *dst = z;
                    }
        }
    }
    asm volatile("bar.sync 1, %0;\n" ::"n"(NCONS) : "memory");
    for (int r = warp; r < rows; r += NWARP) {
        const float4 u = *reinterpret_cast<const float4*>(stage + r * kTS + 4 * lane);
        float v[4] = {u.x, u.y, u.z, u.w};
        finish(v, lane, svh, bias, nb * 128 + 4 * lane);
        store4(y, y_dtype, (size_t)(m0 + r) * N + nb * 128 + 4 * lane, v);
    }
}

template <int MT, int JNW, int ASTEP, int NS, int PD, int MINB, int FL = 0>
int launch_q(const uint32_t* xf, const uint32_t* T, const half* svh, const half* bias, void* y, int y_dtype, int M, int K, int N, int SK, cudaStream_t st) {
    const size_t smem = 128 + (size_t)NS * MT * ASTEP * 512 + (size_t)16 * MT * kTS * sizeof(float);
    auto kern = q_kernel<MT, JNW, ASTEP, NS, PD, MINB, FL>;
    if (smem > 48 * 1024) cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    const dim3 grid((unsigned)(N / 128), (unsigned)((M + 16 * MT - 1) / (16 * MT)));
    kern<<<grid, (8 / JNW + 1) * 32, smem, st>>>(xf, T, svh, bias, y, y_dtype, M, K, N, SK);
    return GB_CHECK_LAUNCH();
}


// ---------------------------------------------------------------------------------------------------------------------------------
// The production kernel: 64-row groups x one 128-column strip, 8 warps of one 16-column tile each, the A fragments of the group staged in a cp.async ring,
// the decode plan's 16 chains added in registers (w_kernel's argument), the strip tile padded against bank conflicts, and an optional ROTATION JOB: while
// the chains run, the block also rotates its share of ANOTHER tensor's input (the next projection of the same visit) into fragment order, so the rotation
// no longer takes a pass of its own over DRAM.
struct RotJob {
    const void* x;       // bf16 [M, K]
    const half* suh;     // fp16 [K]
    uint32_t* xf;        // fragment order out, K * ceil(M / 16) * 16 halves
    int K;               // multiple of 128; 0: no job
};

// One 128-column block of one row of rot_kernel (a warp's worth), verbatim in its arithmetic, in two halves so that the loads can be issued a chain ahead:
// rows past M repeat row M - 1.
template <int HF>
__device__ __forceinline__ void rot_load(const RotJob& j, int M, int row, int blk, int lane, uint2& xv, uint2& sv) {
    const int k = blk * 128 + 4 * lane;
    const uint2* xp_ = reinterpret_cast<const uint2*>(static_cast<const __nv_bfloat16*>(j.x) + (size_t)((HF & 4) ? 0 : min(row, M - 1)) * j.K + k);
    xv = (HF & 1) ? __ldcs(xp_) : *xp_;
    sv = *reinterpret_cast<const uint2*>(j.suh + k);
}

template <int HF>
__device__ __forceinline__ void rot_store(const RotJob& j, int row, int blk, int lane, const uint2& xv, const uint2& sv) {
    const int k = blk * 128 + 4 * lane;
    float v[4], s[4];
    {
        const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
        const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
        v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
        const float2 c = __half22float2(*reinterpret_cast<const half2*>(&sv.x));
        const float2 d = __half22float2(*reinterpret_cast<const half2*>(&sv.y));
        s[0] = c.x; s[1] = c.y; s[2] = d.x; s[3] = d.y;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= s[i];
    fwht128(v, lane);
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= HAD_SCALE;
    const half2 pair[2] = {__floats2half2_rn(v[0], v[1]), __floats2half2_rn(v[2], v[3])};
    const int mt = row >> 4, g = row & 7, rh = (row >> 3) & 1, KT = j.K >> 4;
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int col = k + 2 * q, kt = col >> 4, kk = col & 15;
        uint32_t* dst = j.xf + (((size_t)mt * KT + kt) * 32 + g * 4 + ((kk & 7) >> 1)) * 4 + 2 * (kk >> 3) + rh;
        if (HF & 2) {
            if (pair[q].x == __ushort_as_half(0x1234)) *dst = 0;
        } else if (HF & 1) {
            __stcs(dst, *reinterpret_cast<const uint32_t*>(&pair[q]));
        } else {
            *dst = *reinterpret_cast<const uint32_t*>(&pair[q]);
        }
    }
}

constexpr int kPre = 6;                                    // rotation items a warp keeps in flight

template <int ASTEP, int NS, int PD, int HF>
__global__ void __launch_bounds__(256, 2) dp_kernel(const uint32_t* __restrict__ xf, const uint32_t* __restrict__ T, const half* __restrict__ svh,
                                                    const half* __restrict__ bias, void* __restrict__ y, int y_dtype, int M, int K, int N, int SK, RotJob job) {
    constexpr int MT = 4, JNW = 1, NWARP = 8;
    constexpr int TW = kTW, LW = lane_words<kK2>(), SR = step_regs<kK2, JNW>();
    extern __shared__ __align__(16) float smem[];
    uint4* aring = reinterpret_cast<uint4*>(smem);                           // [NS][MT][ASTEP][32]
    float* stage = smem + NS * MT * ASTEP * 32 * 4;                           // 16 * MT rows of kTS floats
    const int m0 = blockIdx.y * 16 * MT, nb = blockIdx.x;
    const int nt = min(MT, (M - m0 + 15) >> 4);
    const int rows = min(16 * nt, M - m0);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int KT = K >> 4;
    const int per_warp = KT / SK / kWK;
    const int nstages = KT / ASTEP;
    const long long stride_k = (long long)(N >> 4) * TW;
    const uint32_t* tile = T + (size_t)nb * 8 * TW + (size_t)(warp * JNW) * TW;
    const bool prev = lane_prev<kK2>(lane);
    int lane_word = 0, lane_offset = 0;
    lane_start<kK2>(lane, lane_word, lane_offset);
    (void)lane_word;
    // the rotation job: items (row, 128-column block) dealt to the warps of the grid, a slice of each warp's share after each chain
    const int nchains = SK * kWK;
    constexpr bool HOST = HF >= 0;
    const int jblocks = job.K >> 7;
    const int items = ((M + 15) >> 4 << 4) * jblocks;
    const int gw = (blockIdx.y * gridDim.x + blockIdx.x) * NWARP + warp, gtot = gridDim.x * gridDim.y * NWARP;
    const int per_w = (items + gtot - 1) / gtot;
    (void)nchains;

    auto issue = [&](int sidx) {
        if (sidx < nstages) {
            const int slot = sidx % NS;
#pragma unroll
            for (int c0 = 0; c0 < MT * ASTEP * 32; c0 += 256) {
                const int c = c0 + threadIdx.x;
                if (c < MT * ASTEP * 32) {
                    const int mt = c / (ASTEP * 32), r = c % (ASTEP * 32);
                    const uint32_t* src = xf + ((size_t)((m0 >> 4) + (mt < nt ? mt : 0)) * KT + (size_t)sidx * ASTEP) * 128 + r * 4;
                    cp_async16(aring + ((slot * MT + mt) * ASTEP * 32 + r), src);
                }
            }
        }
        cp_commit();
    };
#pragma unroll
    for (int d = 0; d < NS - 1; ++d) issue(d);

    uint32_t ring[PD + 1][SR];
#pragma unroll
    for (int d = 0; d < PD; ++d) load_step<kK2, JNW>(tile + (size_t)d * stride_k, lane, ring[d]);
    float Z[MT][JNW][2][4];
    int kt = 0, chain = 0;
#pragma unroll 1
    for (int s = 0; s < SK; ++s) {
#pragma unroll 1
        for (int w = 0; w < kWK; ++w, ++chain) {
            float acc[MT][JNW][2][4];
#pragma unroll
            for (int p = 0; p < MT; ++p)
#pragma unroll
                for (int i = 0; i < JNW; ++i)
#pragma unroll
                    for (int h = 0; h < 2; ++h)
#pragma unroll
                        for (int c = 0; c < 4; ++c) acc[p][i][h][c] = 0.f;
#pragma unroll 1
            for (int i = 0; i < per_warp; ++i, ++kt) {
                const int kk = kt % ASTEP;
                if (kk == 0) {
                    cp_wait<NS - 2>();
                    __syncthreads();
                    issue(kt / ASTEP + NS - 1);
                }
                const int slot = (kt / ASTEP) % NS;
                uint32_t a[MT][4];
#pragma unroll
                for (int p = 0; p < MT; ++p) {
                    const uint4 v = aring[(slot * MT + p) * ASTEP * 32 + kk * 32 + lane];
                    a[p][0] = v.x; a[p][1] = v.y; a[p][2] = v.z; a[p][3] = v.w;
                }
                if (kt + PD < KT) load_step<kK2, JNW>(tile + (size_t)(kt + PD) * stride_k, lane, ring[PD]);
                uint32_t wd[LW];
                step_lane_words<kK2, JNW>(ring[0], 0, lane, prev, wd);
                uint32_t b0[2], b1[2];
                decode_lane_at<kK2, kCB>(wd, lane_offset, b0, b1);
#pragma unroll
                for (int p = 0; p < MT; ++p) {
                    if (p < nt) {
                        mma16816(acc[p][0][0], a[p], b0);
                        mma16816(acc[p][0][1], a[p], b1);
                    }
                }
#pragma unroll
                for (int d = 0; d < PD; ++d)
#pragma unroll
                    for (int q = 0; q < SR; ++q) ring[d][q] = ring[d + 1][q];
            }
            if (w == 0) {
#pragma unroll
                for (int p = 0; p < MT; ++p)
#pragma unroll
                    for (int h = 0; h < 2; ++h)
#pragma unroll
                        for (int c = 0; c < 4; ++c) Z[p][0][h][c] = acc[p][0][h][c];
            } else {
#pragma unroll
                for (int p = 0; p < MT; ++p)
#pragma unroll
                    for (int h = 0; h < 2; ++h)
#pragma unroll
                        for (int c = 0; c < 4; ++c) Z[p][0][h][c] += acc[p][0][h][c];
            }
        }
#pragma unroll
        for (int p = 0; p < MT; ++p) {
            if (p >= nt) break;
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int half_ = 0; half_ < 2; ++half_) {
                    float2* dst = reinterpret_cast<float2*>(stage + (16 * p + 8 * half_ + g) * kTS + 2 * ((warp * 8 + h * 4 + t) ^ ((g & 3) << 2)));
                    float2 z = make_float2(Z[p][0][h][2 * half_], Z[p][0][h][2 * half_ + 1]);
                    if (s > 0) {
                        const float2 d = *dst;
                        z.x = d.x + z.x;
                        z.y = d.y + z.y;
                    }
                    *dst = z;
                }
        }
    }
    cp_wait<0>();
    __syncthreads();
    for (int r = warp; r < rows; r += NWARP) {
        const float4 u = *reinterpret_cast<const float4*>(stage + r * kTS + 4 * (lane ^ ((r & 3) << 1)));
        float v[4] = {u.x, u.y, u.z, u.w};
        finish(v, lane, svh, bias, nb * 128 + 4 * lane);
        store4(y, y_dtype, (size_t)(m0 + r) * N + nb * 128 + 4 * lane, v);
    }
    // the hosted rotation, at the block's tail (the accumulators are dead here, the SM's other block keeps its tensor cores busy meanwhile)
    if (HOST && job.K) {
        for (int j0 = 0; j0 < per_w; j0 += kPre) {
            uint2 rx[kPre], rs[kPre];
#pragma unroll
            for (int j = 0; j < kPre; ++j) {
                const int item = gw + gtot * (j0 + j);
                if (j0 + j < per_w && item < items) rot_load<HF>(job, M, item / jblocks, item % jblocks, lane, rx[j], rs[j]);
            }
#pragma unroll
            for (int j = 0; j < kPre; ++j) {
                const int item = gw + gtot * (j0 + j);
                if (j0 + j < per_w && item < items) rot_store<HF>(job, item / jblocks, item % jblocks, lane, rx[j], rs[j]);
            }
        }
    }
}

template <int ASTEP, int NS, int PD, int HF = -1>
int launch_dp(const uint32_t* xf, const uint32_t* T, const half* svh, const half* bias, void* y, int y_dtype, int M, int K, int N, int SK, const RotJob& job,
              cudaStream_t st) {
    const size_t smem = ((size_t)NS * 4 * ASTEP * 32 * 4 + (size_t)64 * kTS) * sizeof(float);
    auto kern = dp_kernel<ASTEP, NS, PD, HF>;
    if (smem > 48 * 1024) cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    const dim3 grid((unsigned)(N / 128), (unsigned)((M + 63) / 64));
    kern<<<grid, 256, smem, st>>>(xf, T, svh, bias, y, y_dtype, M, K, N, SK, job);
    return GB_CHECK_LAUNCH();
}


// ---------------------------------------------------------------------------------------------------------------------------------
// dm_kernel: dp_kernel's work with the block-wide barrier of each ring stage replaced by two mbarriers a slot: `full` (every thread's cp.async chunks of the
// stage landed: cp.async.mbarrier.arrive.noinc) and `empty` (every warp has read the stage's fragments). A warp waits only for the data it needs and a
// slot's refill waits only for the readers of its previous stage, so warps drift apart by up to LA stages instead of meeting at every stage.
__device__ __forceinline__ void cp_mbar_arrive_noinc(uint64_t* bar) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}

template <int ASTEP, int NS, int PD, int LA>
__global__ void __launch_bounds__(256, 2) dm_kernel(const uint32_t* __restrict__ xf, const uint32_t* __restrict__ T, const half* __restrict__ svh,
                                                    const half* __restrict__ bias, void* __restrict__ y, int y_dtype, int M, int K, int N, int SK) {
    constexpr int MT = 4, JNW = 1, NWARP = 8;
    constexpr int TW = kTW, LW = lane_words<kK2>(), SR = step_regs<kK2, JNW>();
    extern __shared__ __align__(128) unsigned char smem_raw[];
    uint64_t* full = reinterpret_cast<uint64_t*>(smem_raw);                   // [NS]
    uint64_t* empty = full + NS;                                              // [NS]
    uint4* aring = reinterpret_cast<uint4*>(smem_raw + 128);                  // [NS][MT][ASTEP][32]
    float* stage = reinterpret_cast<float*>(smem_raw + 128 + NS * MT * ASTEP * 512);   // 16 * MT rows of kTS floats
    const int m0 = blockIdx.y * 16 * MT, nb = blockIdx.x;
    const int nt = min(MT, (M - m0 + 15) >> 4);
    const int rows = min(16 * nt, M - m0);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int KT = K >> 4;
    const int per_warp = KT / SK / kWK;
    const int nstages = KT / ASTEP;
    const long long stride_k = (long long)(N >> 4) * TW;
    const uint32_t* tile = T + (size_t)nb * 8 * TW + (size_t)(warp * JNW) * TW;
    const bool prev = lane_prev<kK2>(lane);
    int lane_word = 0, lane_offset = 0;
    lane_start<kK2>(lane, lane_word, lane_offset);
    (void)lane_word;
    if (threadIdx.x == 0) {
        for (int i = 0; i < NS; ++i) {
            mbar_init(full + i, 256);
            mbar_init(empty + i, NWARP);
        }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();

    // stage j into slot j % NS: after the readers of its previous occupant (stage j - NS) are done
    auto issue = [&](int j) {
        if (j < nstages) {
            const int slot = j % NS;
            if (j >= NS) mbar_wait(empty + slot, ((j / NS) - 1) & 1);
#pragma unroll
            for (int c0 = 0; c0 < MT * ASTEP * 32; c0 += 256) {
                const int c = c0 + threadIdx.x;
                if (c < MT * ASTEP * 32) {
                    const int mt = c / (ASTEP * 32), r = c % (ASTEP * 32);
                    const uint32_t* src = xf + ((size_t)((m0 >> 4) + (mt < nt ? mt : 0)) * KT + (size_t)j * ASTEP) * 128 + r * 4;
                    cp_async16(aring + ((slot * MT + mt) * ASTEP * 32 + r), src);
                }
            }
            cp_mbar_arrive_noinc(full + slot);
        } else if (j < nstages + NS) {
            // keep the arrival count whole for the stages past the end that are never read: nothing to do, they are never waited for
        }
    };
#pragma unroll
    for (int d = 0; d < NS - LA; ++d) issue(d);

    uint32_t ring[PD + 1][SR];
#pragma unroll
    for (int d = 0; d < PD; ++d) load_step<kK2, JNW>(tile + (size_t)d * stride_k, lane, ring[d]);
    float Z[MT][JNW][2][4];
    int kt = 0;
#pragma unroll 1
    for (int s = 0; s < SK; ++s) {
#pragma unroll 1
        for (int w = 0; w < kWK; ++w) {
            float acc[MT][JNW][2][4];
#pragma unroll
            for (int p = 0; p < MT; ++p)
#pragma unroll
                for (int i = 0; i < JNW; ++i)
#pragma unroll
                    for (int h = 0; h < 2; ++h)
#pragma unroll
                        for (int c = 0; c < 4; ++c) acc[p][i][h][c] = 0.f;
#pragma unroll 1
            for (int i = 0; i < per_warp; ++i, ++kt) {
                const int kk = kt % ASTEP, sidx = kt / ASTEP, slot = sidx % NS;
                if (kk == 0) {
                    issue(sidx + NS - LA);
                    mbar_wait(full + slot, (sidx / NS) & 1);
                }
                uint32_t a[MT][4];
#pragma unroll
                for (int p = 0; p < MT; ++p) {
                    const uint4 v = aring[(slot * MT + p) * ASTEP * 32 + kk * 32 + lane];
                    a[p][0] = v.x; a[p][1] = v.y; a[p][2] = v.z; a[p][3] = v.w;
                }
                if (kk == ASTEP - 1) {
                    __syncwarp();
                    if (lane == 0) mbar_arrive(empty + slot);
                }
                if (kt + PD < KT) load_step<kK2, JNW>(tile + (size_t)(kt + PD) * stride_k, lane, ring[PD]);
                uint32_t wd[LW];
                step_lane_words<kK2, JNW>(ring[0], 0, lane, prev, wd);
                uint32_t b0[2], b1[2];
                decode_lane_at<kK2, kCB>(wd, lane_offset, b0, b1);
#pragma unroll
                for (int p = 0; p < MT; ++p) {
                    if (p < nt) {
                        mma16816(acc[p][0][0], a[p], b0);
                        mma16816(acc[p][0][1], a[p], b1);
                    }
                }
#pragma unroll
                for (int d = 0; d < PD; ++d)
#pragma unroll
                    for (int q = 0; q < SR; ++q) ring[d][q] = ring[d + 1][q];
            }
            if (w == 0) {
#pragma unroll
                for (int p = 0; p < MT; ++p)
#pragma unroll
                    for (int h = 0; h < 2; ++h)
#pragma unroll
                        for (int c = 0; c < 4; ++c) Z[p][0][h][c] = acc[p][0][h][c];
            } else {
#pragma unroll
                for (int p = 0; p < MT; ++p)
#pragma unroll
                    for (int h = 0; h < 2; ++h)
#pragma unroll
                        for (int c = 0; c < 4; ++c) Z[p][0][h][c] += acc[p][0][h][c];
            }
        }
#pragma unroll
        for (int p = 0; p < MT; ++p) {
            if (p >= nt) break;
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int half_ = 0; half_ < 2; ++half_) {
                    float2* dst = reinterpret_cast<float2*>(stage + (16 * p + 8 * half_ + g) * kTS + 2 * ((warp * 8 + h * 4 + t) ^ ((g & 3) << 2)));
                    float2 z = make_float2(Z[p][0][h][2 * half_], Z[p][0][h][2 * half_ + 1]);
                    if (s > 0) {
                        const float2 d = *dst;
                        z.x = d.x + z.x;
                        z.y = d.y + z.y;
                    }
                    *dst = z;
                }
        }
    }
    __syncthreads();
    for (int r = warp; r < rows; r += NWARP) {
        const float4 u = *reinterpret_cast<const float4*>(stage + r * kTS + 4 * (lane ^ ((r & 3) << 1)));
        float v[4] = {u.x, u.y, u.z, u.w};
        finish(v, lane, svh, bias, nb * 128 + 4 * lane);
        store4(y, y_dtype, (size_t)(m0 + r) * N + nb * 128 + 4 * lane, v);
    }
}

template <int ASTEP, int NS, int PD, int LA>
int launch_dm(const uint32_t* xf, const uint32_t* T, const half* svh, const half* bias, void* y, int y_dtype, int M, int K, int N, int SK, cudaStream_t st) {
    const size_t smem = 128 + (size_t)NS * 4 * ASTEP * 512 + (size_t)64 * kTS * sizeof(float);
    auto kern = dm_kernel<ASTEP, NS, PD, LA>;
    if (smem > 48 * 1024) cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    const dim3 grid((unsigned)(N / 128), (unsigned)((M + 63) / 64));
    kern<<<grid, 256, smem, st>>>(xf, T, svh, bias, y, y_dtype, M, K, N, SK);
    return GB_CHECK_LAUNCH();
}

}  // namespace

GB_EXPORT int gb_dp_lab_l2read(const void* buf, size_t bytes, int reps, int blocks, void* out, void* stream) {
    if (!buf || bytes % 16 || !out) return (int)cudaErrorInvalidValue;
    l2read_kernel<<<blocks, 256, 0, gb_stream(stream)>>>(static_cast<const uint4*>(buf), bytes / 16, reps, static_cast<uint32_t*>(out));
    return GB_CHECK_LAUNCH();
}

// LAB: the rotation alone (the replica of rot_in_frag_kernel): xf in fragment order.
GB_EXPORT int gb_dp_lab_rot(const void* x, int x_dtype, const void* suh, void* xf, int K, int M, void* stream) {
    if (M < 1 || K % 128 || !x || !suh || !xf) return (int)cudaErrorInvalidValue;
    const dim3 grid((unsigned)((M + 15) / 16 * 16), (unsigned)((K / 128 + 3) / 4));
    rot_kernel<<<grid, 128, 0, gb_stream(stream)>>>(x, x_dtype, static_cast<const half*>(suh), static_cast<uint32_t*>(xf), K, M);
    return GB_CHECK_LAUNCH();
}

// LAB: the GEMM alone on a rotated input (the replica of big_kernel at 6 bits, mul1, with the plan of exl3_big.cu).
GB_EXPORT int gb_dp_lab_gemm(int variant, const void* xf, const void* trellis, const void* svh, const void* bias, void* y, int y_dtype, int M, int K, int N,
                             void* stream) {
    if (M < 1 || K % 128 || N % 128 || !xf || !trellis || !svh || !y) return (int)cudaErrorInvalidValue;
    const Plan p = plan_for(K, N);
    if (p.wk != 4) return (int)cudaErrorInvalidValue;
    cudaStream_t st = gb_stream(stream);
    const uint32_t* xf_ = static_cast<const uint32_t*>(xf);
    const uint32_t* T = static_cast<const uint32_t*>(trellis);
    const half* S = static_cast<const half*>(svh);
    const half* B = static_cast<const half*>(bias);
    switch (variant) {
        case 0: return launch_gemm<1, 0, 0>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        case 1: return launch_gemm<2, 1, 0>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        case 2: return launch_gemm<2, 0, 0>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        case 3: return launch_gemm<1, 1, 0>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        case 4: return launch_gemm<1, 0, F_NOMMA>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        case 5: return launch_gemm<1, 0, F_NOREDUCE>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        case 6: return launch_gemm<1, 0, F_ASAME>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        case 7: return launch_gemm<1, 0, F_BSAME>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        case 8: return launch_gemm<1, 0, F_NODECODE>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        case 9: return launch_gemm<1, 0, F_ASAME | F_BSAME>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        case 10: return launch_gemm<1, 0, F_NOREDUCE | F_NODECODE>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        case 11: return launch_gemm<1, 0, F_NOREDUCE | F_NODECODE | F_NOMMA>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        case 12: return launch_gemm<1, 0, F_NOREDUCE | F_NODECODE | F_NOMMA | F_ASAME | F_BSAME>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        case 13: return launch_gemm<1, 0, F_NOREDUCE | F_NODECODE | F_NOMMA | F_ASAME>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        case 14: return launch_gemm<1, 0, F_NOREDUCE | F_NODECODE | F_NOMMA | F_BSAME>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        case 15: return launch_gemm<1, 0, F_NOLOOP>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        case 16: return launch_gemm<1, 0, F_NOLOOP | F_NOREDUCE>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        case 17: return launch_gemm<1, 0, F_NODECODE | F_ASAME | F_BSAME>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        case 20: return launch_w<2, 1, 0, 2>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        case 21: return launch_w<2, 2, 1, 2>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        case 22: return launch_w<2, 2, 0, 2>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        case 23: return launch_w<1, 1, 0, 2>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        case 24: return launch_w<1, 2, 1, 2>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        case 25: return launch_w<1, 2, 0, 2>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        case 26: return launch_w<2, 1, 0, 3>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        case 27: return launch_w<1, 1, 0, 3>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        case 28: return launch_w<2, 1, 0, 3, F_ASAME | F_BSAME>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        case 29: return launch_w<2, 1, 0, 3, F_ASAME>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        case 30: return launch_w<2, 1, 0, 3, F_BSAME>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        case 31: return launch_w<1, 1, 0, 3, F_ASAME | F_BSAME>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        case 40: return launch_p<4, 1, 2, 4, 2, 2>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        case 41: return launch_p<4, 2, 2, 4, 2, 3>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        case 42: return launch_p<8, 1, 2, 4, 2, 1>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        case 43: return launch_p<4, 1, 3, 3, 2, 2>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        case 44: return launch_p<4, 1, 1, 6, 2, 2>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        case 45: return launch_p<4, 1, 2, 4, 1, 2>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        case 46: return launch_p<8, 1, 2, 3, 2, 1>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        case 47: return launch_p<4, 1, 2, 4, 3, 2>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        case 50: return launch_p<4, 1, 2, 4, 2, 2, F_NOMMA>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        case 51: return launch_p<4, 1, 2, 4, 2, 2, F_NODECODE>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        case 52: return launch_p<4, 1, 2, 4, 2, 2, F_ASAME>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        case 53: return launch_p<4, 1, 2, 4, 2, 2, F_BSAME>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        case 54: return launch_p<4, 1, 2, 4, 2, 2, F_ASAME | F_BSAME>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        case 55: return launch_p<4, 1, 2, 4, 2, 2, F_NODECODE | F_NOMMA>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        case 56: return launch_p<4, 1, 2, 4, 2, 2, F_NODECODE | F_ASAME | F_BSAME>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        case 57: return launch_p<4, 1, 2, 4, 2, 2, F_NOMMA | F_ASAME | F_BSAME>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        case 60: return launch_p<4, 1, 2, 4, 2, 2, F_NOSYNC>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        case 61: return launch_p<4, 1, 2, 4, 2, 2, F_NOTRMW>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        case 62: return launch_p<4, 1, 2, 4, 2, 2, F_NODECODE | F_ASAME | F_BSAME | F_NOSYNC | F_NOTRMW>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        case 63: return launch_p<4, 1, 2, 4, 2, 2, F_NODECODE | F_ASAME | F_BSAME | F_NOSYNC | F_NOTRMW | F_NOCP>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        case 64: return launch_p<4, 1, 2, 4, 2, 2, F_NOSYNC | F_NOTRMW | F_NOCP>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        case 65: return launch_p<4, 1, 2, 4, 2, 2, F_NODECODE | F_NOMMA | F_ASAME | F_BSAME | F_NOSYNC | F_NOTRMW | F_NOCP>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        case 66: return launch_p<4, 1, 2, 4, 2, 2, F_NOMMA | F_ASAME | F_BSAME | F_NOSYNC | F_NOTRMW | F_NOCP>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        case 70: return launch_q<4, 1, 2, 4, 2, 1>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        case 71: return launch_q<4, 1, 1, 6, 2, 1>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        case 72: return launch_q<4, 1, 2, 3, 2, 1>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        case 73: return launch_q<4, 1, 1, 7, 2, 1>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        case 74: return launch_q<4, 1, 1, 6, 3, 1>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        case 75: return launch_q<8, 1, 1, 6, 2, 1>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        case 110: return launch_dm<2, 4, 2, 1>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        case 111: return launch_dm<2, 4, 2, 2>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        case 112: return launch_dm<1, 8, 2, 1>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        case 113: return launch_dm<1, 8, 2, 2>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        case 114: return launch_dm<2, 4, 3, 2>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        case 100: { const RotJob none = {nullptr, nullptr, nullptr, 0}; return launch_dp<2, 4, 2>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, none, st); }
        case 101: { const RotJob none = {nullptr, nullptr, nullptr, 0}; return launch_dp<2, 4, 3>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, none, st); }
        case 18: return launch_gemm<1, 0, F_NOREDUCE | F_NODECODE | F_ASAME | F_BSAME>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, st);
        default: return (int)cudaErrorInvalidValue;
    }
}

// LAB: the production kernel (variant 0..3: ring shapes) with an optional hosted rotation (rot_x / rot_suh / rot_xf / rot_k, rot_k = 0: none).
GB_EXPORT int gb_dp_lab_dp(int variant, const void* xf, const void* trellis, const void* svh, const void* bias, void* y, int y_dtype, int M, int K, int N,
                           const void* rot_x, const void* rot_suh, void* rot_xf, int rot_k, void* stream) {
    if (M < 1 || K % 128 || N % 128 || !xf || !trellis || !svh || !y) return (int)cudaErrorInvalidValue;
    const Plan p = plan_for(K, N);
    if (p.wk != 4) return (int)cudaErrorInvalidValue;
    cudaStream_t st = gb_stream(stream);
    const uint32_t* xf_ = static_cast<const uint32_t*>(xf);
    const uint32_t* T = static_cast<const uint32_t*>(trellis);
    const half* S = static_cast<const half*>(svh);
    const half* B = static_cast<const half*>(bias);
    const RotJob job = {rot_x, static_cast<const half*>(rot_suh), static_cast<uint32_t*>(rot_xf), rot_k};
    switch (variant) {
        case 0: return launch_dp<2, 4, 2, 0>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, job, st);
        case 1: return launch_dp<2, 4, 2, 1>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, job, st);
        case 2: return launch_dp<2, 4, 2, 2>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, job, st);
        case 3: return launch_dp<2, 4, 2, 4>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, job, st);
        case 4: return launch_dp<2, 4, 2, 6>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, job, st);
        case 5: return launch_dp<2, 4, 2, -1>(xf_, T, S, B, y, y_dtype, M, K, N, p.sk, job, st);
        default: return (int)cudaErrorInvalidValue;
    }
}
