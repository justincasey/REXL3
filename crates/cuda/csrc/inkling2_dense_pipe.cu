// gb-nvcc: --expt-relaxed-constexpr
// The Inkling 2 Mini's dense EXL3 prefill path (its 6-bit mul1 attention tensors: q, gate, r, k, v, o), pipelined. The shipped large-row path
// (exl3_big.cu) rotates the input of every tensor in a pass of its own over DRAM and then runs a GEMM whose four warps split K and meet in shared memory
// after every 16 chains; this file is the same arithmetic with the time spent differently, and every output bit is the shipped path's:
//
//   * ROTATION: one pass over x gives the rotated fragments of up to three tensors that share the input (q, gate and r; k and v when the visit's k and v
//     inputs are the q input): each tensor's value is `fp16( (x (*) suh) H / sqrt(128) )` from the same fp32 products and butterflies as
//     exl3_big.cu's rot_in_frag_kernel (the lane layout is the old one; per element the sequence of operations is the old one), so the copy is the old
//     kernel's bit for bit, and x is read once instead of once a tensor.
//   * GEMM: a block is 64 rows x one 128-column strip; EIGHT warps, each owning one 16-column tile of the strip and walking the WHOLE of K. The decode
//     plan's chains (SK splits x 4 warps, each `per_warp` k tiles of fresh fp32 mma accumulation from zero) are the same chains, run one after the
//     other by the same warp; the old kernel's cross-warp sum `((c0 + c1) + c2) + c3` of a split is done in registers in the same order, and the splits'
//     sums are added into the strip's fp32 tile in split order (the old `stage` in shared memory), so each output element's fp32 sequence, and the
//     epilogue (`finish`: H / sqrt(128), * svh, + bias, one store), are unchanged. The A fragments of the 64 rows are staged in shared memory by
//     cp.async (one L2 read a block instead of one a warp) in a four-stage ring coupled by mbarriers (a warp waits for the data it needs, a stage is
//     refilled once its readers are done, no block-wide barrier crosses the k loop); the B tiles are decoded by the warp that needs them, straight
//     from global memory two steps ahead as the old kernel does.
//
// Compiled with the flags of exl3_big.cu (no --fmad=false) so that `finish` compiles as it does there. Derived from exl3_big.cu and exl3_grouped.cuh
// (derived from TensorFold's and ExLlamaV3's MIT-licensed kernels; see THIRD_PARTY_NOTICES.md).

#include <stdint.h>

#include "common.cuh"
#include "exl3_grouped.cuh"

using namespace gbx;
using namespace gbp;

namespace {

constexpr int kK2 = 12, kCB = 2;                              // 6 bits, the MUL1 codebook: the Mini's dense attention tensors
constexpr int kTW = tile_words<kK2>();                        // 48 words a 16 x 16 tile
constexpr int kMT = 4, kWarps = 8, kWK = 4;                   // 16-row tiles a block, warps a block, warps of the decode plan
constexpr int kAStep = 2, kStages = 4, kPD = 2, kLA = 2;      // k tiles a ring stage, stages, trellis steps loaded ahead, stages a refill runs ahead
constexpr int kTS = 128;                                      // row stride of the strip's fp32 tile in shared memory

__device__ __forceinline__ void load4_bf16(const void* p, size_t i, float (&v)[4]) {
    const uint2 u = *reinterpret_cast<const uint2*>(static_cast<const __nv_bfloat16*>(p) + i);
    const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
}

__device__ __forceinline__ void load4_f16(const half* p, size_t i, float (&v)[4]) {
    const uint2 u = *reinterpret_cast<const uint2*>(p + i);
    const float2 a = __half22float2(*reinterpret_cast<const half2*>(&u.x));
    const float2 b = __half22float2(*reinterpret_cast<const half2*>(&u.y));
    v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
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

// exl3_big.cu's `finish`, verbatim: the finished outputs of one row's 128 columns from their fp32 sums (4 a lane).
__device__ __forceinline__ void finish(float (&v)[4], int lane, const half* svh, const half* bias, int col) {
    fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = v[j] * HAD_SCALE * __half2float(__ldg(svh + col + j));
        if (bias) v[j] += __half2float(__ldg(bias + col + j));
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Rotation. One warp, one (row, 128-column block): the block is read once and rotated by each of the NOUT sign vectors, in exl3_big.cu's
// rot_in_frag_kernel's arithmetic: v *= suh; fwht128; v *= 1/sqrt(128); fp16 pair; the fragment-order store. Rows past M repeat row M - 1.
struct RotOut {
    const half* suh;
    uint32_t* xf;
};

template <int NOUT>
__global__ void __launch_bounds__(128) rot_kernel(const void* __restrict__ x, RotOut o0, RotOut o1, RotOut o2, int K, int M) {
    const int blk = blockIdx.y * 4 + (threadIdx.x >> 5), row = blockIdx.x, lane = threadIdx.x & 31;
    if (blk * 128 >= K) return;
    const int k = blk * 128 + 4 * lane;
    float x4[4];
    load4_bf16(x, (size_t)min(row, M - 1) * K + k, x4);
    const int mt = row >> 4, g = row & 7, rh = (row >> 3) & 1, KT = K >> 4;
#pragma unroll
    for (int n = 0; n < NOUT; ++n) {
        const RotOut o = n == 0 ? o0 : (n == 1 ? o1 : o2);
        float v[4], s[4];
        load4_f16(o.suh, k, s);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = x4[j] * s[j];
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
        const half2 pair[2] = {__floats2half2_rn(v[0], v[1]), __floats2half2_rn(v[2], v[3])};
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int col = k + 2 * q, kt = col >> 4, kk = col & 15;
            o.xf[(((size_t)mt * KT + kt) * 32 + g * 4 + ((kk & 7) >> 1)) * 4 + 2 * (kk >> 3) + rh] = *reinterpret_cast<const uint32_t*>(&pair[q]);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------
// GEMM.
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(dst)), "l"(src));
}
__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
// every cp.async this thread has issued so far arrives on `bar` when it has landed (the barrier's count includes these arrivals)
__device__ __forceinline__ void mbar_arrive_when_landed(uint64_t* bar) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
    asm volatile("{\n\t.reg .pred P1;\n\tLAB_WAIT:\n\tmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n\t@P1 bra DONE;\n\tbra LAB_WAIT;\n\tDONE:\n\t}\n" ::"r"(
                     smem_u32(bar)),
                 "r"(parity)
                 : "memory");
}

constexpr size_t gemm_smem_bytes() { return 128 + (size_t)kStages * kMT * kAStep * 512 + (size_t)16 * kMT * kTS * sizeof(float); }

// One block: rows m0 .. m0 + 63 (a multiple of 16 of them valid: the rows past M repeat a valid row in xf and are not stored), columns nb * 128 ..
// +127. `SK`: the decode plan's K splits; per_warp = KT / SK / 4 k tiles a chain.
__global__ void __launch_bounds__(kWarps * 32, 2) gemm_kernel(const uint32_t* __restrict__ xf, const uint32_t* __restrict__ T, const half* __restrict__ svh,
                                                              const half* __restrict__ bias, void* __restrict__ y, int y_dtype, int M, int K, int N,
                                                              int SK) {
    constexpr int TW = kTW, LW = lane_words<kK2>(), SR = step_regs<kK2, 1>();
    extern __shared__ __align__(128) unsigned char smem_raw[];
    uint64_t* full = reinterpret_cast<uint64_t*>(smem_raw);                              // [kStages]
    uint64_t* empty = full + kStages;                                                    // [kStages]
    uint4* aring = reinterpret_cast<uint4*>(smem_raw + 128);                             // [kStages][kMT][kAStep][32 lanes]
    float* stage = reinterpret_cast<float*>(smem_raw + 128 + kStages * kMT * kAStep * 512);   // 16 * kMT rows of kTS floats
    const int m0 = blockIdx.y * 16 * kMT, nb = blockIdx.x;
    const int nt = min(kMT, (M - m0 + 15) >> 4);
    const int rows = min(16 * nt, M - m0);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int KT = K >> 4;
    const int per_warp = KT / SK / kWK;
    const int nstages = KT / kAStep;
    const long long stride_k = (long long)(N >> 4) * TW;
    const uint32_t* tile = T + (size_t)nb * 8 * TW + (size_t)warp * TW;                  // this warp's 16-column tile of the strip, at k tile 0
    const bool prev = lane_prev<kK2>(lane);
    int lane_word = 0, lane_offset = 0;
    lane_start<kK2>(lane, lane_word, lane_offset);
    (void)lane_word;
    if (threadIdx.x == 0) {
        for (int i = 0; i < kStages; ++i) {
            mbar_init(full + i, kWarps * 32);
            mbar_init(empty + i, kWarps);
        }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();

    // stage j into slot j % kStages, once the readers of its previous occupant (stage j - kStages) are done
    auto issue = [&](int j) {
        if (j < nstages) {
            const int slot = j % kStages;
            if (j >= kStages) mbar_wait(empty + slot, ((j / kStages) - 1) & 1);
#pragma unroll
            for (int c0 = 0; c0 < kMT * kAStep * 32; c0 += kWarps * 32) {
                const int c = c0 + threadIdx.x;
                if (c < kMT * kAStep * 32) {
                    const int mt = c / (kAStep * 32), r = c % (kAStep * 32);
                    const uint32_t* src = xf + ((size_t)((m0 >> 4) + (mt < nt ? mt : 0)) * KT + (size_t)j * kAStep) * 128 + r * 4;
                    cp_async16(aring + ((slot * kMT + mt) * kAStep * 32 + r), src);
                }
            }
            mbar_arrive_when_landed(full + slot);
        }
    };
#pragma unroll
    for (int d = 0; d < kStages - kLA; ++d) issue(d);

    uint32_t ring[kPD + 1][SR];
#pragma unroll
    for (int d = 0; d < kPD; ++d) load_step<kK2, 1>(tile + (size_t)d * stride_k, lane, ring[d]);
    float Z[kMT][2][4];
    int kt = 0;
#pragma unroll 1
    for (int s = 0; s < SK; ++s) {
#pragma unroll 1
        for (int w = 0; w < kWK; ++w) {
            float acc[kMT][2][4];
#pragma unroll
            for (int p = 0; p < kMT; ++p)
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int c = 0; c < 4; ++c) acc[p][h][c] = 0.f;
#pragma unroll 1
            for (int i = 0; i < per_warp; ++i, ++kt) {
                const int kk = kt % kAStep, sidx = kt / kAStep, slot = sidx % kStages;
                if (kk == 0) {
                    issue(sidx + kStages - kLA);
                    mbar_wait(full + slot, (sidx / kStages) & 1);
                }
                uint32_t a[kMT][4];
#pragma unroll
                for (int p = 0; p < kMT; ++p) {
                    const uint4 v = aring[(slot * kMT + p) * kAStep * 32 + kk * 32 + lane];
                    a[p][0] = v.x; a[p][1] = v.y; a[p][2] = v.z; a[p][3] = v.w;
                }
                if (kk == kAStep - 1) {
                    __syncwarp();
                    if (lane == 0) mbar_arrive(empty + slot);
                }
                if (kt + kPD < KT) load_step<kK2, 1>(tile + (size_t)(kt + kPD) * stride_k, lane, ring[kPD]);
                uint32_t wd[LW];
                step_lane_words<kK2, 1>(ring[0], 0, lane, prev, wd);
                uint32_t b0[2], b1[2];
                decode_lane_at<kK2, kCB>(wd, lane_offset, b0, b1);
#pragma unroll
                for (int p = 0; p < kMT; ++p) {
                    if (p < nt) {
                        mma16816(acc[p][0], a[p], b0);
                        mma16816(acc[p][1], a[p], b1);
                    }
                }
#pragma unroll
                for (int d = 0; d < kPD; ++d)
#pragma unroll
                    for (int q = 0; q < SR; ++q) ring[d][q] = ring[d + 1][q];
            }
            // the decode kernel's cross-warp sum of a split, in warp order: ((c0 + c1) + c2) + c3
            if (w == 0) {
#pragma unroll
                for (int p = 0; p < kMT; ++p)
#pragma unroll
                    for (int h = 0; h < 2; ++h)
#pragma unroll
                        for (int c = 0; c < 4; ++c) Z[p][h][c] = acc[p][h][c];
            } else {
#pragma unroll
                for (int p = 0; p < kMT; ++p)
#pragma unroll
                    for (int h = 0; h < 2; ++h)
#pragma unroll
                        for (int c = 0; c < 4; ++c) Z[p][h][c] += acc[p][h][c];
            }
        }
        // the split's sum joins the running sum over the splits in the strip's tile (the first split starts it; `stage` is swizzled in float2 units
        // so that the fragment stores and the epilogue's row reads are bank-conflict free)
#pragma unroll
        for (int p = 0; p < kMT; ++p) {
            if (p >= nt) break;
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int half_ = 0; half_ < 2; ++half_) {
                    float2* dst = reinterpret_cast<float2*>(stage + (16 * p + 8 * half_ + g) * kTS + 2 * ((warp * 8 + h * 4 + t) ^ ((g & 3) << 2)));
                    float2 z = make_float2(Z[p][h][2 * half_], Z[p][h][2 * half_ + 1]);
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
    for (int r = warp; r < rows; r += kWarps) {
        const float4 u = *reinterpret_cast<const float4*>(stage + r * kTS + 4 * (lane ^ ((r & 3) << 1)));
        float v[4] = {u.x, u.y, u.z, u.w};
        finish(v, lane, svh, bias, nb * 128 + 4 * lane);
        store4(y, y_dtype, (size_t)(m0 + r) * N + nb * 128 + 4 * lane, v);
    }
}

// exl3_big.cu's plan_for: (K splits, warps a block) of a K x N layer. It must stay identical to that function: a different plan sums K in another order.
struct Plan {
    int sk, wk;
};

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

// The Mini's attention tensors: 2,304 x (3,072 q and gate, 384 r, 1,024 k and v) and 3,072 x 2,304 o. Other shapes keep the shipped path (this file's
// proofs are for these).
bool mini_shape(int k, int n) { return (k == 2304 && (n == 3072 || n == 384 || n == 1024)) || (k == 3072 && n == 2304); }

bool gemm_ok(int k, int n, int bits, int codebook, Plan* plan) {
    if (bits != 6 || codebook != 2 || !mini_shape(k, n)) return false;
    const Plan p = plan_for(k, n);
    if (p.wk != kWK || (k / 16) % (p.sk * p.wk) || (k / 16) % kAStep) return false;
    if (plan) *plan = p;
    return true;
}

template <int NOUT>
int launch_rot(const void* x, const RotOut* o, int K, int M, cudaStream_t st) {
    const dim3 grid((unsigned)((M + 15) / 16 * 16), (unsigned)((K / 128 + 3) / 4));
    rot_kernel<NOUT><<<grid, 128, 0, st>>>(x, o[0], NOUT > 1 ? o[1] : o[0], NOUT > 2 ? o[2] : o[0], K, M);
    return GB_CHECK_LAUNCH();
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------------------------
// C ABI

// Whether this build takes a K x N layer of `bits` bits and codebook `codebook` (2 = MUL1): the Mini's 6-bit attention shapes.
GB_EXPORT int gb_inkling2_dense_gemm_ok(int k, int n, int bits, int codebook) { return gemm_ok(k, n, bits, codebook, nullptr) ? 1 : 0; }

// The rotated inputs of `nout` (1 to 3) tensors that share the input x (bf16 [m, k]): out i gets `fp16((x (*) suh[i]) H / sqrt(128))` in fragment order
// into xf[i] (xf_bytes(m, k) bytes each, 16-byte aligned), exactly what exl3_big.cu's rot_in_frag_kernel gives that tensor.
GB_EXPORT int gb_inkling2_dense_rot(const void* x, const void* const* suh, void* const* xf, int nout, int m, int k, void* stream) {
    if (nout < 1 || nout > 3 || m < 1 || k < 128 || k % 128 || !x || !suh || !xf) return (int)cudaErrorInvalidValue;
    RotOut o[3];
    for (int i = 0; i < nout; ++i) {
        if (!suh[i] || !xf[i]) return (int)cudaErrorInvalidValue;
        o[i] = {static_cast<const half*>(suh[i]), static_cast<uint32_t*>(xf[i])};
    }
    cudaStream_t st = gb_stream(stream);
    if (nout == 1) return launch_rot<1>(x, o, k, m, st);
    if (nout == 2) return launch_rot<2>(x, o, k, m, st);
    return launch_rot<3>(x, o, k, m, st);
}

// y [m, n] = the layer applied to a rotated input xf (gb_inkling2_dense_rot's output for this tensor's suh): exl3_big.cu's big_kernel's bits.
GB_EXPORT int gb_inkling2_dense_gemm(const void* xf, const void* trellis, const void* svh, const void* bias, void* y, int y_dtype, int m, int k, int n,
                                     int bits, int codebook, void* stream) {
    Plan p;
    if (m < 1 || y_dtype < 0 || y_dtype > 2 || !xf || !trellis || !svh || !y || !gemm_ok(k, n, bits, codebook, &p)) return (int)cudaErrorInvalidValue;
    static const cudaError_t attr = cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)gemm_smem_bytes());
    if (attr != cudaSuccess) return (int)attr;
    const dim3 grid((unsigned)(n / 128), (unsigned)((m + 16 * kMT - 1) / (16 * kMT)));
    gemm_kernel<<<grid, kWarps * 32, gemm_smem_bytes(), gb_stream(stream)>>>(static_cast<const uint32_t*>(xf), static_cast<const uint32_t*>(trellis),
                                                                              static_cast<const half*>(svh), static_cast<const half*>(bias), y, y_dtype, m, k,
                                                                              n, p.sk);
    return GB_CHECK_LAUNCH();
}
