// gb-nvcc: --fmad=false
// MXFP4 (E2M1 x E8M0-per-32) linear: y[m, n] = sum_k x[m, k] * W[n, k], fp32 accumulate, fp16 out.
//
// ---------------------------------------------------------------------------------------------------------------
// THE FORMAT, AS THE PACK STORES IT
//
// `mtp.{0,1,2}.ffn.experts.e.{w1,w3}.weight` is I8 `[2304, 2560]` -- 2560 bytes a row for 5120 values, two per
// byte -- with `...w1.scale` F8_E8M0 `[2304, 160]`, i.e. one scale a row per 32 columns. `w2` is the same at
// `[5120, 1152]` / `[5120, 72]`. So the scale tile is (one output row) x (32 inputs), NOT the 32x32 tile the fp8
// trunk path uses: `Mxfp4Weights` therefore indexes scales `[n, k/32]`, one byte each.
//
// A byte holds two E2M1 values, element 2i in the low nibble and 2i+1 in the high one -- the
// `torch.float4_e2m1fn_x2` convention, and the one `dsv4_kvq4.cu` already decodes for the q4 KV plane
// (`nibble_value(byte & 0xF)` for the even element, `byte >> 4` for the odd). E2M1 is
// {0, .5, 1, 1.5, 2, 3, 4, 6} with a sign bit, so a nibble is `mag | (negative << 3)`.
//
// E8M0 is exponent-only: scale = 2^(b - 127), b = 0xFF is NaN. `ldexpf(1, b - 127)` is exact for every b, including
// b = 0 (2^-127, a subnormal f32 that an exponent-field insert would get wrong).
//
// ---------------------------------------------------------------------------------------------------------------
// WHY THIS IS A SEPARATE KERNEL FROM fp8_linear.cu
//
// The fp8 kernel reads ONE scale a block because a 32x32 tile is one scale cell. Here every output column of a block
// carries its own scale per k tile, so the scale is a per-thread scalar (broadcast out of shared) and the k loop is
// 32 wide -- the scale tile and the k tile have to agree or a k tile straddles two scales.
//
// Two shapes of the same kernel: ROWS = 8 (decode, m <= 8, grid.y = 1) and ROWS = 32 (the verify window: a draft
// round's `block_size` rows plus any speculative rows a caller packs). No split-K, no atomics, no workspace, and a
// fixed reduction order per output, so an element's bits do not depend on m.
//
// The decode shape additionally has the staged m16n8k16 arm (`fp4_gemm_mma_kernel`, below): the tensor-core form of the
// same read, for bf16 x at m <= 8. It is selected in `gb_fp4_linear` where the shape allows it and the scalar kernel stays
// the fallback.
#include "common.cuh"

namespace {

typedef unsigned int u32;

/// 2^(b - 127); 0xFF is NaN in E8M0.
__device__ __forceinline__ float e8m0_scale(uint8_t b) {
    return (b == 0xFFu) ? __int_as_float(0x7fc00000) : ldexpf(1.0f, (int)b - 127);
}

/// The 16 E2M1 values a nibble can hold, in code order (bit 3 = sign, bits 2:0 = magnitude).
__device__ __constant__ float kE2M1[16] = {0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
                                           -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};

/// One nibble's E2M1 value, arithmetically (bit 3 sign, bits 2:1 exponent, bit 0 mantissa: 0, .5, 1, 1.5, 2, 3, 4, 6). The
/// `kE2M1` constant table is indexed by a *per-thread* value, which the constant cache serializes (one replay per distinct address a
/// warp touches); the hot kernels decode into a block's shared table or in place instead.
__device__ __forceinline__ float e2m1_of(unsigned nib) {
    const float m = (nib & 1u) ? 0.5f : 0.0f;
    const unsigned e = (nib >> 1) & 3u;
    const float mag = (e == 0u) ? m : ldexpf(1.0f + m, (int)e - 1);
    return (nib & 8u) ? -mag : mag;
}

/// `s_lut[b]` = (E2M1(b & 15), E2M1(b >> 4)), the pair a weight byte holds (low nibble first, the `torch.float4_e2m1fn_x2`
/// convention). 256 threads fill the whole table; a shared read of a non-uniform index is two cycles at worst, where the constant
/// cache replays the warp.
__device__ __forceinline__ void fp4_fill_lut(float2* s_lut, int tid, int threads) {
    for (int i = tid; i < 256; i += threads) {
        s_lut[i] = make_float2(e2m1_of((unsigned)i & 15u), e2m1_of((unsigned)i >> 4));
    }
}

/// One x word (two adjacent inputs) as f32, X_DTYPE 0 = fp16, 1 = bf16.
template <int X_DTYPE>
__device__ __forceinline__ float xval(unsigned p) {
    if constexpr (X_DTYPE == 0) {
        return __half2float(__ushort_as_half((unsigned short)p));
    } else {
        return __bfloat162float(__ushort_as_bfloat16((unsigned short)p));
    }
}

/// x[i] as f32, x_dtype 0 = fp16, 1 = bf16 (the ABI codes of `exl3_linear::Dtype`).
__device__ __forceinline__ float ld_x(const void* x, int x_dtype, size_t i) {
    if (x_dtype == 0) {
        return __half2float(static_cast<const __half*>(x)[i]);
    }
    return __bfloat162float(static_cast<const __nv_bfloat16*>(x)[i]);
}

constexpr int TILE = 32;  // output columns per block == the k tile width == the scale cell width
constexpr int THREADS = 256;

/// y [m, n] = x [m, k] @ W [n, k]^T, W packed two E2M1 a byte, scales [n, k/32] E8M0.
/// Block: (32, 8). Grid: (n/32, ceil(m/ROWS)). Thread (tx, ty) owns output column n0 + tx for rows r0 + ty + 8i.
template <int ROWS>
__global__ void __launch_bounds__(THREADS) fp4_gemm_kernel(const void* __restrict__ x,
                                                           int x_dtype,
                                                           const uint8_t* __restrict__ w,
                                                           const uint8_t* __restrict__ s,
                                                           __half* __restrict__ y,
                                                           int m,
                                                           int k,
                                                           int n) {
    constexpr int RPT = ROWS / 8;  // output rows per thread
    __shared__ float sx[ROWS][TILE + 1];
    __shared__ float ssc[TILE];
    __shared__ float2 s_lut[256];

    const int n0 = blockIdx.x * TILE;
    const int r0 = blockIdx.y * ROWS;
    const int tx = threadIdx.x;  // output column inside the tile
    const int ty = threadIdx.y;  // row group
    const int tid = ty * TILE + tx;
    const int kt = k / TILE;
    const int nc = n0 + tx;
    const uint8_t* __restrict__ wc = w + (size_t)nc * (k / 2);
    fp4_fill_lut(s_lut, tid, THREADS);

    float acc[RPT];
#pragma unroll
    for (int i = 0; i < RPT; ++i) {
        acc[i] = 0.0f;
    }

    for (int kb = 0; kb < kt; ++kb) {
        // x tile, zero filled past m so a padding row is inert rather than out of bounds.
#pragma unroll
        for (int j = 0; j < (ROWS * TILE) / THREADS; ++j) {
            const int idx = tid + j * THREADS;
            const int rn = idx / TILE;
            const int kk = idx % TILE;
            const int rc = r0 + rn;
            sx[rn][kk] = (rc < m) ? ld_x(x, x_dtype, (size_t)rc * k + kb * TILE + kk) : 0.0f;
        }
        if (tid < TILE) {
            ssc[tid] = e8m0_scale(s[(size_t)(n0 + tid) * kt + kb]);
        }
        __syncthreads();

        // 16 bytes = 32 nibbles for this thread's column, in this k tile.
        const uint4 raw = *reinterpret_cast<const uint4*>(wc + (size_t)kb * (TILE / 2));
        const u32 words[4] = {raw.x, raw.y, raw.z, raw.w};
        const float sc = ssc[tx];
#pragma unroll
        for (int i = 0; i < RPT; ++i) {
            const int rn = ty + i * 8;
            float dot = 0.0f;
#pragma unroll
            for (int wd = 0; wd < 4; ++wd) {
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const u32 byte = (words[wd] >> (8 * b)) & 0xFFu;
                    dot = fmaf(sx[rn][wd * 8 + 2 * b], s_lut[byte].x, dot);
                    dot = fmaf(sx[rn][wd * 8 + 2 * b + 1], s_lut[byte].y, dot);
                }
            }
            acc[i] = fmaf(dot, sc, acc[i]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < RPT; ++i) {
        const int rc = r0 + ty + i * 8;
        if (rc < m && nc < n) {
            y[(size_t)rc * n + nc] = __float2half(acc[i]);
        }
    }
}

/// out[i] = W[i] * scale[i / k][(i % k) / 32] in fp16, for the tests and for a host-side check of the layout.
__global__ void fp4_dequant_kernel(const uint8_t* __restrict__ w, const uint8_t* __restrict__ s,
                                   __half* __restrict__ out, long long total, int k, int kt) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) {
        return;
    }
    const long long nrow = i / k;
    const int kcol = (int)(i % k);
    const uint8_t byte = w[i >> 1];
    const int nib = (i & 1) ? (byte >> 4) : (byte & 0x0F);
    out[i] = __float2half(kE2M1[nib] * e8m0_scale(s[(size_t)nrow * kt + kcol / 32]));
}

/// Shared checks: m >= 1, k and n positive multiples of the scale tile.
inline int check_args(int m, int k, int n, int x_dtype) {
    if (m < 1 || k < TILE || n < TILE || (k % TILE) != 0 || (n % TILE) != 0) {
        return (int)cudaErrorInvalidValue;
    }
    if (x_dtype != 0 && x_dtype != 1) {
        return (int)cudaErrorInvalidValue;
    }
    return 0;
}

// --------------------------------------------------------------------------------------------- the bandwidth-shaped decode kernel
//
// The shape the fp8 trunk's `fp8_gemm_sk_kernel` has, for this format's scale tile:
//   * a warp owns CPW output columns and a lane owns 16 consecutive inputs of the k chunk — half of one scale cell (32 inputs), so a
//     lane's 8 bytes of nibbles are 8-byte aligned in the row and its bytes pair up with its x words one for one,
//   * the k loop is software-pipelined in registers: no shared x tile and no per-tile barrier (one `__syncthreads` a block, for the
//     decode table), every load 8 B of nibbles + 32 B of x a lane,
//   * the 32 lanes' partial sums are one warp shuffle tree, so the order is fixed and a row's bits do not depend on m.
// The values are the same E2M1 bits multiplied by the same E8M0 scale, and the per-tile chain (`dot16` then `acc = dot * scale + acc`)
// is the classic kernel's; only the order the k range is summed in moves (one thread over the whole range there, a 16-input window a
// lane and a tree here), which is the trade the fp8 kernel's two shapes already make.
template <int ROWS, int WARPS, int CPW, int X_DTYPE>
__device__ __forceinline__ void fp4_sk_cta(const void* __restrict__ x,
                                           const uint8_t* __restrict__ w,
                                           const uint8_t* __restrict__ s,
                                           __half* __restrict__ y,
                                           int m,
                                           int k,
                                           int n,
                                           const float2* s_lut) {
    constexpr int CHUNK_K = 512;  // 32 lanes x 16 inputs, 16 of them (half a scale cell) a lane
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int n0 = blockIdx.x * (WARPS * CPW) + warp * CPW;
    const int r0 = blockIdx.y * ROWS;
    const int kt = k / 32;
    const int k_off = lane * 16;
    const int nchunks = (k + CHUNK_K - 1) / CHUNK_K;
    const int rows = (r0 + ROWS <= m) ? ROWS : (m - r0);

    float acc[ROWS][CPW];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
#pragma unroll
        for (int c = 0; c < CPW; ++c) {
            acc[r][c] = 0.0f;
        }
    }
    for (int ci = 0; ci < nchunks; ++ci) {
        const int kb = ci * CHUNK_K + k_off;
        if (kb >= k) {
            continue;  // this lane's window is past k: it adds nothing (its zero goes into the tree)
        }
        uint2 wv[CPW];
#pragma unroll
        for (int c = 0; c < CPW; ++c) {
            const int nc = n0 + c;
            wv[c] = (nc < n) ? __ldg(reinterpret_cast<const uint2*>(w + (size_t)nc * (k / 2) + kb / 2)) : make_uint2(0u, 0u);
        }
        unsigned xw[ROWS][8];  // 16 inputs a row, two a word: word j is the pair weight byte j multiplies
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const int rc = r0 + r;
            const uint16_t* xr = static_cast<const uint16_t*>(x) + (size_t)(rc < m ? rc : 0) * k + kb;
            const uint4 a = (rc < m) ? __ldg(reinterpret_cast<const uint4*>(xr)) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 b = (rc < m) ? __ldg(reinterpret_cast<const uint4*>(xr + 8)) : make_uint4(0u, 0u, 0u, 0u);
            xw[r][0] = a.x; xw[r][1] = a.y; xw[r][2] = a.z; xw[r][3] = a.w;
            xw[r][4] = b.x; xw[r][5] = b.y; xw[r][6] = b.z; xw[r][7] = b.w;
        }
#pragma unroll
        for (int c = 0; c < CPW; ++c) {
            const int nc = n0 + c;
            const bool col_ok = nc < n;
            const float sc = col_ok ? e8m0_scale(__ldg(s + (size_t)nc * kt + kb / 32)) : 0.0f;
            const u32 ww[2] = {wv[c].x, wv[c].y};
            float dot[ROWS];
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                dot[r] = 0.0f;
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const unsigned byte = (ww[j >> 2] >> (8 * (j & 3))) & 0xFFu;
                const float2 v = s_lut[byte];
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    const unsigned u = xw[r][j];
                    dot[r] = fmaf(xval<X_DTYPE>(u & 0xffffu), v.x, fmaf(xval<X_DTYPE>(u >> 16), v.y, dot[r]));
                }
            }
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                acc[r][c] = fmaf(dot[r], sc, acc[r][c]);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < CPW; ++c) {
        const int nc = n0 + c;
        if (nc >= n) {
            continue;
        }
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            if (r >= rows) {
                continue;
            }
            float v = acc[r][c];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_down_sync(0xffffffffu, v, off);
            }
            if (lane == 0) {
                y[(size_t)(r0 + r) * n + nc] = __float2half(v);
            }
        }
    }
}

template <int ROWS, int WARPS, int CPW, int X_DTYPE>
__global__ void __launch_bounds__(WARPS * 32) fp4_gemm_sk_kernel(const void* __restrict__ x,
                                                                const uint8_t* __restrict__ w,
                                                                const uint8_t* __restrict__ s,
                                                                __half* __restrict__ y,
                                                                int m,
                                                                int k,
                                                                int n) {
    __shared__ float2 s_lut[256];
    fp4_fill_lut(s_lut, (int)threadIdx.x, (int)blockDim.x);
    __syncthreads();
    fp4_sk_cta<ROWS, WARPS, CPW, X_DTYPE>(x, w, s, y, m, k, n, s_lut);
}


}  // namespace

// --------------------------------------------------------------------------------------------- the staged m16n8k16 decode kernel
//
// The tensor-core shape: a warp owns an n8 output tile, a block covers WARPS x 8 columns and shares one staged x tile. Per K-block of
// 128 k:
//   * x: 16 B a thread into shared as the 16-row A tile (rows >= m zero; rows 8..15 zeroed once — the m16 half-waste), read back with
//     `ldmatrix.x4`: lane l holds A[r][2j, 2j+1], A[r+8][same], A[r][2j+8, 2j+9], A[r+8][same] at r = l/4, j = l%4;
//   * B: the four lanes of a weight row load 16 B each of its nibbles (32 k), decode through the 256-entry packed-bf16 table times the
//     block's E8M0 scale in one `mul.rn.bf16x2` an entry (an E2M1 value times a power of two is exact in bf16, so the multiply cannot
//     round) and write it to shared as the n8 x k16 tile layout (row = n); `ldmatrix.x2` reads it back: lane l gets B[n = l/4][2j, 2j+1]
//     and the +8 k pair — B's n index is l/4 where C's column is 2*(l%4), so the store uses the C columns;
//   * one `__syncthreads` a K-block (double buffered: the write-all/read-all boundary is the only barrier), one mma a 16x8x16 tile,
//     fp32 accumulate;
//   * both streams prefetched PRE K-blocks ahead in registers, the block's scale byte with them (it is a dependent load otherwise).
// Row strides are 16 B wider than the data (144 B for 128 k): a 16 B multiple, and nine 16-B segments a row put eight ldmatrix rows on
// eight distinct bank groups.
//
// The shape the record measured (`2026-11-29-dflash2-fp4-staged2`): four warps a block, 128-k blocks, three blocks prefetched. On the
// draft's six projection shapes that is 230.6 GB/s with the weights in L2 against the scalar kernel's 123.6, and 120.3 GB/s with the
// weights cold (a proposal reads 208 MB once, 1.97 ms against the scalar's 2.10) — the remaining gap to the 288 GB/s the same strided
// read reaches with no compute between visits is the per-K-block consume (barrier, ldmatrix, mma), not the arithmetic.
namespace {

constexpr int MMA_PAD = 16;   // bytes added to a row of the A/B tile: nine 16-B segments, so ldmatrix's eight rows take eight banks
constexpr int MMA_WARPS = 4;  // warps a block: 32 columns (one staging pass of the x tile a K-block)
constexpr int MMA_KB = 128;   // k a block
constexpr int MMA_PRE = 3;    // K-blocks prefetched
constexpr int MMA_AROWS = MMA_KB + MMA_PAD / 2;
constexpr int MMA_BROWS = MMA_KB + MMA_PAD / 2;
constexpr int MMA_SEGS = MMA_KB / 8;  // 8 bf16 a thread's x load
constexpr int MMA_WORDS = 4;          // 32-bit words of nibbles a lane loads (16 B, 32 k)

/// `s_lut[b]` = the packed bf16 pair of a weight byte (low nibble low half) — the 16 E2M1 values are exact in bf16.
__device__ __forceinline__ void fp4_fill_lut_bf16(uint32_t* s_lut, int tid, int threads) {
    for (int i = tid; i < 256; i += threads) {
        const unsigned lo = (unsigned)__bfloat16_as_ushort(__float2bfloat16(e2m1_of((unsigned)i & 15u)));
        const unsigned hi = (unsigned)__bfloat16_as_ushort(__float2bfloat16(e2m1_of((unsigned)i >> 4)));
        s_lut[i] = lo | (hi << 16);
    }
}

/// 2^e as a bf16 pair, both halves the same: the E8M0 scale of a block.
__device__ __forceinline__ uint32_t e8m0_pair(uint8_t b) {
    const float f = (b == 0xFFu) ? __int_as_float(0x7fc00000) : ldexpf(1.0f, (int)b - 127);
    const unsigned h = (unsigned)__bfloat16_as_ushort(__float2bfloat16(f));
    return h | (h << 16);
}

/// A table entry times the block scale: one bf16x2 multiply.
__device__ __forceinline__ unsigned bf16x2_mul(unsigned a, unsigned b) {
    unsigned r;
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

__global__ void __launch_bounds__(MMA_WARPS * 32) fp4_gemm_mma_kernel(const void* __restrict__ x,
                                                                     const uint8_t* __restrict__ w,
                                                                     const uint8_t* __restrict__ s,
                                                                     __half* __restrict__ y,
                                                                     int m,
                                                                     int k,
                                                                     int n) {
    __shared__ uint32_t s_lut[256];
    __shared__ __nv_bfloat16 sA[2][16 * MMA_AROWS];
    __shared__ __nv_bfloat16 sB[MMA_WARPS][2][8 * MMA_BROWS];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int q = lane & 3;   // which quarter of a weight row this lane decodes (32 k)
    const int nrow = lane >> 2;
    const int n0 = blockIdx.x * (MMA_WARPS * 8) + warp * 8;
    const int nc = n0 + nrow;
    const int nkb = k / MMA_KB;
    const int kt = k / 32;

    fp4_fill_lut_bf16(s_lut, tid, MMA_WARPS * 32);
    // the m16 padding rows never change: zero rows 8..15 of both A buffers up front.
    for (int i = tid; i < 2 * 8 * (MMA_KB * 2 / 16); i += MMA_WARPS * 32) {
        const int b = i / (8 * (MMA_KB * 2 / 16));
        const int r = 8 + (i % (8 * (MMA_KB * 2 / 16))) / (MMA_KB * 2 / 16);
        const int wd = i % (MMA_KB * 2 / 16);
        *reinterpret_cast<uint4*>(sA[b] + r * MMA_AROWS + wd * 8) = make_uint4(0, 0, 0, 0);
    }
    __syncthreads();

    const uint8_t* __restrict__ wrow = w + (size_t)nc * (k / 2);
    const uint8_t* __restrict__ srow = s + (size_t)nc * kt;
    const __nv_bfloat16* __restrict__ xr = static_cast<const __nv_bfloat16*>(x);
    const int a_r = (lane & 7) + ((lane & 8) ? 8 : 0);  // the ldmatrix.x4 row a lane addresses
    const int a_k = (lane >= 16) ? 8 : 0;              // its k half
    const int b_r = lane & 7;                          // the ldmatrix.x2 row a lane addresses (n)
    const int b_k = (lane & 8) ? 8 : 0;                // its k half

    uint32_t wv[MMA_PRE][MMA_WORDS];
    uint32_t sv[MMA_PRE];
#pragma unroll
    for (int j = 0; j < MMA_PRE; ++j) {
        if (j < nkb) {
            const uint4 v = __ldg(reinterpret_cast<const uint4*>(wrow + (size_t)j * (MMA_KB / 2) + q * 16));
            wv[j][0] = v.x; wv[j][1] = v.y; wv[j][2] = v.z; wv[j][3] = v.w;
            sv[j] = __ldg(srow + j * (MMA_KB / 32) + q);
        }
    }

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (int kbi = 0; kbi < nkb; kbi += MMA_PRE) {
#pragma unroll
        for (int j = 0; j < MMA_PRE; ++j) {
            const int kb = kbi + j;
            if (kb < nkb) {
                const int buf = kb & 1;
                __nv_bfloat16* __restrict__ at = sA[buf];
                __nv_bfloat16* __restrict__ bt = sB[warp][buf];

                // the block's threads cover the 8 real rows whatever the warp count (a warp is 32 x 16 B, a row is SEGS of them)
                for (int i = tid; i < 8 * MMA_SEGS; i += MMA_WARPS * 32) {
                    const int r = i / MMA_SEGS, seg = i % MMA_SEGS;
                    const uint4 v = (r < m) ? *reinterpret_cast<const uint4*>(xr + (size_t)r * k + kb * MMA_KB + seg * 8)
                                            : make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4*>(at + r * MMA_AROWS + seg * 8) = v;
                }
                const uint32_t sp = e8m0_pair((uint8_t)sv[j]);
#pragma unroll
                for (int wi = 0; wi < MMA_WORDS; ++wi) {
                    unsigned o[4];
#pragma unroll
                    for (int bb = 0; bb < 4; ++bb) {
                        o[bb] = bf16x2_mul(s_lut[(wv[j][wi] >> (8 * bb)) & 0xFFu], sp);
                    }
                    *reinterpret_cast<uint4*>(bt + nrow * MMA_BROWS + q * 32 + wi * 8) = make_uint4(o[0], o[1], o[2], o[3]);
                }
                __syncthreads();

                const int nxt = kb + MMA_PRE;
                if (nxt < nkb) {
                    const uint4 v = __ldg(reinterpret_cast<const uint4*>(wrow + (size_t)nxt * (MMA_KB / 2) + q * 16));
                    wv[j][0] = v.x; wv[j][1] = v.y; wv[j][2] = v.z; wv[j][3] = v.w;
                    sv[j] = __ldg(srow + nxt * (MMA_KB / 32) + q);
                }

#pragma unroll
                for (int t = 0; t < MMA_KB / 16; ++t) {
                    const int ko = t * 16;
                    unsigned a0, a1, a2, a3, b0, b1;
                    const unsigned aa = (unsigned)__cvta_generic_to_shared(at + a_r * MMA_AROWS + ko + a_k);
                    const unsigned ba = (unsigned)__cvta_generic_to_shared(bt + b_r * MMA_BROWS + ko + b_k);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                                 : "r"(aa));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(ba));
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                        "{%0,%1,%2,%3};\n"
                        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
            }
        }
    }

    // store from the C columns: lane l holds C[l/4][2*(l%4)], C[l/4][2*(l%4)+1] (d0, d1); d2, d3 are the zero m rows.
    const int r = lane >> 2;
    if (r < m) {
        const int c = n0 + 2 * q;
        y[(size_t)r * n + c] = __float2half(d0);
        y[(size_t)r * n + c + 1] = __float2half(d1);
    }
}

}  // namespace

/// y [m, n] fp16 = x [m, k] @ W [n, k]^T with the [n, k/32] E8M0 scale. Asynchronous on `stream`.
GB_EXPORT int gb_fp4_linear(const void* x,
                            int x_dtype,
                            const uint8_t* w,
                            const uint8_t* s,
                            void* y,
                            int m,
                            int k,
                            int n,
                            void* stream) {
    if (x == nullptr || w == nullptr || s == nullptr || y == nullptr) {
        return (int)cudaErrorInvalidValue;
    }
    const int bad = check_args(m, k, n, x_dtype);
    if (bad != 0) {
        return bad;
    }
    __half* out = static_cast<__half*>(y);
    const int ntiles = n / TILE;
    if (m <= 8) {
        // A decode-shape call takes the bandwidth kernel: 8 warps a block, a warp a column, a lane 16 inputs (half a scale cell), no
        // barrier but the decode table's. The variant search that chose it: 8x1 123.6 GB/s of the draft's own nibbles, 4x4 127.3,
        // 4x2 121.9, 16x1 121.2, 8x2 115.0, 12x1 108.6, against the classic kernel's 11.2; in situ 8x1's proposal is 4,430 us against
        // 4x4's 4,651 (8x1 also keeps 106 registers, two blocks an SM).
        // Eight warps a block, two blocks an SM, where that fills the 48 SMs. A narrow projection (n = 1,024, the draft's k/v) reads at
        // 76 GB/s in situ because it is a 1.2 MB launch (16 us, of which its own bytes are 5): four warps a block and twice the blocks
        // measured the same 16.4 us, so the shape is launch-bound and no block size moves it.
        // The staged m16n8k16 arm when the shape and the dtype allow it (bf16 x, a whole number of 128-k blocks, 16-column blocks), the
        // bandwidth-shaped scalar kernel otherwise. Both read each weight row once and neither changes a row's bits with m; they sum in a
        // different order, so cells agree to the tolerance the arm's tests use, not bit for bit (allowed: the draft side).
        const dim3 grid((unsigned)((n + 7) / 8), 1);
        if (x_dtype == 1 && (k % MMA_KB) == 0 && (n % (MMA_WARPS * 8)) == 0) {
            fp4_gemm_mma_kernel<<<dim3((unsigned)(n / (MMA_WARPS * 8))), MMA_WARPS * 32, 0, gb_stream(stream)>>>(x, w, s, out, m, k, n);
        } else if (x_dtype == 0) {
            fp4_gemm_sk_kernel<8, 8, 1, 0><<<grid, 8 * 32, 0, gb_stream(stream)>>>(x, w, s, out, m, k, n);
        } else {
            fp4_gemm_sk_kernel<8, 8, 1, 1><<<grid, 8 * 32, 0, gb_stream(stream)>>>(x, w, s, out, m, k, n);
        }
    } else {
        const int rtiles = (m + 31) / 32;
        fp4_gemm_kernel<32><<<dim3(ntiles, rtiles), dim3(TILE, 8), 0, gb_stream(stream)>>>(x, x_dtype, w, s, out, m, k, n);
    }
    return GB_CHECK_LAUNCH();
}


/// out [n, k] fp16 = dequantised W. Asynchronous on `stream`.
GB_EXPORT int gb_fp4_dequant(const uint8_t* w, const uint8_t* s, void* out, int n, int k, void* stream) {
    if (w == nullptr || s == nullptr || out == nullptr) {
        return (int)cudaErrorInvalidValue;
    }
    if (n < 1 || k < TILE || (k % TILE) != 0) {
        return (int)cudaErrorInvalidValue;
    }
    const long long total = (long long)n * (long long)k;
    const int threads = 256;
    const long long blocks = (total + threads - 1) / threads;
    fp4_dequant_kernel<<<(unsigned)blocks, threads, 0, gb_stream(stream)>>>(w, s, static_cast<__half*>(out), total, k,
                                                                          k / TILE);
    return GB_CHECK_LAUNCH();
}