// gb-nvcc: --fmad=false 
// Inkling 2's plain BF16 linears with bf16 activations (PORT-SPEC §2 "Dense linears", NUMERICS U3): y [m, n] = x [m, k] @ w [n, k]^T,
// x and w bf16, fp32 accumulate on the bf16 tensor cores (mma.m16n8k16 .bf16, exact products), one output rounding. REXL3's
// gb_bf16_linear takes fp16 x and converts w to fp16; Inkling's activations (the unnormalised residual, logits) exceed fp16's range,
// so this is the bf16-input variant. Used for q/k/v/r/gate/sink/wo, the router logits (fp32 out) and the unembed (fp32 out with the
// final softcap and the vocabulary mask fused).
//
// ONE ARITHMETIC AT EVERY ROW COUNT. K is cut into S segments (S a function of k alone: seg_count). Per output element:
//   seg_s = the mma chain over the segment's 32-wide k chunks in increasing k, from 0 (two m16n8k16 a chunk, see frag order);
//   y     = seg_0, then y += seg_1, ..., y += seg_{S-1} (fp32 adds in segment order).
// Two kernels compute that: the narrow one (m <= 64: decode, verify windows) runs one warp a segment and adds the warps' partials in
// segment order; the wide one (prefill) runs every segment in turn in one warp from shared-memory tiles. A row of D of an mma depends on
// that row of A and the B columns only (the REXL3 row-invariance contract), so a row's bits do not depend on the row count, its
// neighbours, its position in the tile or which kernel ran: prefill rows == decode rows (tested).
//
// Fragment order of a 32-wide k chunk. Lane (g = lane / 4, t = lane % 4) loads one uint4 (8 bf16, k = kc + 8t .. kc + 8t + 7) of A row
// g, of A row g + 8 and of each B row g of its n8 tiles. Chunk step 0 feeds words .x/.y (k + 0..3), step 1 words .z/.w (k + 4..7): the
// mma's k slots (2t, 2t+1, 2t+8, 2t+9) hold the same actual k in A and in B, so the chunk is the dot product over its 32 k.

#include <stdint.h>

#include "common.cuh"
#include "pdl.cuh"

namespace {

typedef uint32_t u32;

constexpr int KC = 32;          // k a chunk
constexpr int NT_NARROW = 2;    // n8 tiles a warp, narrow kernel (16 columns a block)
constexpr int NT_THIN = 1;      // the narrow kernel's default (8 columns a block)
constexpr int BM = 128;         // wide kernel: rows a block (8 warps x 16)
constexpr int NT_WIDE = 8;      // wide kernel: n8 tiles a warp (64 columns a block)
constexpr int WARPS_WIDE = 8;
constexpr int GM = 8;           // wide kernels: row blocks that walk the weight columns together (L2 reuse of both operands), see wide_block
constexpr int KG = 64;          // wide2 kernel: k a stage (two 32-wide chunks), double buffered in shared memory

enum Out : int { OUT_BF16 = 0, OUT_F32 = 1, OUT_F32_OF_BF16 = 2, OUT_F32_SOFTCAP = 3 };

__device__ __forceinline__ void mma_bf16(float (&d)[4], u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// One 32-wide chunk: xa / xb the A words of rows g / g + 8, wb the B words of row g of the n8 tile.
__device__ __forceinline__ void chunk_mma(float (&d)[4], const uint4& xa, const uint4& xb, const uint4& wb) {
    mma_bf16(d, xa.x, xb.x, xa.y, xb.y, wb.x, wb.y);
    mma_bf16(d, xa.z, xb.z, xa.w, xb.w, wb.z, wb.w);
}

__device__ __forceinline__ uint4 ld_row(const __nv_bfloat16* base, size_t ld, int row, int rows, int k) {
    return row < rows ? __ldg(reinterpret_cast<const uint4*>(base + (size_t)row * ld + k)) : make_uint4(0u, 0u, 0u, 0u);
}

struct Epi {
    void* y;
    int ldy, m, n, mode;
    float cap;       // OUT_F32_SOFTCAP: cap * tanh(z / cap)
    int col_base;    // global index of column 0 (vocabulary shard offset)
    int valid;       // OUT_F32_SOFTCAP: global columns >= valid are -inf
};

__device__ __forceinline__ void store2(const Epi& e, int row, int col, float v0, float v1) {
    if (row >= e.m || col >= e.n) return;
    const bool two = col + 1 < e.n;
    switch (e.mode) {
        case OUT_BF16: {
            __nv_bfloat16* y = static_cast<__nv_bfloat16*>(e.y) + (size_t)row * e.ldy + col;
            y[0] = __float2bfloat16_rn(v0);
            if (two) y[1] = __float2bfloat16_rn(v1);
            break;
        }
        case OUT_F32: {
            float* y = static_cast<float*>(e.y) + (size_t)row * e.ldy + col;
            y[0] = v0;
            if (two) y[1] = v1;
            break;
        }
        case OUT_F32_OF_BF16: {
            float* y = static_cast<float*>(e.y) + (size_t)row * e.ldy + col;
            y[0] = __bfloat162float(__float2bfloat16_rn(v0));
            if (two) y[1] = __bfloat162float(__float2bfloat16_rn(v1));
            break;
        }
        default: {
            float* y = static_cast<float*>(e.y) + (size_t)row * e.ldy + col;
            const float ninf = __int_as_float(0xff800000);
            y[0] = e.col_base + col < e.valid ? e.cap * tanhf(v0 / e.cap) : ninf;
            if (two) y[1] = e.col_base + col + 1 < e.valid ? e.cap * tanhf(v1 / e.cap) : ninf;
            break;
        }
    }
}

// Narrow: block (n group of NT n8 tiles, m16 tile), warp w = segment w. Partials summed in segment order by the finishing threads. A
// column's bits do not depend on NT: the tile count only decides which block computes it.
template <int NT>
__global__ void __launch_bounds__(256) lin_narrow_kernel(const __nv_bfloat16* __restrict__ x, int ldx, const __nv_bfloat16* __restrict__ w,
                                                         int k, int seg, Epi e) {
    gbp_pdl::pdl_wait();     // PDL: nothing is read or written before the predecessor has completed
    gbp_pdl::pdl_trigger();
    __shared__ float part[8][NT][32][4];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int m0 = blockIdx.y * 16, n0 = blockIdx.x * NT * 8;
    const int S = blockDim.x >> 5;
    float acc[NT][4];
#pragma unroll
    for (int i = 0; i < NT; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
    const int k0 = warp * seg, k1 = k0 + seg;
    // KU consecutive chunks at a time: all their loads are issued before the first multiply-accumulate, the chunks are consumed in increasing k as
    // before (every output's chain is unchanged). The weights of a decode step come from DRAM, which needs many requests in flight to stream: with KU = 12
    // the unembed reads 233 GB/s (it read 210), w_q 260-270 (247), w_o 216-230 (203), the router 182 (163); 6 and 8 gave less, 9 and 18 less still (the
    // result follows the compiler's register allocation, not a trend: re-measure with `bench_narrow_kernels` after any change here).
    constexpr int KU = 12;
    for (int kc = k0; kc < k1; kc += KC * KU) {
        uint4 xa[KU], xb[KU], wb[KU][NT];
#pragma unroll
        for (int u = 0; u < KU; ++u) {
            const int kk = kc + u * KC + 8 * t;
            const bool on = kc + u * KC < k1;
            xa[u] = on ? ld_row(x, ldx, m0 + g, e.m, kk) : make_uint4(0u, 0u, 0u, 0u);
            xb[u] = on ? ld_row(x, ldx, m0 + g + 8, e.m, kk) : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
            for (int i = 0; i < NT; ++i) wb[u][i] = on ? ld_row(w, k, n0 + i * 8 + g, e.n, kk) : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (int u = 0; u < KU; ++u) {
            if (kc + u * KC < k1) {
#pragma unroll
                for (int i = 0; i < NT; ++i) chunk_mma(acc[i], xa[u], xb[u], wb[u][i]);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) part[warp][i][lane][j] = acc[i][j];
    __syncthreads();
    // finish: thread -> (tile i, lane l, row half h); the fragment's (row, column pair) of that slot
    for (int idx = threadIdx.x; idx < NT * 32 * 2; idx += blockDim.x) {
        const int h = idx & 1, l = (idx >> 1) & 31, i = idx >> 6;
        float v0 = part[0][i][l][2 * h], v1 = part[0][i][l][2 * h + 1];
        for (int s = 1; s < S; ++s) {
            v0 += part[s][i][l][2 * h];
            v1 += part[s][i][l][2 * h + 1];
        }
        store2(e, m0 + (l >> 2) + 8 * h, n0 + i * 8 + 2 * (l & 3), v0, v1);
    }
}

// The wide kernels' block (bx, by) from the launch order (x fastest): GM row blocks share a stretch of weight columns before the next stretch, so the
// operands a wave of resident blocks reads (GM row tiles of x, GM-th of the columns of w) stay in L2; with n in the thousands the plain order read the
// whole weight matrix once per row block (3,328 columns x 4,608: 30 MB of w a row block, past L2). Which block computes which tile changes no bit.
// Measured on the GB10, 2,048 rows x 3,328 x 4,608: 1,649 us in the plain order, 1,174 / 1,184 / 1,117 us with groups of 4 / 8 / 16 row blocks (the shapes
// whose weights fit in L2 do not move).
__device__ __forceinline__ void wide_block(int& bx, int& by) {
    const int pid = blockIdx.y * gridDim.x + blockIdx.x;
    const int per_group = GM * gridDim.x;
    const int first = (pid / per_group) * GM;
    const int rows_here = min(GM, (int)gridDim.y - first);
    const int local = pid % per_group;
    by = first + local % rows_here;
    bx = local / rows_here;
}

// Wide: block (64 columns, 128 rows), 8 warps, warp w = rows 16w..16w+15 of the block, all 8 n8 tiles. Each 32-wide chunk of A (128 rows)
// and B (64 rows) is staged in shared memory (the next chunk's global loads are in flight while this one is consumed).
__global__ void __launch_bounds__(256) lin_wide_kernel(const __nv_bfloat16* __restrict__ x, int ldx, const __nv_bfloat16* __restrict__ w,
                                                       int k, int seg, Epi e) {
    __shared__ __align__(16) uint4 sa[BM * 4];
    __shared__ __align__(16) uint4 sb[NT_WIDE * 8 * 4];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    int bx, by;
    wide_block(bx, by);
    const int m0 = by * BM, n0 = bx * NT_WIDE * 8;
    const int tid = threadIdx.x;
    // the staging map: A uint4 tid and tid + 256 (row = idx / 4, chunk word = idx % 4), B uint4 tid
    const int ar0 = tid >> 2, ar1 = (tid + 256) >> 2, ac = tid & 3;
    float tot[NT_WIDE][4], acc[NT_WIDE][4];
    const int S = k / seg;
    uint4 pa0, pa1, pb;
    auto fetch = [&](int kc) {
        pa0 = ld_row(x, ldx, m0 + ar0, e.m, kc + 8 * ac);
        pa1 = ld_row(x, ldx, m0 + ar1, e.m, kc + 8 * ac);
        pb = ld_row(w, k, n0 + ar0, e.n, kc + 8 * ac);
    };
    fetch(0);
    for (int s = 0; s < S; ++s) {
#pragma unroll
        for (int i = 0; i < NT_WIDE; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
        const int k0 = s * seg, k1 = k0 + seg;
        for (int kc = k0; kc < k1; kc += KC) {
            __syncthreads();                      // the previous chunk's reads are done
            sa[tid] = pa0;
            sa[tid + 256] = pa1;
            sb[tid] = pb;
            __syncthreads();
            if (kc + KC < k) fetch(kc + KC);
            const int r = warp * 16 + g;
            const uint4 xa = sa[r * 4 + t], xb = sa[(r + 8) * 4 + t];
#pragma unroll
            for (int i = 0; i < NT_WIDE; ++i) chunk_mma(acc[i], xa, xb, sb[(i * 8 + g) * 4 + t]);
        }
        if (s == 0) {
#pragma unroll
            for (int i = 0; i < NT_WIDE; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) tot[i][j] = acc[i][j];
        } else {
#pragma unroll
            for (int i = 0; i < NT_WIDE; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) tot[i][j] += acc[i][j];
        }
    }
    const int r = m0 + warp * 16 + g;
#pragma unroll
    for (int i = 0; i < NT_WIDE; ++i) {
        const int col = n0 + i * 8 + 2 * t;
        store2(e, r, col, tot[i][0], tot[i][1]);
        store2(e, r + 8, col, tot[i][2], tot[i][3]);
    }
}

// Wide2: the same arithmetic as the wide kernel (every output's chain of m16n8k16 steps is the same, in the same order: chunks in increasing k, a
// chunk's two steps in order, a segment's chain from 0, the segments added in order), with the loads reorganised: KG = 64 k a stage (two 32-wide
// chunks), two stages in shared memory filled by cp.async (rows past m or n zero-filled by the copy), ONE barrier a stage instead of two a chunk,
// and the next stage's copies in flight while this one is consumed. Needs k % KG == 0 and seg % KG == 0 (the segment boundary falls between stages).
// Shared layout of a stage: plane c (the stage's chunk c) of A [BM rows][4 words] and of B [64 rows][4 words], the wide kernel's layout, so a lane's
// fragment loads stay conflict free.
__device__ __forceinline__ void cp_async16(void* dst, const void* src, bool valid) {
    const unsigned d = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    const int sz = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(src), "r"(sz));
}

__global__ void __launch_bounds__(256, 2) lin_wide2_kernel(const __nv_bfloat16* __restrict__ x, int ldx, const __nv_bfloat16* __restrict__ w,
                                                           int k, int seg, Epi e) {
    __shared__ __align__(16) uint4 sa[2][2][BM * 4];                 // [stage][chunk plane][row * 4 + word]
    __shared__ __align__(16) uint4 sb[2][2][NT_WIDE * 8 * 4];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    int bx, by;
    wide_block(bx, by);
    const int m0 = by * BM, n0 = bx * NT_WIDE * 8;
    const int tid = threadIdx.x;
    float tot[NT_WIDE][4], acc[NT_WIDE][4];
#pragma unroll
    for (int i = 0; i < NT_WIDE; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
    const int G = k / KG, gps = seg / KG;
    // each thread copies, a stage, A rows rr and rr + 64 and B row rr, both chunk planes, word q of each: base pointers once, a scalar offset a stage
    const int rr = tid >> 2, q = tid & 3;
    const bool ok_a0 = m0 + rr < e.m, ok_a1 = m0 + rr + 64 < e.m, ok_b = n0 + rr < e.n;
    const __nv_bfloat16* const pa0 = x + (size_t)(ok_a0 ? m0 + rr : 0) * ldx + 8 * q;
    const __nv_bfloat16* const pa1 = x + (size_t)(ok_a1 ? m0 + rr + 64 : 0) * ldx + 8 * q;
    const __nv_bfloat16* const pb = w + (size_t)(ok_b ? n0 + rr : 0) * k + 8 * q;
    auto issue = [&](int gi, int buf) {
        const int kk = gi * KG;
        cp_async16(&sa[buf][0][rr * 4 + q], pa0 + kk, ok_a0);
        cp_async16(&sa[buf][1][rr * 4 + q], pa0 + kk + 32, ok_a0);
        cp_async16(&sa[buf][0][(rr + 64) * 4 + q], pa1 + kk, ok_a1);
        cp_async16(&sa[buf][1][(rr + 64) * 4 + q], pa1 + kk + 32, ok_a1);
        cp_async16(&sb[buf][0][rr * 4 + q], pb + kk, ok_b);
        cp_async16(&sb[buf][1][rr * 4 + q], pb + kk + 32, ok_b);
    };
    issue(0, 0);
    asm volatile("cp.async.commit_group;\n" ::);
    for (int gi = 0; gi < G; ++gi) {
        const int buf = gi & 1;
        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();                                             // stage gi is in shared memory, and every warp is done with stage gi - 1
        if (gi + 1 < G) issue(gi + 1, buf ^ 1);
        asm volatile("cp.async.commit_group;\n" ::);
        const int r = warp * 16 + g;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const uint4 xa = sa[buf][c][r * 4 + t], xb = sa[buf][c][(r + 8) * 4 + t];
#pragma unroll
            for (int i = 0; i < NT_WIDE; ++i) {
                chunk_mma(acc[i], xa, xb, sb[buf][c][(i * 8 + g) * 4 + t]);
                asm volatile("" ::: "memory");                       // the next tile's fragment is loaded after this one's MMAs, not hoisted ahead of them: the 128-register budget
            }
        }
        if ((gi + 1) % gps == 0) {                                   // a segment is done: add it to the total, in segment order
            if (gi + 1 == gps) {
#pragma unroll
                for (int i = 0; i < NT_WIDE; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j) tot[i][j] = acc[i][j];
            } else {
#pragma unroll
                for (int i = 0; i < NT_WIDE; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j) tot[i][j] += acc[i][j];
            }
#pragma unroll
            for (int i = 0; i < NT_WIDE; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
        }
    }
    const int r = m0 + warp * 16 + g;
#pragma unroll
    for (int i = 0; i < NT_WIDE; ++i) {
        const int col = n0 + i * 8 + 2 * t;
        store2(e, r, col, tot[i][0], tot[i][1]);
        store2(e, r + 8, col, tot[i][2], tot[i][3]);
    }
}

// LAB: a spin that stands in for a collective in timing tests.
// Loads a weight range through L2 (L1 bypassed) so that the lines are resident when the linear that reads them runs: the loads are consumed (a
// load whose result is dead is dropped by ptxas, and `prefetch.global.L2` and `cp.async.bulk.prefetch.L2` measured as no-ops here). L2 is 24 MiB and a
// working set of up to 16 MiB re-reads at 1.0-1.3 TB/s against 0.25 TB/s from DRAM.
__device__ unsigned g_warm_sink;
__global__ void __launch_bounds__(256) l2_warm_kernel(const char* __restrict__ p, size_t chunks) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < chunks; i += (size_t)gridDim.x * blockDim.x) {
        const uint4 v = __ldcg(reinterpret_cast<const uint4*>(p + i * 16));
        if ((v.x ^ v.y ^ v.z ^ v.w) == 0x12345678u) g_warm_sink = v.x;     // the loads are consumed: they cannot be dropped
    }
}

__global__ void lab_spin_kernel(long long cycles) {
    const long long t0 = clock64();
    while (clock64() - t0 < cycles) {
    }
}

// ---------------------------------------------------------------------------------------------------------------
// MXINT8 weights (Segment B1; layout and quantizer: src/inkling2/mxfp8.rs). A weight is an int8 code (two's complement, -127..127) times a power-of-two
// scale (one scale byte, E8M0, for each 32 k of a row: 2^(e - 127), e in 27..134). The kernels turn the codes back into bf16 EXACTLY (a code has at most
// 7 significant bits, the scaled value is inside bf16's normal range) and run the bf16 kernels' m16n8k16 chains on them in the same order, so every
// output is the bf16 kernels' output on the dequantized weights, at every row count: only the bytes read from DRAM change.

// The bf16x2 multiplier 2^(e - 127) of a scale byte e, in both halves (the exponent field of a bf16 is its 8 bits above the 7 mantissa bits).
__device__ __forceinline__ u32 scale_mult(u32 e) {
    const u32 m = e << 7;
    return m | (m << 16);
}

// 4 int8 codes (the bytes of w) to two bf16x2 words scaled by `mult`. A code c as the f32 2^23 + (c + 128) (the sign bit of the byte flipped, then put in
// the low mantissa bits of 2^23) minus (2^23 + 128) is exactly c; two of them pack to a bf16x2 without rounding (|c| <= 127), and the product with the
// power-of-two scale is exact. The addend of the fma is -0 so that a zero code stays +0.
__device__ __forceinline__ uint2 dq4(u32 w, u32 mult) {
    const u32 u = w ^ 0x80808080u;     // c + 128 in each byte
    const float f0 = __uint_as_float(0x4B000000u | (u & 0xFFu)) - 8388736.f;
    const float f1 = __uint_as_float(0x4B000000u | ((u >> 8) & 0xFFu)) - 8388736.f;
    const float f2 = __uint_as_float(0x4B000000u | ((u >> 16) & 0xFFu)) - 8388736.f;
    const float f3 = __uint_as_float(0x4B000000u | (u >> 24)) - 8388736.f;
    u32 p01, p23, ra, rb;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(p01) : "f"(f1), "f"(f0));     // upper half first
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(p23) : "f"(f3), "f"(f2));
    asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(ra) : "r"(p01), "r"(mult), "r"(0x80008000u));
    asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(rb) : "r"(p23), "r"(mult), "r"(0x80008000u));
    return make_uint2(ra, rb);
}

// 8 codes (k + 0..7 of a chunk) to the uint4 of 8 bf16 the bf16 kernels load for them.
__device__ __forceinline__ uint4 dq8(const uint2 q, u32 mult) {
    const uint2 a = dq4(q.x, mult), b = dq4(q.y, mult);
    return make_uint4(a.x, a.y, b.x, b.y);
}

// The narrow kernel with FP8 weights: the same block / warp / chunk structure; a lane's 16-byte load now holds its 8 k of TWO chunks (a pair) and a
// 2-byte load their scales, a chunk's B fragment is dequantized in registers right before its mma.
template <int NT>
__global__ void __launch_bounds__(256) lin_narrow_fp8_kernel(const __nv_bfloat16* __restrict__ x, int ldx, const uint8_t* __restrict__ wq,
                                                             const uint8_t* __restrict__ ws, int k, int seg, Epi e) {
    gbp_pdl::pdl_wait();     // PDL: nothing is read or written before the predecessor has completed
    gbp_pdl::pdl_trigger();
    __shared__ float part[8][NT][32][4];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int m0 = blockIdx.y * 16, n0 = blockIdx.x * NT * 8;
    const int S = blockDim.x >> 5;
    float acc[NT][4];
#pragma unroll
    for (int i = 0; i < NT; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
    const int k0 = warp * seg, k1 = k0 + seg;     // seg % 64 == 0: whole pairs
    constexpr int KU = 12, PU = KU / 2;
    for (int kc = k0; kc < k1; kc += KC * KU) {
        uint4 xa[KU], xb[KU], wp[PU][NT];
        unsigned sc[PU][NT];
#pragma unroll
        for (int u = 0; u < KU; ++u) {
            const int kk = kc + u * KC + 8 * t;
            const bool on = kc + u * KC < k1;
            xa[u] = on ? ld_row(x, ldx, m0 + g, e.m, kk) : make_uint4(0u, 0u, 0u, 0u);
            xb[u] = on ? ld_row(x, ldx, m0 + g + 8, e.m, kk) : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (int p = 0; p < PU; ++p) {
            const int kp = kc + 64 * p;
#pragma unroll
            for (int i = 0; i < NT; ++i) {
                const int row = n0 + i * 8 + g;
                const bool ok = kp < k1 && row < e.n;
                wp[p][i] = ok ? __ldg(reinterpret_cast<const uint4*>(wq + (size_t)row * k + kp + 16 * t)) : make_uint4(0u, 0u, 0u, 0u);
                sc[p][i] = ok ? __ldg(reinterpret_cast<const unsigned short*>(ws + (size_t)row * (k / 32) + kp / 32)) : 0u;
            }
        }
#pragma unroll
        for (int u = 0; u < KU; ++u) {
            if (kc + u * KC < k1) {
#pragma unroll
                for (int i = 0; i < NT; ++i) {
                    const uint4 q = wp[u / 2][i];
                    const unsigned s = sc[u / 2][i];
                    const uint4 wb = (u & 1) ? dq8(make_uint2(q.z, q.w), scale_mult(s >> 8)) : dq8(make_uint2(q.x, q.y), scale_mult(s & 0xFFu));
                    chunk_mma(acc[i], xa[u], xb[u], wb);
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) part[warp][i][lane][j] = acc[i][j];
    __syncthreads();
    for (int idx = threadIdx.x; idx < NT * 32 * 2; idx += blockDim.x) {
        const int h = idx & 1, l = (idx >> 1) & 31, i = idx >> 6;
        float v0 = part[0][i][l][2 * h], v1 = part[0][i][l][2 * h + 1];
        for (int s = 1; s < S; ++s) {
            v0 += part[s][i][l][2 * h];
            v1 += part[s][i][l][2 * h + 1];
        }
        store2(e, m0 + (l >> 2) + 8 * h, n0 + i * 8 + 2 * (l & 3), v0, v1);
    }
}

// out [n][k] bf16 = the dequantized weights: one thread a (row, pair, lane t), the 16 codes it owns to its 8 k of each of the pair's two chunks.
__global__ void __launch_bounds__(256) dequant_fp8_kernel(const uint8_t* __restrict__ wq, const uint8_t* __restrict__ ws, __nv_bfloat16* __restrict__ out,
                                                          int n, int k) {
    const size_t pairs = (size_t)k / 64;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)n * pairs * 4) return;
    const int t = (int)(idx & 3);
    const size_t pr = idx >> 2, row = pr / pairs, p = pr % pairs;
    const uint4 q = __ldg(reinterpret_cast<const uint4*>(wq + row * k + p * 64 + 16 * t));
    const unsigned s = __ldg(reinterpret_cast<const unsigned short*>(ws + row * (k / 32) + 2 * p));
    __nv_bfloat16* o = out + row * k + p * 64 + 8 * t;
    *reinterpret_cast<uint4*>(o) = dq8(make_uint2(q.x, q.y), scale_mult(s & 0xFFu));
    *reinterpret_cast<uint4*>(o + 32) = dq8(make_uint2(q.z, q.w), scale_mult(s >> 8));
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------
// C ABI

// Segments of a K (the shape's alone, never the row count's): the most of 8 / 4 / 2 that divides K into whole 32-wide chunks of at least
// 512, else 1. K must be a positive multiple of 32.
GB_EXPORT int gb_inkling2_lin_segments(int k) {
    if (k <= 0 || k % KC) return 0;
    for (int s = 8; s >= 2; s /= 2)
        if (k % (KC * s) == 0 && k / s >= 512) return s;
    return 1;
}

template <int NT>
static void launch_narrow_fp8(const void* x, int ldx, const void* wq, const void* ws, int k, int seg, int S, int m, int n, const Epi& e,
                              cudaStream_t st) {
    const dim3 grid((unsigned)((n + NT * 8 - 1) / (NT * 8)), (unsigned)((m + 15) / 16));
    gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kInk2), lin_narrow_fp8_kernel<NT>, grid, dim3(32 * S), 0, st, static_cast<const __nv_bfloat16*>(x), ldx,
                        static_cast<const uint8_t*>(wq), static_cast<const uint8_t*>(ws), k, seg, e);
}

template <int NT>
static void launch_narrow(const void* x, int ldx, const void* w, int k, int seg, int S, int m, int n, const Epi& e, cudaStream_t st) {
    const dim3 grid((unsigned)((n + NT * 8 - 1) / (NT * 8)), (unsigned)((m + 15) / 16));
    gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kInk2), lin_narrow_kernel<NT>, grid, dim3(32 * S), 0, st, static_cast<const __nv_bfloat16*>(x), ldx,
                        static_cast<const __nv_bfloat16*>(w), k, seg, e);
}

// y = x @ w^T. x bf16 [m, ldx] (k used), w bf16 [n, k] row-major, y [m, ldy] per mode: 0 bf16, 1 f32, 2 f32 holding the bf16-rounded
// value (a TP partial ready for the fp32 rank-order sum), 3 f32 = cap * tanh(z / cap), -inf where col_base + col >= valid (the unembed
// tail). k % 32 == 0, ldx % 8 == 0, ldx >= k, ldy >= n, x and w 16-byte aligned. wide < 0: the default (wide from 65 rows, below it the 8-column
// narrow kernel); 0 / 1 / 2 / 3 force the 16-column narrow / wide / 8-column narrow / the first wide kernel
// (tests: all give the same bits; the wide one is lin_wide2_kernel when k and the segment are multiples of KG, else the first).
GB_EXPORT int gb_inkling2_lin(const void* x, int ldx, const void* w, void* y, int ldy, int m, int k, int n, int mode, float cap,
                              int col_base, int valid, int wide, void* stream) {
    const int S = gb_inkling2_lin_segments(k);
    if (m < 0 || n <= 0 || S == 0 || ldx < k || ldx % 8 || ldy < n || mode < 0 || mode > 3 || (mode == 3 && !(cap > 0.f)) || !x || !w ||
        !y || ((uintptr_t)x & 15) || ((uintptr_t)w & 15))
        return (int)cudaErrorInvalidValue;
    if (m == 0) return 0;
    const Epi e{y, ldy, m, n, mode, cap, col_base, valid};
    const int seg = k / S;
    cudaStream_t st = gb_stream(stream);
    const bool use_wide = wide < 0 ? m > 64 : (wide == 1 || wide == 3);
    if (!use_wide) {
        const bool thin = wide != 0;                     // the 8-column kernel by default (and forced by 2); 0 forces the 16-column one
        if (thin)
            launch_narrow<NT_THIN>(x, ldx, w, k, seg, S, m, n, e, st);
        else
            launch_narrow<NT_NARROW>(x, ldx, w, k, seg, S, m, n, e, st);
    } else {
        const dim3 grid((unsigned)((n + NT_WIDE * 8 - 1) / (NT_WIDE * 8)), (unsigned)((m + BM - 1) / BM));
        if (wide != 3 && k % KG == 0 && seg % KG == 0)
            lin_wide2_kernel<<<grid, 32 * WARPS_WIDE, 0, st>>>(static_cast<const __nv_bfloat16*>(x), ldx,
                                                               static_cast<const __nv_bfloat16*>(w), k, seg, e);
        else
            lin_wide_kernel<<<grid, 32 * WARPS_WIDE, 0, st>>>(static_cast<const __nv_bfloat16*>(x), ldx,
                                                              static_cast<const __nv_bfloat16*>(w), k, seg, e);
    }
    return GB_CHECK_LAUNCH();
}

// y = x @ w^T with MXFP8 weights (Segment B1): wq [n][k] e4m3 codes in the pair-interleaved layout and ws [n][k / 32] scale bytes of
// src/inkling2/mxfp8.rs, narrow kernel for any m (a prefill chunk's rows use gb_inkling2_dequant_fp8 and the wide kernels). Needs k % 64 == 0 and the
// segment (k / S) % 64 == 0; wq 16-byte aligned, ws 2-byte aligned. Every output equals gb_inkling2_lin's on the dequantized bf16 weights, at every m.
GB_EXPORT int gb_inkling2_lin_fp8(const void* x, int ldx, const void* wq, const void* ws, void* y, int ldy, int m, int k, int n, int mode,
                                  float cap, int col_base, int valid, void* stream) {
    const int S = gb_inkling2_lin_segments(k);
    if (m < 0 || n <= 0 || S == 0 || k % 64 || (k / S) % 64 || ldx < k || ldx % 8 || ldy < n || mode < 0 || mode > 3 ||
        (mode == 3 && !(cap > 0.f)) || !x || !wq || !ws || !y || ((uintptr_t)x & 15) || ((uintptr_t)wq & 15) || ((uintptr_t)ws & 1))
        return (int)cudaErrorInvalidValue;
    if (m == 0) return 0;
    const Epi e{y, ldy, m, n, mode, cap, col_base, valid};
    cudaStream_t st = gb_stream(stream);
    launch_narrow_fp8<NT_THIN>(x, ldx, wq, ws, k, k / S, S, m, n, e, st);
    return GB_CHECK_LAUNCH();
}

// out [n][k] bf16 row-major = the dequantized weights (the values gb_inkling2_lin_fp8 reads): the prefill's wide kernels read these. k % 64 == 0; out
// and wq 16-byte aligned.
GB_EXPORT int gb_inkling2_dequant_fp8(const void* wq, const void* ws, void* out, int n, int k, void* stream) {
    if (n <= 0 || k <= 0 || k % 64 || !wq || !ws || !out || ((uintptr_t)wq & 15) || ((uintptr_t)out & 15) || ((uintptr_t)ws & 1))
        return (int)cudaErrorInvalidValue;
    const size_t threads = (size_t)n * (k / 64) * 4;
    dequant_fp8_kernel<<<(unsigned)((threads + 255) / 256), 256, 0, gb_stream(stream)>>>(
        static_cast<const uint8_t*>(wq), static_cast<const uint8_t*>(ws), static_cast<__nv_bfloat16*>(out), n, k);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_inkling2_lab_spin(long long cycles, void* stream) {
    lab_spin_kernel<<<1, 1, 0, gb_stream(stream)>>>(cycles);
    return GB_CHECK_LAUNCH();
}

// Queues the loads of `bytes` bytes (a multiple of 16) at `p` into L2 and returns; meant for a second stream that runs during a collective.
GB_EXPORT int gb_inkling2_l2_warm(const void* p, long long bytes, void* stream) {
    if (!p || bytes <= 0) return 0;
    const size_t chunks = (size_t)bytes / 16;
    size_t blocks = (chunks + 255) / 256;
    if (blocks > 96) blocks = 96;
    l2_warm_kernel<<<(unsigned)blocks, 256, 0, gb_stream(stream)>>>(static_cast<const char*>(p), chunks);
    return GB_CHECK_LAUNCH();
}
