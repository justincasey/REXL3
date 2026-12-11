// gb-nvcc: --fmad=false
// QSA: the sparse-attention indexer of Qwen3.8-Flash-Next full-attention layers. Original REXL3 code, Victor Cruz.
//
// Every token is projected (by an EXL3 linear, outside) to 4 indexer query heads and one raw key of 128. Each complete
// 4-token block of raw keys is mean-pooled, RMS-normed and roped at the block's start. A query at position p keeps the
// 512 complete blocks (of the (p + 1) / 4 it can see) with the highest score sum_h relu(q_h . k_block) / sqrt(128), plus
// the incomplete block it sits in; it attends to those tokens only. Up to position 2050 that is every block, so dense
// attention is the same function there.
//
//   gb_qsa_stage   qk bf16 [rows][640] -> q f16 [rows][4][128] (RMS norm * w1, rope at the row position) and the raw
//                  keys f16 [rows][128]
//   gb_qsa_pool    each row whose position ends a block pools the block's 4 raw keys (rows of this batch, or the slot's
//                  raw ring for earlier positions) into the paged pool plane: f16 mean, RMS norm * w1, rope at the start
//   gb_qsa_ring    the last `ring` raw keys of each sequence into its slot's ring (indexed by position mod ring)
//   gb_qsa_scores  scores f32 [rows][nb_cap] of every block a row can see (other entries untouched)
//   gb_qsa_topk    per row: the selected blocks in ascending order, and their count
//   gb_qsa_attend  attention of a row over its selected blocks plus its tail block, in `parts` partial sums
//   gb_qsa_merge   combine the partial sums into bf16 [rows][NQ][256] (24 heads in the default build, 16 in `_q16`)
//
// The pool plane is paged like the KV cache: page `table[slot][4 j / 256]` holds blocks with j / 64 equal, at j % 64.
// Rows of one sequence are contiguous with contiguous positions (seq_start [n_seq + 1], seq_slot [n_seq]).
#include "common.cuh"
#include <cuda_bf16.h>

// Main attention: D = 256, 2 KV heads, and the query heads of the layer shape (24 for Qwen3.8-Flash-Next, 16 for the
// qwen4_moe trunk). The 16-head build is `qsa_q16.cu`; the sparse-attention kernels only touch NQ in `attend_k`/`merge_k`
// (the indexer's 4 heads are `NH`, independent of the layer shape), so one source covers both. Each build gets its own
// namespace (kernel symbols would otherwise collide at link time).
#ifndef GB_QSA_NQ
#define GB_QSA_NQ 24
#define GB_QSA_NS qsa
#define GB_QSA_EXPORT(name) name
#endif

namespace GB_QSA_NS {

constexpr int DK = 128;        // indexer head dim
constexpr int NH = 4;          // indexer query heads
constexpr int QK = (NH + 1) * DK;
constexpr int CR = 4;          // tokens per block
constexpr int PAGE = 256;      // tokens per KV page
constexpr int PB = PAGE / CR;  // blocks per page
constexpr int TOPK = 512;      // blocks kept per query
constexpr int RD = 64;         // rotary dims (pairs d, d + 32)
constexpr int D = 256, NQ = GB_QSA_NQ, NKV = 2, GRP = NQ / NKV;  // main attention
constexpr float LOG2E = 1.4426950408889634f;

__device__ __forceinline__ float bf(uint16_t v) { return __uint_as_float((uint32_t)v << 16); }
__device__ __forceinline__ float rh(float v) { return __half2float(__float2half_rn(v)); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ int seq_of(const int* seq_start, int n_seq, int r) {
    int s = 0;
    while (s + 1 < n_seq && seq_start[s + 1] <= r) ++s;
    return s;
}

// inverse frequency of rope pair i (of RD / 2), as the main attention computes it
// Inline double-precision log2(1+f) and exp2(f) (Chebyshev, |err| <= 1e-15): the libdevice pow()
// call this replaces allocated a 32-byte ABI stack frame in pool_k/stage_k.
__device__ __forceinline__ double qsa_log2_1p(double f) {
    const double t = 2.0 * f - 1.0;
    const double c[21] = {0.5431066063272242, 0.4950546725594648, -0.04246897678943053, 0.004857682971233253,
                          -0.0006250849758344025, 8.579810126566589e-05, -1.2267189104557654e-05, 1.80404306228224e-06,
                          -2.7083424840661536e-07, 4.130472061193504e-08, -6.378092798963078e-09, 9.948251555138851e-10,
                          -1.5646131744936357e-10, 2.4779620423615675e-11, -3.947816865091107e-12, 6.321994346698142e-13,
                          -1.0168037091243386e-13, 1.6339068560129244e-14, -2.579847148936565e-15, 4.212551646282433e-16,
                          -1.1454389610824063e-16};
    double b0 = c[20], b1 = 0.0;
#pragma unroll
    for (int j = 19; j >= 0; --j) { double nb = 2.0 * t * b0 - b1 + c[j]; b1 = b0; b0 = nb; }
    return b0 - t * b1;
}
__device__ __forceinline__ double qsa_exp2_frac(double f) {
    const double t = 2.0 * f - 1.0;
    const double c[12] = {1.4569998750129625, 0.49752486781044203, 0.04289311198967972, 0.0024714281639958823,
                          0.00010690611635801226, 3.7013814279846185e-06, 1.0682375359679143e-07, 2.6430328675962523e-09,
                          5.7226419361749437e-11, 1.101455589061255e-12, 1.9120059647102983e-14, 2.9755922334246345e-16};
    double b0 = c[11], b1 = 0.0;
#pragma unroll
    for (int j = 10; j >= 0; --j) { double nb = 2.0 * t * b0 - b1 + c[j]; b1 = b0; b0 = nb; }
    return b0 - t * b1;
}
__device__ __forceinline__ double qsa_pow(double x, double y) {
    int e; double m = frexp(x, &e);
    const double L = qsa_log2_1p(2.0 * m - 1.0) + (double)(e - 1);
    double t = y * L;
    int k = (int)floor(t);
    double f = t - (double)k;
    double r = qsa_exp2_frac(f);
    return ldexp(r, k);
}
__device__ __forceinline__ float inv_freq(float theta, int i) {
    return (float)qsa_pow((double)theta, -(double)(2 * i) / (double)RD);
}

// rope one 128-dim vector held one element per thread (d = threadIdx.x) through `sh`; result rounded to f16
__device__ __forceinline__ float rope_elem(float x, int d, int pos, const float* inv, float* sh) {
    sh[d] = x;
    __syncthreads();
    float o = x;
    if (d < RD) {
        const int i = d % (RD / 2);
        const float ang = (float)pos * inv[i];
        const float c = cosf(ang), s = sinf(ang);
        o = d < RD / 2 ? x * c - sh[d + RD / 2] * s : x * c + sh[d - RD / 2] * s;
    }
    __syncthreads();
    return rh(o);
}

__device__ __forceinline__ float block_sum128(float v, float* red) {
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    const float t = red[0] + red[1] + red[2] + red[3];
    __syncthreads();
    return t;
}

constexpr int ROWS_PER_CTA = 8;

// grid ceil(rows / ROWS_PER_CTA), block 160: warps 0..3 the query heads, warp 4 the raw key. All rows in a CTA share
// the 32 inverse frequencies, avoiding a slow FP64 polynomial for every query head on Ada.
__global__ void __launch_bounds__(160) stage_k(const uint16_t* __restrict__ qk, const float* __restrict__ qw,
                                               const int* __restrict__ positions, const int* __restrict__ pos3,
                                               __half* __restrict__ q, __half* __restrict__ kraw, int rows, float eps,
                                               float theta) {
    __shared__ float s_inv[RD / 2];
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (threadIdx.x < RD / 2) s_inv[lane] = inv_freq(theta, lane);
    __syncthreads();
    const int r0 = blockIdx.x * ROWS_PER_CTA, rn = min(ROWS_PER_CTA, rows - r0);
    for (int ri = 0; ri < rn; ++ri) {
        const int r = r0 + ri;
        const uint16_t* src = qk + (size_t)r * QK + w * DK;
        if (w == NH) {
            for (int d = lane; d < DK; d += 32) kraw[(size_t)r * DK + d] = __float2half_rn(bf(src[d]));
            continue;
        }
        float x[4];
        float ss = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            x[j] = bf(src[lane + 32 * j]);
            ss = ss + x[j] * x[j];
        }
        ss = warp_sum(ss);
        const float inv = 1.0f / sqrtf(ss / (float)DK + eps);
#pragma unroll
        for (int j = 0; j < 4; ++j) x[j] = rh((x[j] * inv) * qw[lane + 32 * j]);
        // rope pair (lane, lane + 32) sits in this lane as x[0], x[1]; with pos3 the pair takes its stream's axis (interleaved M-RoPE:
        // frequency pair i uses stream i % 3, H below 33 and W below 30 of the 32 pairs)
        const int axis = (lane % 3 == 1 && lane < 33) ? 1 : ((lane % 3 == 2 && lane < 30) ? 2 : 0);
        const int pi = pos3 ? pos3[r * 3 + axis] : positions[r];
        const float ang = (float)pi * s_inv[lane];
        const float c = cosf(ang), s = sinf(ang);
        const float a = x[0], b = x[1];
        x[0] = rh(a * c - b * s);
        x[1] = rh(b * c + a * s);
        __half* dst = q + ((size_t)r * NH + w) * DK;
#pragma unroll
        for (int j = 0; j < 4; ++j) dst[lane + 32 * j] = __float2half_rn(x[j]);
    }
}

// grid ceil(rows / ROWS_PER_CTA), block 128 (one thread per dim). Inverse frequencies are shared by all pooled rows.
__global__ void __launch_bounds__(DK) pool_k(const __half* __restrict__ kraw, const __half* __restrict__ ring,
                                             const float* __restrict__ kw, const int* __restrict__ positions,
                                             const int* __restrict__ blk3, const int* __restrict__ seq_start,
                                             const int* __restrict__ seq_slot, int n_seq, const int* __restrict__ table,
                                             int max_blocks, __half* __restrict__ pool, int rows, int ring_len, float eps,
                                             float theta) {
    __shared__ float red[4], sh[DK], s_inv[RD / 2];
    const int d = threadIdx.x;
    if (d < RD / 2) s_inv[d] = inv_freq(theta, d);
    __syncthreads();
    const int r0 = blockIdx.x * ROWS_PER_CTA, rn = min(ROWS_PER_CTA, rows - r0);
    for (int ri = 0; ri < rn; ++ri) {
        const int r = r0 + ri, p = positions[r];
        if (p % CR != CR - 1) continue;
        const int sq = seq_of(seq_start, n_seq, r);
        const int p0 = positions[seq_start[sq]], slot = seq_slot[sq];
        float sum = 0.f;
#pragma unroll
        for (int t = 0; t < CR; ++t) {
            const int q = p - (CR - 1) + t;
            const float v = q >= p0 ? __half2float(kraw[(size_t)(r - (p - q)) * DK + d])
                                    : __half2float(ring[((size_t)slot * ring_len + q % ring_len) * DK + d]);
            sum = sum + v;
        }
        const float m = rh(sum * 0.25f);
        const float ss = block_sum128(m * m, red);
        const float inv = 1.0f / sqrtf(ss / (float)DK + eps);
        const float y = rh((m * inv) * kw[d]);
        const int j = p / CR;
        // the block is roped at its start's position: the cache index (a text block) or the triple `blk3` carries for that row
        const int axis = (d % 3 == 1 && d < 33) ? 1 : ((d % 3 == 2 && d < 30) ? 2 : 0);
        const int rp = blk3 ? blk3[r * 3 + axis] : j * CR;
        const float o = rope_elem(y, d, rp, s_inv, sh);
        const int page = table[(size_t)slot * max_blocks + j / PB];
        pool[((size_t)page * PB + j % PB) * DK + d] = __float2half_rn(o);
    }
}

__global__ void __launch_bounds__(DK) ring_k(const __half* __restrict__ kraw, __half* __restrict__ ring,
                                             const int* __restrict__ positions, const int* __restrict__ seq_start,
                                             const int* __restrict__ seq_slot, int n_seq, int ring_len) {
    const int r = blockIdx.x, d = threadIdx.x;
    const int sq = seq_of(seq_start, n_seq, r);
    const int p_last = positions[seq_start[sq + 1] - 1], p = positions[r];
    if (p <= p_last - ring_len) return;
    ring[((size_t)seq_slot[sq] * ring_len + p % ring_len) * DK + d] = kraw[(size_t)r * DK + d];
}

constexpr int RG = 16;  // rows a scores CTA serves

// grid (ceil(nb_cap / 256), ceil(rows / RG)), block 256: one thread per block j, for every row of the group. Rows of one
// sequence are adjacent, so a thread reads its key once per run of rows with the same slot.
__global__ void __launch_bounds__(256) scores_k(const __half* __restrict__ q, const __half* __restrict__ pool,
                                                const int* __restrict__ table, int max_blocks,
                                                const int* __restrict__ row_slot, const int* __restrict__ positions,
                                                float* __restrict__ scores, int rows, int nb_cap, float scale) {
    __shared__ float qs[RG][NH * DK];
    __shared__ int nbq_s[RG], slot_s[RG];
    __shared__ int nbq_max;
    const int r0 = blockIdx.y * RG, rn = min(RG, rows - r0);
    if (threadIdx.x < RG) {
        const int r = r0 + min((int)threadIdx.x, rn - 1);
        nbq_s[threadIdx.x] = (positions[r] + 1) / CR;
        slot_s[threadIdx.x] = row_slot[r];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int mx = 0;
        for (int k = 0; k < rn; ++k) mx = max(mx, nbq_s[k]);
        nbq_max = mx;
    }
    __syncthreads();
    const int j0 = blockIdx.x * 256;
    if (j0 >= nbq_max) return;
    for (int i = threadIdx.x; i < rn * NH * DK; i += 256) qs[i / (NH * DK)][i % (NH * DK)] = __half2float(q[(size_t)r0 * NH * DK + i]);
    __syncthreads();
    const int j = j0 + threadIdx.x;
    if (j >= nbq_max) return;
    __half2 key[DK / 2];
    int key_slot = -1;
    for (int k = 0; k < rn; ++k) {
        if (j >= nbq_s[k]) continue;
        if (slot_s[k] != key_slot) {
            key_slot = slot_s[k];
            const int page = table[(size_t)key_slot * max_blocks + j / PB];
            const uint4* kp = reinterpret_cast<const uint4*>(pool + ((size_t)page * PB + j % PB) * DK);
#pragma unroll
            for (int c = 0; c < DK / 8; ++c) {
                const uint4 u = kp[c];
                const __half2* h2 = reinterpret_cast<const __half2*>(&u);
#pragma unroll
                for (int e = 0; e < 4; ++e) key[c * 4 + e] = h2[e];
            }
        }
        float dot[NH] = {0.f, 0.f, 0.f, 0.f};
        const float* qk = qs[k];
#pragma unroll
        for (int c = 0; c < DK / 2; ++c) {
            const float2 kf = __half22float2(key[c]);
#pragma unroll
            for (int h = 0; h < NH; ++h) dot[h] = dot[h] + qk[h * DK + 2 * c] * kf.x + qk[h * DK + 2 * c + 1] * kf.y;
        }
        float sc = 0.f;
#pragma unroll
        for (int h = 0; h < NH; ++h) sc = sc + fmaxf(dot[h], 0.f);
        scores[(size_t)(r0 + k) * nb_cap + j] = sc * scale;
    }
}

// grid rows, block 1024. Scores are >= 0, so their bit patterns order like the values.
__global__ void __launch_bounds__(1024) topk_k(const float* __restrict__ scores, const int* __restrict__ positions,
                                               int nb_cap, int* __restrict__ sel, int* __restrict__ sel_n) {
    __shared__ unsigned hist[256];
    __shared__ unsigned whist[32][256];
    __shared__ unsigned sh_prefix, sh_need;
    __shared__ int wsum[32], weq[32];
    __shared__ int sh_base_gt, sh_base_eq;
    const int r = blockIdx.x, t = threadIdx.x;
    const int nbq = (positions[r] + 1) / CR;
    int* out = sel + (size_t)r * TOPK;
    if (nbq <= TOPK) {
        for (int i = t; i < nbq; i += blockDim.x) out[i] = i;
        if (t == 0) sel_n[r] = nbq;
        return;
    }
    const unsigned* s = reinterpret_cast<const unsigned*>(scores + (size_t)r * nb_cap);
    // radix select of the TOPK-th largest bit pattern, 8 bits a pass from the top
    unsigned prefix = 0, need = TOPK;
    const int nwarps = blockDim.x >> 5, wid = t >> 5, ln = t & 31;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = t; i < 32 * 256; i += blockDim.x) whist[i / 256][i % 256] = 0;
        __syncthreads();
        const unsigned hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        // scores cluster in a few bins: lanes with the same digit add once (warp-private bins, no cross-warp contention)
        const int span = (nbq + 31) / 32 * 32;
        for (int i = t; i < span; i += blockDim.x) {
            const unsigned v = i < nbq ? s[i] : 0u;
            const bool in = i < nbq && (v & hi_mask) == prefix;
            const unsigned dgt = in ? ((v >> shift) & 255u) : 256u;
            const unsigned peers = __match_any_sync(0xffffffffu, dgt);
            if (in && ln == __ffs(peers) - 1) whist[wid][dgt] += __popc(peers);
        }
        __syncthreads();
        for (int b = t; b < 256; b += blockDim.x) {
            unsigned c = 0;
            for (int w = 0; w < nwarps; ++w) c += whist[w][b];
            hist[b] = c;
        }
        __syncthreads();
        if (t == 0) {
            unsigned acc = 0;
            int dgt = 255;
            for (; dgt > 0; --dgt) {
                if (acc + hist[dgt] >= need) break;
                acc += hist[dgt];
            }
            sh_prefix = prefix | ((unsigned)dgt << shift);
            sh_need = need - acc;
        }
        __syncthreads();
        prefix = sh_prefix;
        need = sh_need;
    }
    // prefix is the threshold pattern; take every greater one and the first `need` equal ones, in index order
    if (t == 0) { sh_base_gt = 0; sh_base_eq = 0; }
    __syncthreads();
    const int lane = ln, w = wid, nw = nwarps;
    const unsigned lt = (1u << lane) - 1u;
    for (int i0 = 0; i0 < nbq; i0 += blockDim.x) {
        const int i = i0 + t;
        const unsigned v = i < nbq ? s[i] : 0u;
        const bool gt = i < nbq && v > prefix, eq = i < nbq && v == prefix;
        // rank of an equal pattern among the equal ones before it, to keep exactly `need` of them
        const unsigned beq = __ballot_sync(0xffffffffu, eq);
        if (lane == 0) weq[w] = __popc(beq);
        __syncthreads();
        int eq_before = sh_base_eq + __popc(beq & lt);
        for (int k = 0; k < w; ++k) eq_before += weq[k];
        const bool take = gt || (eq && eq_before < (int)need);
        const unsigned bt = __ballot_sync(0xffffffffu, take);
        if (lane == 0) wsum[w] = __popc(bt);
        __syncthreads();
        int at = sh_base_gt + __popc(bt & lt);
        for (int k = 0; k < w; ++k) at += wsum[k];
        if (take) out[at] = i;
        __syncthreads();
        if (t == 0) {
            int tk = 0, te = 0;
            for (int k = 0; k < nw; ++k) {
                tk += wsum[k];
                te += weq[k];
            }
            sh_base_gt += tk;
            sh_base_eq += te;
        }
        __syncthreads();
    }
    if (t == 0) sel_n[r] = TOPK;
}

constexpr int TB = 8;  // tokens a warp works on at once. Part of the arithmetic: the running max moves once per TB tokens
constexpr int ATTEND_HPW = 4;           // query heads a warp of attend_h serves (MEASURED at 4,096 rows: 90.9 ms -> 50.2 ms a layer)
constexpr int ATTEND_H_MIN_ROWS = 64;  // rows from which gb_qsa_attend runs attend_h

// grid (rows, NKV, parts), block 32 * GRP: warp w is q head kvh * GRP + w
__global__ void __launch_bounds__(32 * GRP) attend_k(const __nv_bfloat16* __restrict__ qm, const __nv_bfloat16* __restrict__ kc,
                                                     const __nv_bfloat16* __restrict__ vc, const int* __restrict__ table,
                                                     int max_blocks, const int* __restrict__ row_slot,
                                                     const int* __restrict__ positions, const int* __restrict__ sel,
                                                     const int* __restrict__ sel_n, float* __restrict__ part_o,
                                                     float* __restrict__ part_m, float* __restrict__ part_l, int parts) {
    const int r = blockIdx.x, kvh = blockIdx.y, part = blockIdx.z;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int head = kvh * GRP + w;
    const int p = positions[r], nbq = (p + 1) / CR, n = sel_n[r];
    const int total = CR * n + (p - CR * nbq + 1);
    const int a = (int)((long long)total * part / parts), b = (int)((long long)total * (part + 1) / parts);
    const int slot = row_slot[r];
    const int* sl = sel + (size_t)r * TOPK;
    const int* tb = table + (size_t)slot * max_blocks;
    // q scaled by 1/16 * log2(e), 8 dims a lane
    float qv[8];
    {
        const uint4 u = reinterpret_cast<const uint4*>(qm + ((size_t)r * NQ + head) * D)[lane];
        const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float2 f = __bfloat1622float2(h2[e]);
            qv[2 * e] = f.x * (0.0625f * LOG2E);
            qv[2 * e + 1] = f.y * (0.0625f * LOG2E);
        }
    }
    // All 12 warps consume the same K/V token rows. Eight loader warps stage each row with two coalesced 512-byte
    // warp transactions instead of every consumer repeating the same scattered global gathers.
    __shared__ uint4 s_k[TB][32], s_v[TB][32];
    float m = -INFINITY, l = 0.f, o[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) o[e] = 0.f;
    for (int i0 = a; i0 < b; i0 += TB) {
        float sc[TB];
        if (w < TB) {
            const int i = i0 + w;
            const int ii = i < b ? i : a;
            const int tok = ii < CR * n ? CR * sl[ii / CR] + ii % CR : CR * nbq + (ii - CR * n);
            const size_t off = (((size_t)tb[tok / PAGE] * PAGE + tok % PAGE) * NKV + kvh) * D;
            s_k[w][lane] = reinterpret_cast<const uint4*>(kc + off)[lane];
            s_v[w][lane] = reinterpret_cast<const uint4*>(vc + off)[lane];
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < TB; ++k) {
            const uint4 ku = s_k[k][lane];
            const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&ku);
            float d = 0.f;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float2 f = __bfloat1622float2(h2[e]);
                d = d + qv[2 * e] * f.x + qv[2 * e + 1] * f.y;
            }
            sc[k] = warp_sum(d);
        }
        float mx = m;
#pragma unroll
        for (int k = 0; k < TB; ++k)
            if (i0 + k < b) mx = fmaxf(mx, sc[k]);
        const float corr = exp2f(m - mx);
        l = l * corr;
#pragma unroll
        for (int e = 0; e < 8; ++e) o[e] = o[e] * corr;
#pragma unroll
        for (int k = 0; k < TB; ++k) {
            if (i0 + k >= b) continue;
            const float pk = exp2f(sc[k] - mx);
            l = l + pk;
            const uint4 vu = s_v[k][lane];
            const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&vu);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float2 f = __bfloat1622float2(h2[e]);
                o[2 * e] = o[2 * e] + pk * f.x;
                o[2 * e + 1] = o[2 * e + 1] + pk * f.y;
            }
        }
        m = mx;
        __syncthreads();
    }
    const size_t pi = ((size_t)r * NQ + head) * parts + part;
    float* po = part_o + pi * D + lane * 8;
#pragma unroll
    for (int e = 0; e < 8; ++e) po[e] = o[e];
    if (lane == 0) {
        part_m[pi] = m;
        part_l[pi] = l;
    }
}

// attend_k with HPW query heads a warp (block 32 * GRP / HPW): the 8-token K/V loads, their address arithmetic and the bf16 widening are
// done once for the warp's heads instead of once per head. Every head's own arithmetic is attend_k's, expression for expression and in
// the same order (this file is --fmad=false), so a head's part_o / part_m / part_l are attend_k's bit for bit; only the number of
// instructions and L1 loads a (token, head) costs changes. Grid as attend_k: (rows, NKV, parts).
template <int HPW, int TBH>
__global__ void __launch_bounds__(32 * (GRP / HPW))
    attend_h(const __nv_bfloat16* __restrict__ qm, const __nv_bfloat16* __restrict__ kc, const __nv_bfloat16* __restrict__ vc,
             const int* __restrict__ table, int max_blocks, const int* __restrict__ row_slot, const int* __restrict__ positions,
             const int* __restrict__ sel, const int* __restrict__ sel_n, float* __restrict__ part_o, float* __restrict__ part_m,
             float* __restrict__ part_l, int parts) {
    static_assert(GRP % HPW == 0, "heads a warp must divide the group");
    const int r = blockIdx.x, kvh = blockIdx.y, part = blockIdx.z;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int head0 = kvh * GRP + w * HPW;
    const int p = positions[r], nbq = (p + 1) / CR, n = sel_n[r];
    const int total = CR * n + (p - CR * nbq + 1);
    const int a = (int)((long long)total * part / parts), b = (int)((long long)total * (part + 1) / parts);
    const int slot = row_slot[r];
    const int* sl = sel + (size_t)r * TOPK;
    const int* tb = table + (size_t)slot * max_blocks;
    float qv[HPW][8];
#pragma unroll
    for (int h = 0; h < HPW; ++h) {
        const uint4 u = reinterpret_cast<const uint4*>(qm + ((size_t)r * NQ + head0 + h) * D)[lane];
        const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float2 f = __bfloat1622float2(h2[e]);
            qv[h][2 * e] = f.x * (0.0625f * LOG2E);
            qv[h][2 * e + 1] = f.y * (0.0625f * LOG2E);
        }
    }
    float m[HPW], l[HPW], o[HPW][8];
#pragma unroll
    for (int h = 0; h < HPW; ++h) {
        m[h] = -INFINITY;
        l[h] = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) o[h][e] = 0.f;
    }
    for (int i0 = a; i0 < b; i0 += TBH) {
        uint4 ku[TBH], vu[TBH];
#pragma unroll
        for (int k = 0; k < TBH; ++k) {
            const int i = i0 + k;
            const int ii = i < b ? i : a;
            const int tok = ii < CR * n ? CR * sl[ii / CR] + ii % CR : CR * nbq + (ii - CR * n);
            const size_t off = (((size_t)tb[tok / PAGE] * PAGE + tok % PAGE) * NKV + kvh) * D;
            ku[k] = reinterpret_cast<const uint4*>(kc + off)[lane];
            vu[k] = reinterpret_cast<const uint4*>(vc + off)[lane];
        }
        float sc[HPW][TBH];
#pragma unroll
        for (int k = 0; k < TBH; ++k) {
            const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&ku[k]);
            float kf[8];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float2 f = __bfloat1622float2(h2[e]);
                kf[2 * e] = f.x;
                kf[2 * e + 1] = f.y;
            }
#pragma unroll
            for (int h = 0; h < HPW; ++h) {
                float d = 0.f;
#pragma unroll
                for (int e = 0; e < 4; ++e) d = d + qv[h][2 * e] * kf[2 * e] + qv[h][2 * e + 1] * kf[2 * e + 1];
                sc[h][k] = warp_sum(d);
            }
        }
        float mx[HPW];
#pragma unroll
        for (int h = 0; h < HPW; ++h) {
            mx[h] = m[h];
#pragma unroll
            for (int k = 0; k < TBH; ++k)
                if (i0 + k < b) mx[h] = fmaxf(mx[h], sc[h][k]);
            const float corr = exp2f(m[h] - mx[h]);
            l[h] = l[h] * corr;
#pragma unroll
            for (int e = 0; e < 8; ++e) o[h][e] = o[h][e] * corr;
        }
#pragma unroll
        for (int k = 0; k < TBH; ++k) {
            if (i0 + k >= b) continue;
            const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&vu[k]);
            float vf[8];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float2 f = __bfloat1622float2(h2[e]);
                vf[2 * e] = f.x;
                vf[2 * e + 1] = f.y;
            }
#pragma unroll
            for (int h = 0; h < HPW; ++h) {
                const float pk = exp2f(sc[h][k] - mx[h]);
                l[h] = l[h] + pk;
#pragma unroll
                for (int e = 0; e < 8; ++e) o[h][e] = o[h][e] + pk * vf[e];
            }
        }
#pragma unroll
        for (int h = 0; h < HPW; ++h) m[h] = mx[h];
    }
#pragma unroll
    for (int h = 0; h < HPW; ++h) {
        const size_t pi = ((size_t)r * NQ + head0 + h) * parts + part;
        float* po = part_o + pi * D + lane * 8;
#pragma unroll
        for (int e = 0; e < 8; ++e) po[e] = o[h][e];
        if (lane == 0) {
            part_m[pi] = m[h];
            part_l[pi] = l[h];
        }
    }
}

// grid (rows, NQ), block D
__global__ void __launch_bounds__(D) merge_k(const float* __restrict__ part_o, const float* __restrict__ part_m,
                                             const float* __restrict__ part_l, __nv_bfloat16* __restrict__ out, int parts) {
    const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const size_t base = ((size_t)r * NQ + h) * parts;
    float mx = -INFINITY;
    for (int k = 0; k < parts; ++k) mx = fmaxf(mx, part_m[base + k]);
    float l = 0.f, o = 0.f;
    for (int k = 0; k < parts; ++k) {
        const float mk = part_m[base + k];
        if (mk == -INFINITY) continue;
        const float c = exp2f(mk - mx);
        l = l + part_l[base + k] * c;
        o = o + part_o[(base + k) * D + d] * c;
    }
    out[((size_t)r * NQ + h) * D + d] = __float2bfloat16_rn(o / l);
}

}  // namespace GB_QSA_NS

// The stage/pool/ring/scores/selection launchers read no query-head count: a shape build (`qsa_q16.cu`) compiles this
// source again for its own attend/merge only, so the shared launchers are emitted once.
#ifndef GB_QSA_SKIP_SHARED
GB_EXPORT int gb_qsa_stage(const void* qk, const void* qw, const int* positions, void* q, void* kraw, int rows, float eps,
                           float theta, void* stream) {
    if (rows < 0) return (int)cudaErrorInvalidValue;
    if (rows == 0) return 0;
    const int blocks = (rows + GB_QSA_NS::ROWS_PER_CTA - 1) / GB_QSA_NS::ROWS_PER_CTA;
    GB_QSA_NS::stage_k<<<blocks, 160, 0, gb_stream(stream)>>>((const uint16_t*)qk, (const float*)qw, positions, nullptr,
                                                        (__half*)q, (__half*)kraw, rows, eps, theta);
    return GB_CHECK_LAUNCH();
}

// As gb_qsa_stage with interleaved M-RoPE: pos3 int32[rows][3] replaces the row position.
GB_EXPORT int gb_qsa_stage_mrope(const void* qk, const void* qw, const int* pos3, void* q, void* kraw, int rows, float eps,
                                 float theta, void* stream) {
    if (rows < 0 || !pos3) return (int)cudaErrorInvalidValue;
    if (rows == 0) return 0;
    const int blocks = (rows + GB_QSA_NS::ROWS_PER_CTA - 1) / GB_QSA_NS::ROWS_PER_CTA;
    GB_QSA_NS::stage_k<<<blocks, 160, 0, gb_stream(stream)>>>((const uint16_t*)qk, (const float*)qw, nullptr, pos3,
                                                        (__half*)q, (__half*)kraw, rows, eps, theta);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_qsa_pool(const void* kraw, const void* ring, const void* kw, const int* positions, const int* seq_start,
                          const int* seq_slot, int n_seq, const int* table, int max_blocks, void* pool, int rows,
                          int ring_len, float eps, float theta, void* stream) {
    if (rows < 0 || n_seq <= 0 || ring_len < GB_QSA_NS::CR) return (int)cudaErrorInvalidValue;
    if (rows == 0) return 0;
    const int blocks = (rows + GB_QSA_NS::ROWS_PER_CTA - 1) / GB_QSA_NS::ROWS_PER_CTA;
    GB_QSA_NS::pool_k<<<blocks, GB_QSA_NS::DK, 0, gb_stream(stream)>>>((const __half*)kraw, (const __half*)ring, (const float*)kw,
                                                           positions, nullptr, seq_start, seq_slot, n_seq, table, max_blocks,
                                                           (__half*)pool, rows, ring_len, eps, theta);
    return GB_CHECK_LAUNCH();
}

// As gb_qsa_pool with interleaved M-RoPE: blk3 int32[rows][3] is the row's pooled block's (T, H, W) rope position.
GB_EXPORT int gb_qsa_pool_mrope(const void* kraw, const void* ring, const void* kw, const int* positions, const int* blk3,
                                const int* seq_start, const int* seq_slot, int n_seq, const int* table, int max_blocks,
                                void* pool, int rows, int ring_len, float eps, float theta, void* stream) {
    if (rows < 0 || n_seq <= 0 || ring_len < GB_QSA_NS::CR || !blk3) return (int)cudaErrorInvalidValue;
    if (rows == 0) return 0;
    const int blocks = (rows + GB_QSA_NS::ROWS_PER_CTA - 1) / GB_QSA_NS::ROWS_PER_CTA;
    GB_QSA_NS::pool_k<<<blocks, GB_QSA_NS::DK, 0, gb_stream(stream)>>>((const __half*)kraw, (const __half*)ring, (const float*)kw,
                                                           positions, blk3, seq_start, seq_slot, n_seq, table, max_blocks,
                                                           (__half*)pool, rows, ring_len, eps, theta);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_qsa_ring(const void* kraw, void* ring, const int* positions, const int* seq_start, const int* seq_slot,
                          int n_seq, int rows, int ring_len, void* stream) {
    if (rows < 0 || n_seq <= 0 || ring_len <= 0) return (int)cudaErrorInvalidValue;
    if (rows == 0) return 0;
    GB_QSA_NS::ring_k<<<rows, GB_QSA_NS::DK, 0, gb_stream(stream)>>>((const __half*)kraw, (__half*)ring, positions, seq_start, seq_slot,
                                                         n_seq, ring_len);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_qsa_scores(const void* q, const void* pool, const int* table, int max_blocks, const int* row_slot,
                            const int* positions, void* scores, int rows, int nb_cap, void* stream) {
    if (rows < 0 || nb_cap <= 0) return (int)cudaErrorInvalidValue;
    if (rows == 0) return 0;
    const dim3 grid((nb_cap + 255) / 256, (rows + GB_QSA_NS::RG - 1) / GB_QSA_NS::RG);
    GB_QSA_NS::scores_k<<<grid, 256, 0, gb_stream(stream)>>>((const __half*)q, (const __half*)pool, table, max_blocks, row_slot,
                                                       positions, (float*)scores, rows, nb_cap, 1.0f / sqrtf((float)GB_QSA_NS::DK));
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_qsa_topk(const void* scores, const int* positions, int rows, int nb_cap, int* sel, int* sel_n,
                          void* stream) {
    if (rows < 0 || nb_cap <= 0) return (int)cudaErrorInvalidValue;
    if (rows == 0) return 0;
    GB_QSA_NS::topk_k<<<rows, 1024, 0, gb_stream(stream)>>>((const float*)scores, positions, nb_cap, sel, sel_n);
    return GB_CHECK_LAUNCH();
}

#endif  // GB_QSA_SKIP_SHARED

GB_EXPORT int GB_QSA_EXPORT(gb_qsa_attend)(const void* q, const void* k_cache, const void* v_cache, const int* table, int max_blocks,
                            const int* row_slot, const int* positions, const int* sel, const int* sel_n, void* part_o,
                            void* part_m, void* part_l, int rows, int parts, void* stream) {
    if (rows < 0 || parts <= 0) return (int)cudaErrorInvalidValue;
    if (rows == 0) return 0;
    const dim3 grid(rows, GB_QSA_NS::NKV, parts);
    // many rows (a prefill chunk): four heads a warp, the same bits as one head a warp (see attend_h); the decode windows' few rows
    // keep the twelve-warp block, whose grid fills the SMs through `parts`
    if (rows >= GB_QSA_NS::ATTEND_H_MIN_ROWS) {
        GB_QSA_NS::attend_h<GB_QSA_NS::ATTEND_HPW, GB_QSA_NS::TB><<<grid, 32 * (GB_QSA_NS::GRP / GB_QSA_NS::ATTEND_HPW), 0,
                                                                    gb_stream(stream)>>>(
            (const __nv_bfloat16*)q, (const __nv_bfloat16*)k_cache, (const __nv_bfloat16*)v_cache, table, max_blocks, row_slot,
            positions, sel, sel_n, (float*)part_o, (float*)part_m, (float*)part_l, parts);
        return GB_CHECK_LAUNCH();
    }
    GB_QSA_NS::attend_k<<<grid, 32 * GB_QSA_NS::GRP, 0, gb_stream(stream)>>>(
        (const __nv_bfloat16*)q, (const __nv_bfloat16*)k_cache, (const __nv_bfloat16*)v_cache, table, max_blocks, row_slot,
        positions, sel, sel_n, (float*)part_o, (float*)part_m, (float*)part_l, parts);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int GB_QSA_EXPORT(gb_qsa_merge)(const void* part_o, const void* part_m, const void* part_l, void* out, int rows, int parts,
                           void* stream) {
    if (rows < 0 || parts <= 0) return (int)cudaErrorInvalidValue;
    if (rows == 0) return 0;
    const dim3 grid(rows, GB_QSA_NS::NQ);
    GB_QSA_NS::merge_k<<<grid, GB_QSA_NS::D, 0, gb_stream(stream)>>>((const float*)part_o, (const float*)part_m, (const float*)part_l,
                                                         (__nv_bfloat16*)out, parts);
    return GB_CHECK_LAUNCH();
}
