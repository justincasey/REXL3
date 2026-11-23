// gb-nvcc: --fmad=false
// Inkling 2's DSpark drafter on one TP rank (the port spec §4, the DSpark reference oracle; vLLM PR #67325 @1448919f
// vllm/models/inkling2/nvidia/{dspark.py, ops/dspark.py}). The Rust side (src/inkling2/dspark.rs) strings these kernels together with
// the bf16-input linear (inkling2_linear.cu), the vocabulary top-k exchange (inkling2_vocab.cu) and the family's rank-order fp32
// all-reduce. Every kernel is row-invariant: a row's bits are a function of its own inputs, its slot's cached context and its position,
// never of the other rows of the call, their number or the launch shape. Fixed arithmetic, per kernel:
//
//   mix_norm     m = sum_i alpha[mix][i] * f_i  (double, taps in order);  out = bf16(float((m * inv) * w)),
//                inv = 1 / sqrt(ss / H + 1e-6), ss = sum m^2 (double: 9 columns a thread in order, shfl_xor tree, warps in order)
//   rmsnorm / add_norm / block_input   the same norm over a bf16 row (add_norm first forms h' = bf16(h + sum) with one fp32 add)
//   head prep    per head of 128: the same norm (4 warps), then neox RoPE: ang = fp32(pos * inv_freq[i]),
//                inv_freq[i] = fp32(1 / fp32(1e6 ^ (2i / 128))), c / s = fp32(cos / sin(double(ang))),
//                out = bf16(float(x1 * c - x2 * s)) / bf16(float(x2 * c + x1 * s)) in double
//   attention    ctx keys in 256-key tiles at absolute multiples of 256, 16 tiles a partial (CTA), then the block's 8 keys as the last
//                partial. Per tile: s = fp32(q . k) (fmaf chain over d ascending) * fp32(128^-1/2); m' = max(m, max_j s);
//                p_j = expf(s_j - m'); c = expf(m - m'); l = l * c + sum_j p_j (lane-strided sums, shfl_xor tree);
//                o = o * c, then o = fmaf(p_j, v_j, o) over the tile's keys in order. Merge: M = max m, L = sum l * expf(m - M),
//                O = sum o * expf(m - M) over the partials in order; out = bf16(O / L)
//   silu_mul     a = bf16(float(g / (1 + exp(-g)) * u)) in double
//   markov_step  raw = fp32(dot + fp32(ctx + bias)), dot over [state | w1(prev)] (16 a lane in order, shfl_xor tree); then the gate in
//                bf16 steps (V:n/ops/dspark.py `_markov_gate_kernel`), sigmoid / tanh in double
//   markov_logits bias = bf16(dot + fold_b) (8 a lane in order, shfl_xor tree); x = bf16(base + bias);
//                logit = bf16(float(30 * tanh(x / 30))) in double; -inf past the valid vocabulary
//   fold         fold_W = bf16(float(U . W_out)), fold_b = bf16(float(U . b_out)): double, k ascending
//
// Two models share these kernels. The Small (hidden 4,608, 8 taps, 6 mixes, 6 query heads a KV head) and the Mini (hidden 2,304, 4 taps,
// 4 mixes, 3 query heads a KV head) differ only in template parameters, each launch dispatching on the sizes it is given; the Small's
// instantiations compile to what they were before the Mini existed. A norm row is always PER = 9 columns a thread in order, so a row
// takes NT = H / 9 threads (512 at 4,608, 256 at 2,304): the summation tree of a norm is the same fold of 9 columns, then the warp
// shfl_xor tree, then the warps in order, with 16 warps at 4,608 and 8 at 2,304 (the sum itself is double: the oracle's float64 sum
// differs from it by rounding at 2^-53 of the sum, which moves a bf16 output only when a value sits within that of a rounding tie).
// The Mini's linears are dense EXL3 launches (inkling2/linear.rs `exl3_project`, one a tensor, each with its own output buffer), so the
// kernels that read a projection take its separate q / k / v / gate / up buffers by pointer and stride, and add_norm reads a bf16 branch
// output when the linear stored one (the Small's linear stores an fp32 holding a bf16: both add the same value).
//
// Layer 2's page plane (the global layer's context K/V at the target's page ids) is bf16 `[page][256][kvrow]`, or int8 (`plane8`):
// a page is int8 values `[256][kvrow]` (K heads then V heads, the bf16 row's order), then one signed exponent byte per (position,
// K|V head) `[256][2 nkv]` (K heads, then V heads): 256 x (kvrow + 2 nkv) bytes. The quantiser is nemotron_kv8.cuh's (the target's
// int8 KV): over the head's 128 values of the bf16 K/V the bf16 plane would hold, e = kv8::exponent_i8(amax) (the smallest e with
// amax / 2^e <= 127, clamped to [-24, 8]), q = kv8::quant_i8 (rint at 2^-e, nearest even, saturated to +-127). A position's bytes are
// a function of its own row (per-position scale: chunking and rewrites give the same bytes). The attention dequantises in the tile
// load as k = fp32(q) * 2^e (exact in fp32, and in bf16) and the rest is the bf16 path's arithmetic. The rings and the block's own
// keys stay bf16.

#include <math.h>
#include <stdint.h>

#include "common.cuh"
#include "nemotron_kv8.cuh"
#include "pdl.cuh"

namespace {

typedef __nv_bfloat16 bf16;

constexpr int H_FOLD = 4608;  // the Small's width: fold_kernel only (the Small's fold of its bf16 unembed)
constexpr int D = 128;
constexpr int HALF = 64;
constexpr int BLK = 8;
constexpr int RANK = 256;
constexpr int RNN_OUT = 3 * RANK;
constexpr int RNN_LO = 2 * RANK;
constexpr int TILE = 256;
constexpr int GROUP = 16;
constexpr int PER = 9;  // columns of a norm row a thread owns (c = tid + NT j, j ascending); NT = H / PER
constexpr int ATT_THREADS = 256;
constexpr int WINDOW = 1024;
constexpr double EPS = 1e-6;

// Attention tiling of a model: GQA query heads share a KV head, QV query vectors of one (request, KV head) (GQA heads x 8 rows), a thread
// accumulates PV_Q of them (two halves of 128 threads).
template <int GQA>
struct AttG {
    static constexpr int QV = GQA * BLK;
    static constexpr int PV_Q = QV / 2;
    static constexpr int SMEM = (QV * D + QV * TILE + 3 * QV) * 4 + TILE * 8 + TILE * 8;
};

__device__ __forceinline__ float bf(bf16 x) { return __bfloat162float(x); }
__device__ __forceinline__ bf16 tobf(float x) { return __float2bfloat16_rn(x); }
__device__ __forceinline__ bf16 tobf_d(double x) { return __float2bfloat16_rn((float)x); }
__device__ __forceinline__ float rbf(float x) { return bf(tobf(x)); }

__device__ __forceinline__ double warp_sum_d(double v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_sum_f(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float warp_max_f(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// Sum over a block of NT threads: shfl_xor tree in each warp (lane 0's value), then the warps in order by thread 0. `sh` holds
// NT / 32 + 1 doubles.
template <int NT>
__device__ double block_sum_d(double v, double* sh) {
    v = warp_sum_d(v);
    const int w = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) sh[w] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        double t = 0.0;
        for (int i = 0; i < NT / 32; ++i) t += sh[i];
        sh[NT / 32] = t;
    }
    __syncthreads();
    const double t = sh[NT / 32];
    __syncthreads();
    return t;
}

// out[c] = bf16((m[c] * inv) * w[c]) for the 9 columns of this thread (c = tid + NT j).
template <int HID>
__device__ void store_norm(const double (&m)[PER], const bf16* __restrict__ w, bf16* __restrict__ out, double* sh) {
    constexpr int NT = HID / PER;
    double ss = 0.0;
#pragma unroll
    for (int j = 0; j < PER; ++j) ss += m[j] * m[j];
    const double tot = block_sum_d<NT>(ss, sh);
    const double inv = 1.0 / sqrt(tot / (double)HID + EPS);
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int c = threadIdx.x + j * NT;
        out[c] = tobf_d((m[j] * inv) * (double)bf(w[c]));
    }
}

// ---------------------------------------------------------------------------------------------------------------- feature mix

// grid (rows, mixes): out[dst][mix - mix0] = rmsnorm_w(sum_i alpha[mix][i] f_i, norms[mix]).
template <int HID, int TAPN>
__global__ void __launch_bounds__(HID / PER) mix_norm_kernel(const bf16* __restrict__ taps, long long ld_tap, const int* __restrict__ src_rows,
                                                             const float* __restrict__ alpha, const bf16* __restrict__ norms, int mix0,
                                                             bf16* __restrict__ out, long long ld_out, long long mix_stride,
                                                             const int* __restrict__ dst_rows) {
    gbp_pdl::pdl_wait();     // PDL: nothing is read or written before the predecessor has completed (every path, early exits included)
    gbp_pdl::pdl_trigger();
    constexpr int NT = HID / PER;
    __shared__ double sh[NT / 32 + 1];
    const int i = blockIdx.x, mix = mix0 + blockIdx.y;
    const long long src = src_rows ? src_rows[i] : i;
    const long long dst = dst_rows ? dst_rows[i] : i;
    const bf16* f = taps + src * ld_tap;
    double a[TAPN];
#pragma unroll
    for (int t = 0; t < TAPN; ++t) a[t] = (double)alpha[mix * TAPN + t];
    double m[PER];
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int c = threadIdx.x + j * NT;
        double acc = 0.0;
#pragma unroll
        for (int t = 0; t < TAPN; ++t) acc += a[t] * (double)bf(f[(size_t)t * HID + c]);
        m[j] = acc;
    }
    store_norm<HID>(m, norms + (size_t)mix * HID, out + dst * ld_out + (long long)blockIdx.y * mix_stride, sh);
}

// ---------------------------------------------------------------------------------------------------------------- row norms

// Block rows: h[b*8] = rmsnorm_w(embed[anchor_b], embed_norm), h[b*8 + r] = mask_embed (r >= 1); x = rmsnorm_w(h, w0).
template <int HID>
__global__ void __launch_bounds__(HID / PER) block_input_kernel(const bf16* __restrict__ embed, const bf16* __restrict__ embed_norm,
                                                                const bf16* __restrict__ mask, const int* __restrict__ drafts,
                                                                const bf16* __restrict__ w0, bf16* __restrict__ h, bf16* __restrict__ x) {
    gbp_pdl::pdl_wait();     // PDL: as in mix_norm_kernel
    gbp_pdl::pdl_trigger();
    constexpr int NT = HID / PER;
    __shared__ double sh[NT / 32 + 1];
    const int row = blockIdx.x, b = row / BLK, r = row % BLK;
    bf16* hr = h + (size_t)row * HID;
    double m[PER];
    if (r == 0) {
        const bf16* e = embed + (size_t)drafts[b * BLK] * HID;
#pragma unroll
        for (int j = 0; j < PER; ++j) m[j] = (double)bf(e[threadIdx.x + j * NT]);
        store_norm<HID>(m, embed_norm, hr, sh);
        __syncthreads();
    } else {
#pragma unroll
        for (int j = 0; j < PER; ++j) hr[threadIdx.x + j * NT] = mask[threadIdx.x + j * NT];
    }
#pragma unroll
    for (int j = 0; j < PER; ++j) m[j] = (double)bf(hr[threadIdx.x + j * NT]);
    store_norm<HID>(m, w0, x + (size_t)row * HID, sh);
}

// h' = bf16(h + sum) (one fp32 add), written back; x = rmsnorm_w(h', w). `sum` is fp32 (SUM_BF16 false: the Small's partial sums, each a bf16
// held in an fp32) or bf16 (the Mini's one rounded branch output).
template <int HID, bool SUM_BF16>
__global__ void __launch_bounds__(HID / PER) add_norm_kernel(bf16* __restrict__ h, const void* __restrict__ sum, const bf16* __restrict__ w,
                                                             bf16* __restrict__ x) {
    gbp_pdl::pdl_wait();     // PDL: as in mix_norm_kernel
    gbp_pdl::pdl_trigger();
    constexpr int NT = HID / PER;
    __shared__ double sh[NT / 32 + 1];
    const size_t row = blockIdx.x;
    double m[PER];
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const size_t c = row * HID + threadIdx.x + j * NT;
        const float s = SUM_BF16 ? bf(static_cast<const bf16*>(sum)[c]) : static_cast<const float*>(sum)[c];
        const bf16 v = tobf(__fadd_rn(bf(h[c]), s));
        h[c] = v;
        m[j] = (double)bf(v);
    }
    store_norm<HID>(m, w, x + row * HID, sh);
}

// ---------------------------------------------------------------------------------------------------------------- heads

__device__ __forceinline__ float inv_freq(int i) {
    const float p = (float)pow(1.0e6, (double)(2 * i) / (double)D);
    return (float)(1.0 / (double)p);
}

// Per-head RMSNorm (128 threads = one head) and neox RoPE at `pos`. `sh` holds 5 doubles, `xs` 128 floats.
__device__ bf16 head_norm_rope(float x, float w, int pos, double* sh, float* xs) {
    const int d = threadIdx.x;
    const double tot = block_sum_d<D>((double)x * (double)x, sh);
    const double inv = 1.0 / sqrt(tot / (double)D + EPS);
    const float xn = bf(tobf_d(((double)x * inv) * (double)w));
    xs[d] = xn;
    __syncthreads();
    const int i = d & (HALF - 1);
    const float other = xs[d < HALF ? d + HALF : d - HALF];
    const float ang = __fmul_rn((float)pos, inv_freq(i));
    const double c = (double)(float)cos((double)ang), s = (double)(float)sin((double)ang);
    const double o = d < HALF ? (double)xn * c - (double)other * s : (double)xn * c + (double)other * s;
    return tobf_d(o);
}

// grid (rows, nq + 2 nkv), 128 threads. q [rows][ldq] = the q heads, k [rows][ldk] the k heads, v [rows][ldv] the v heads (the Small: three
// column ranges of one qkv buffer; the Mini: three projection outputs). q_hat [rows][nq*128]; kv [rows][2 nkv*128] (K heads, then V heads).
// Row r of request b sits at position p_b + r % 8.
__global__ void __launch_bounds__(D) block_prep_kernel(const bf16* __restrict__ q, int ldq, const bf16* __restrict__ k, int ldk,
                                                       const bf16* __restrict__ v, int ldv, int nq, int nkv, const int* __restrict__ req_p,
                                                       const bf16* __restrict__ q_norm, const bf16* __restrict__ k_norm,
                                                       bf16* __restrict__ q_hat, bf16* __restrict__ kv) {
    gbp_pdl::pdl_wait();     // PDL: as in mix_norm_kernel
    gbp_pdl::pdl_trigger();
    __shared__ double sh[D / 32 + 1];
    __shared__ float xs[D];
    const int row = blockIdx.x, head = blockIdx.y, d = threadIdx.x;
    const bf16* src = head < nq ? q + (size_t)row * ldq + (size_t)head * D
                      : head < nq + nkv ? k + (size_t)row * ldk + (size_t)(head - nq) * D
                                        : v + (size_t)row * ldv + (size_t)(head - nq - nkv) * D;
    const int kvrow = 2 * nkv * D;
    if (head >= nq + nkv) {
        kv[(size_t)row * kvrow + (size_t)(head - nq) * D + d] = src[d];
        return;
    }
    const int pos = req_p[row / BLK] + row % BLK;
    const bool isq = head < nq;
    const bf16 y = head_norm_rope(bf(src[d]), bf((isq ? q_norm : k_norm)[d]), pos, sh, xs);
    if (isq)
        q_hat[(size_t)row * nq * D + (size_t)head * D + d] = y;
    else
        kv[(size_t)row * kvrow + (size_t)(head - nq) * D + d] = y;
}

__device__ __forceinline__ long long kv_row_offset(bool local, int slot, int pos, int ring_rows, const int* table, int max_blocks,
                                                   int kvrow) {
    if (local) return ((long long)slot * ring_rows + pos % ring_rows) * kvrow;
    const int page = table[(size_t)slot * max_blocks + pos / TILE];
    return ((long long)page * TILE + pos % TILE) * kvrow;
}

// int8 plane: bytes of a page, and the byte offset of a position's values / of its exponents.
__device__ __forceinline__ long long page8_bytes(int nkv) { return (long long)TILE * (2 * nkv * D + 2 * nkv); }
__device__ __forceinline__ long long page8_row(int page, int t, int nkv) { return page * page8_bytes(nkv) + (long long)t * 2 * nkv * D; }
__device__ __forceinline__ long long page8_exp(int page, int t, int nkv) {
    return page * page8_bytes(nkv) + (long long)TILE * 2 * nkv * D + (long long)t * 2 * nkv;
}

// Context K/V of committed rows: grid (rows, 2 nkv), 128 threads. `kvr` [rows][2 nkv*128] = ctx . [Wk_ctx; Wv_ctx]^T, or, with `vsrc` set,
// the K rows alone [rows][nkv*128] and `vsrc` the V rows [rows][nkv*128] (two EXL3 outputs). K heads: norm with k_norm_ctx + RoPE at the
// row's position; V heads as they are. Written to the local ring (`local`) or the page of the position (bf16, or int8 when `plane8`: the
// head's bf16 values quantised at their power-of-two exponent).
__global__ void __launch_bounds__(D) ctx_kv_kernel(const bf16* __restrict__ kvr, const bf16* __restrict__ vsrc, int nkv,
                                                   const int* __restrict__ row_slot, const int* __restrict__ row_pos,
                                                   const bf16* __restrict__ k_norm, int local, bf16* __restrict__ dst, int ring_rows,
                                                   const int* __restrict__ table, int max_blocks, int plane8) {
    gbp_pdl::pdl_wait();     // PDL: as in mix_norm_kernel
    gbp_pdl::pdl_trigger();
    __shared__ double sh[D / 32 + 1];
    __shared__ float xs[D];
    __shared__ float mx[D / 32];
    const int row = blockIdx.x, head = blockIdx.y, d = threadIdx.x;
    const int kvrow = 2 * nkv * D;
    const bf16 x = !vsrc ? kvr[(size_t)row * kvrow + (size_t)head * D + d]
                   : head < nkv ? kvr[(size_t)row * nkv * D + (size_t)head * D + d]
                                : vsrc[(size_t)row * nkv * D + (size_t)(head - nkv) * D + d];
    const int slot = row_slot[row], pos = row_pos[row];
    const bf16 y = head < nkv ? head_norm_rope(bf(x), bf(k_norm[d]), pos, sh, xs) : x;
    if (!local && plane8) {
        const float yf = bf(y);
        const float m = warp_max_f(fabsf(yf));
        if ((d & 31) == 0) mx[d >> 5] = m;
        __syncthreads();
        const int e = kv8::exponent_i8(fmaxf(fmaxf(mx[0], mx[1]), fmaxf(mx[2], mx[3])));
        const int page = table[(size_t)slot * max_blocks + pos / TILE], t = pos % TILE;
        uint8_t* p8 = reinterpret_cast<uint8_t*>(dst);
        p8[page8_row(page, t, nkv) + (long long)head * D + d] = kv8::quant_i8(yf, e);
        if (d == 0) p8[page8_exp(page, t, nkv) + head] = (uint8_t)(int8_t)e;
        return;
    }
    dst[kv_row_offset(local != 0, slot, pos, ring_rows, table, max_blocks, kvrow) + (size_t)head * D + d] = y;
}

// ---------------------------------------------------------------------------------------------------------------- attention

struct AttnArgs {
    const bf16* q_hat;  // [B*8][nq*128]
    const bf16* kv_blk; // [B*8][kvrow]
    const int* req_slot;
    const int* req_p;
    const bf16* ring;   // local: [slots][ring_rows][kvrow]
    int ring_rows;
    const void* plane;  // global: bf16 [pages][256][kvrow], or the int8 page (plane8)
    const int* table;   // [slots][max_blocks]
    int max_blocks;
    int local;
    int plane8;
    int nkv;
    int max_parts;
    float* part_ml;     // [B][max_parts][nq][8][2]
    float* part_o;      // [B][max_parts][nq][8][128]
    bf16* out;          // [B*8][nq*128]
};

// Tiles of 256 keys a partial (CTA) covers in the Mini's draft layers (the Small keeps GROUP = 16): at 16 tiles a partial the global layer's 4,096
// keys are 2 CTAs a KV head, each walking its tiles one after the other (600 us at 4,096 positions), and a local layer's window (up to 5 tiles) one
// CTA a head (130 us). A local layer takes a tile a partial (up to 6 partials with the block); the global layer 2 tiles a partial (9 CTAs a KV head
// at 4,096 positions) and, for a longer context, never more than 32 partials a head (so the merge and the partial buffers stay small):
// max(2, ceil(tiles / 32)).
constexpr int GROUP_MINI_LOCAL = 1;
constexpr int GROUP_MINI_GLOBAL = 2;
__host__ __device__ __forceinline__ int mini_group(bool local, int p) {
    if (local) return GROUP_MINI_LOCAL;
    const int tiles = p > 1 ? (p - 1) / TILE + 1 : 1;
    const int g = (tiles + 31) / 32;
    return g > GROUP_MINI_GLOBAL ? g : GROUP_MINI_GLOBAL;
}

__device__ __forceinline__ void ctx_span(bool local, int p, int& lo, int& t0, int& groups, int grp = GROUP) {
    lo = local ? max(0, p - WINDOW) : 0;
    if (p <= lo) {
        t0 = 0;
        groups = 0;
        return;
    }
    t0 = lo / TILE;
    const int tiles = (p - 1) / TILE - t0 + 1;
    groups = (tiles + grp - 1) / grp;
}

// grid (max_parts, nkv, B), 256 threads. Partial `part` < groups: ctx tiles t0 + 16 part ..; part == groups: the block's 8 keys.
template <int GQA>
__global__ void __launch_bounds__(ATT_THREADS) attn_part_kernel(AttnArgs a) {
    gbp_pdl::pdl_wait();     // PDL: as in mix_norm_kernel
    gbp_pdl::pdl_trigger();
    extern __shared__ __align__(16) unsigned char smem[];
    constexpr int QV = AttG<GQA>::QV, PV_Q = AttG<GQA>::PV_Q;
    float* qs = reinterpret_cast<float*>(smem);   // [QV][128]
    float* S = qs + QV * D;                        // [QV][256]
    float* sm = S + QV * TILE;                     // [QV]
    float* sl = sm + QV;
    float* sc = sl + QV;
    long long* koff = reinterpret_cast<long long*>(sc + QV);   // [256]: element offsets (bf16) or byte offsets (int8 plane)
    float* ksc = reinterpret_cast<float*>(koff + TILE);       // [256]: int8 plane: the key's K / V scale 2^e
    float* vsc = ksc + TILE;
    const int part = blockIdx.x, g = blockIdx.y, b = blockIdx.z, tid = threadIdx.x;
    const int p = a.req_p[b], slot = a.req_slot[b];
    const bool local = a.local != 0;
    int lo, t0, groups;
    ctx_span(local, p, lo, t0, groups);
    if (part > groups) return;
    const int nq = GQA * a.nkv, kvrow = 2 * a.nkv * D;
    for (int idx = tid; idx < QV * D; idx += ATT_THREADS) {
        const int qv = idx / D, d = idx % D;
        const int j = qv / BLK, r = qv % BLK;
        qs[idx] = bf(a.q_hat[(size_t)(b * BLK + r) * nq * D + (size_t)(g * GQA + j) * D + d]);
    }
    if (tid < QV) {
        sm[tid] = __int_as_float(0xff800000);
        sl[tid] = 0.f;
    }
    const int d = tid & (D - 1), half = tid >> 7;
    float acc[PV_Q];
#pragma unroll
    for (int i = 0; i < PV_Q; ++i) acc[i] = 0.f;
    const bool blk = part == groups;
    const bool q8 = !blk && !local && a.plane8 != 0;
    const bf16* base = blk ? a.kv_blk : (local ? a.ring : static_cast<const bf16*>(a.plane));
    const uint8_t* base8 = static_cast<const uint8_t*>(a.plane);
    const int tiles = blk ? 1 : min(GROUP, (p - 1) / TILE - t0 - part * GROUP + 1);
    const int kofs = g * D, vofs = (a.nkv + g) * D;
    __syncthreads();
    for (int ti = 0; ti < tiles; ++ti) {
        int kstart, nk;
        if (blk) {
            kstart = 0;
            nk = BLK;
        } else {
            const int t = t0 + part * GROUP + ti;
            kstart = max(lo, t * TILE);
            nk = min(p, (t + 1) * TILE) - kstart;
        }
        if (tid < nk) {
            if (q8) {
                const int key = kstart + tid;
                const int page = a.table[(size_t)slot * a.max_blocks + key / TILE], t = key % TILE;
                koff[tid] = page8_row(page, t, a.nkv);
                const uint8_t* ex = base8 + page8_exp(page, t, a.nkv);
                ksc[tid] = kv8::pow2((int)(int8_t)ex[g]);
                vsc[tid] = kv8::pow2((int)(int8_t)ex[a.nkv + g]);
            } else {
                koff[tid] = blk ? (long long)(b * BLK + tid) * kvrow
                                : kv_row_offset(local, slot, kstart + tid, a.ring_rows, a.table, a.max_blocks, kvrow);
            }
        }
        __syncthreads();
        // scores: thread = key
        if (tid < nk) {
            float s[QV];
#pragma unroll
            for (int q = 0; q < QV; ++q) s[q] = 0.f;
            for (int d8 = 0; d8 < D; d8 += 8) {
                float kf8[8];
                if (q8) {
                    const uint2 u = *reinterpret_cast<const uint2*>(base8 + koff[tid] + kofs + d8);
                    const int8_t* kb = reinterpret_cast<const int8_t*>(&u);
#pragma unroll
                    for (int e = 0; e < 8; ++e) kf8[e] = __fmul_rn((float)kb[e], ksc[tid]);
                } else {
                    const uint4 u = *reinterpret_cast<const uint4*>(base + koff[tid] + kofs + d8);
                    const bf16* kb = reinterpret_cast<const bf16*>(&u);
#pragma unroll
                    for (int e = 0; e < 8; ++e) kf8[e] = bf(kb[e]);
                }
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float kf = kf8[e];
#pragma unroll
                    for (int q = 0; q < QV; ++q) s[q] = __fmaf_rn(qs[q * D + d8 + e], kf, s[q]);
                }
            }
            const float scale = 0.08838834764831845f;
#pragma unroll
            for (int q = 0; q < QV; ++q) S[q * TILE + tid] = __fmul_rn(s[q], scale);
        }
        __syncthreads();
        // softmax bookkeeping: warp w takes query vectors w, w + 8, ...
        {
            const int w = tid >> 5, lane = tid & 31;
            for (int q = w; q < QV; q += ATT_THREADS / 32) {
                float mx = __int_as_float(0xff800000);
                for (int j = lane; j < nk; j += 32) mx = fmaxf(mx, S[q * TILE + j]);
                mx = warp_max_f(mx);
                const float mold = sm[q];
                const float mnew = fmaxf(mold, mx);
                float sum = 0.f;
                for (int j = lane; j < nk; j += 32) {
                    const float e = expf(__fsub_rn(S[q * TILE + j], mnew));
                    S[q * TILE + j] = e;
                    sum = __fadd_rn(sum, e);
                }
                sum = warp_sum_f(sum);
                if (lane == 0) {
                    const float c = expf(__fsub_rn(mold, mnew));
                    sl[q] = __fadd_rn(__fmul_rn(sl[q], c), sum);
                    sm[q] = mnew;
                    sc[q] = c;
                }
            }
        }
        __syncthreads();
        // P V: thread (d, half) accumulates query vectors half*24 .. +24 at column d
#pragma unroll
        for (int i = 0; i < PV_Q; ++i) acc[i] = __fmul_rn(acc[i], sc[half * PV_Q + i]);
        for (int j = 0; j < nk; ++j) {
            const float v = q8 ? __fmul_rn((float)(int8_t)base8[koff[j] + vofs + d], vsc[j]) : bf(base[koff[j] + vofs + d]);
#pragma unroll
            for (int i = 0; i < PV_Q; ++i) acc[i] = __fmaf_rn(S[(half * PV_Q + i) * TILE + j], v, acc[i]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < PV_Q; ++i) {
        const int q = half * PV_Q + i;
        const int j = q / BLK, r = q % BLK;
        const size_t idx = (((size_t)b * a.max_parts + part) * nq + (size_t)(g * GQA + j)) * BLK + r;
        a.part_o[idx * D + d] = acc[i];
        if (d == 0) {
            a.part_ml[idx * 2] = sm[q];
            a.part_ml[idx * 2 + 1] = sl[q];
        }
    }
}


// The Mini's attention partial (GQA 3, 24 query vectors a KV head): the arithmetic of attn_part_kernel<3>, every sum in the same order, with the
// work laid out for the memory system and the shared-memory pipe instead of one thread a key and a thread (d, half) in the P V loop:
//   * scores: thread = key as before; the query vectors are read as float4 (one shared load for four consecutive d of one query vector), the
//     chain of each score (d ascending, one fmaf each) is unchanged;
//   * P V: a thread owns 4 consecutive columns d0.. and 3 query vectors q0.. (12 accumulators, as before); the V rows of the tile are staged in
//     shared memory by cp.async in chunks of 64 keys, double buffered, the first chunk requested before the scores are computed; each accumulator
//     is the same fmaf chain over the keys in ascending order, from the same start (scaled by the tile's correction), so no bit moves.
constexpr int MV_QV = 24;                    // 3 query heads x 8 rows
constexpr int MV_CHUNK = 64;                 // keys a V stage
constexpr int MV_ROWB = D * 2;               // bytes of a staged V row (the bf16 row; the int8 row uses half)
constexpr int MV_STAGE = MV_CHUNK * MV_ROWB; // bytes of one stage buffer
constexpr int MV_SMEM = (MV_QV * D + MV_QV * TILE + 3 * MV_QV) * 4 + TILE * 8 + TILE * 8 + 2 * MV_STAGE;

__device__ __forceinline__ void cp_async_8(void* dst, const void* src) {
    const unsigned d = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(d), "l"(src));
}
__device__ __forceinline__ void cp_async_16(void* dst, const void* src) {
    const unsigned d = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d), "l"(src));
}

__global__ void __launch_bounds__(ATT_THREADS) attn_part_mini_kernel(AttnArgs a) {
    gbp_pdl::pdl_wait();     // PDL: as in mix_norm_kernel
    gbp_pdl::pdl_trigger();
    extern __shared__ __align__(16) unsigned char smem[];
    float* qs = reinterpret_cast<float*>(smem);   // [24][128]
    float* S = qs + MV_QV * D;                     // [24][256]
    float* sm = S + MV_QV * TILE;                  // [24]
    float* sl = sm + MV_QV;
    float* sc = sl + MV_QV;
    long long* koff = reinterpret_cast<long long*>(sc + MV_QV);
    float* ksc = reinterpret_cast<float*>(koff + TILE);
    float* vsc = ksc + TILE;
    unsigned char* vst = reinterpret_cast<unsigned char*>(vsc + TILE);   // two stages of MV_CHUNK rows
    const int part = blockIdx.x, g = blockIdx.y, b = blockIdx.z, tid = threadIdx.x;
    const int p = a.req_p[b], slot = a.req_slot[b];
    const bool local = a.local != 0;
    int lo, t0, groups;
    const int grp = mini_group(local, p);
    ctx_span(local, p, lo, t0, groups, grp);
    if (part > groups) return;
    const int nq = 3 * a.nkv, kvrow = 2 * a.nkv * D;
    for (int idx = tid; idx < MV_QV * D; idx += ATT_THREADS) {
        const int qv = idx / D, d = idx % D;
        const int j = qv / BLK, r = qv % BLK;
        qs[idx] = bf(a.q_hat[(size_t)(b * BLK + r) * nq * D + (size_t)(g * 3 + j) * D + d]);
    }
    if (tid < MV_QV) {
        sm[tid] = __int_as_float(0xff800000);
        sl[tid] = 0.f;
    }
    const int dq = tid & 31, qg = tid >> 5;       // P V: columns 4 dq .. 4 dq + 3, query vectors 3 qg .. 3 qg + 2
    float acc[3][4];
#pragma unroll
    for (int i = 0; i < 3; ++i)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[i][e] = 0.f;
    const bool blk = part == groups;
    const bool q8 = !blk && !local && a.plane8 != 0;
    const bf16* base = blk ? a.kv_blk : (local ? a.ring : static_cast<const bf16*>(a.plane));
    const uint8_t* base8 = static_cast<const uint8_t*>(a.plane);
    const int tiles = blk ? 1 : min(grp, (p - 1) / TILE - t0 - part * grp + 1);
    const int kofs = g * D, vofs = (a.nkv + g) * D;
    const int piece = q8 ? 8 : 16, rowb = q8 ? D : MV_ROWB, per_row = rowb / piece;   // 16 pieces a staged row either way
    // requests the V rows of keys [j0, j0 + n) of the tile into stage `buf` (a cp.async group)
    auto stage = [&](int j0, int n, int buf) {
        unsigned char* dst0 = vst + buf * MV_STAGE;
        for (int idx = tid; idx < n * per_row; idx += ATT_THREADS) {
            const int jj = idx / per_row, pc = idx % per_row;
            const int j = j0 + jj;
            if (q8)
                cp_async_8(dst0 + jj * rowb + pc * 8, base8 + koff[j] + vofs + pc * 8);
            else
                cp_async_16(dst0 + jj * rowb + pc * 16, reinterpret_cast<const unsigned char*>(base + koff[j] + vofs) + pc * 16);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    __syncthreads();
    for (int ti = 0; ti < tiles; ++ti) {
        int kstart, nk;
        if (blk) {
            kstart = 0;
            nk = BLK;
        } else {
            const int t = t0 + part * grp + ti;
            kstart = max(lo, t * TILE);
            nk = min(p, (t + 1) * TILE) - kstart;
        }
        if (tid < nk) {
            if (q8) {
                const int key = kstart + tid;
                const int page = a.table[(size_t)slot * a.max_blocks + key / TILE], t = key % TILE;
                koff[tid] = page8_row(page, t, a.nkv);
                const uint8_t* ex = base8 + page8_exp(page, t, a.nkv);
                ksc[tid] = kv8::pow2((int)(int8_t)ex[g]);
                vsc[tid] = kv8::pow2((int)(int8_t)ex[a.nkv + g]);
            } else {
                koff[tid] = blk ? (long long)(b * BLK + tid) * kvrow
                                : kv_row_offset(local, slot, kstart + tid, a.ring_rows, a.table, a.max_blocks, kvrow);
            }
        }
        __syncthreads();
        const int nchunks = (nk + MV_CHUNK - 1) / MV_CHUNK;
        stage(0, min(nk, MV_CHUNK), 0);              // the first V chunk travels while the scores are computed
        // scores: thread = key
        if (tid < nk) {
            float s[MV_QV];
#pragma unroll
            for (int q = 0; q < MV_QV; ++q) s[q] = 0.f;
            for (int d8 = 0; d8 < D; d8 += 8) {
                float kf8[8];
                if (q8) {
                    const uint2 u = *reinterpret_cast<const uint2*>(base8 + koff[tid] + kofs + d8);
                    const int8_t* kb = reinterpret_cast<const int8_t*>(&u);
#pragma unroll
                    for (int e = 0; e < 8; ++e) kf8[e] = __fmul_rn((float)kb[e], ksc[tid]);
                } else {
                    const uint4 u = *reinterpret_cast<const uint4*>(base + koff[tid] + kofs + d8);
                    const bf16* kb = reinterpret_cast<const bf16*>(&u);
#pragma unroll
                    for (int e = 0; e < 8; ++e) kf8[e] = bf(kb[e]);
                }
#pragma unroll
                for (int h = 0; h < 2; ++h) {
#pragma unroll
                    for (int q = 0; q < MV_QV; ++q) {
                        const float4 qv = *reinterpret_cast<const float4*>(&qs[q * D + d8 + 4 * h]);
                        s[q] = __fmaf_rn(qv.x, kf8[4 * h], s[q]);
                        s[q] = __fmaf_rn(qv.y, kf8[4 * h + 1], s[q]);
                        s[q] = __fmaf_rn(qv.z, kf8[4 * h + 2], s[q]);
                        s[q] = __fmaf_rn(qv.w, kf8[4 * h + 3], s[q]);
                    }
                }
            }
            const float scale = 0.08838834764831845f;
#pragma unroll
            for (int q = 0; q < MV_QV; ++q) S[q * TILE + tid] = __fmul_rn(s[q], scale);
        }
        __syncthreads();
        // softmax bookkeeping: warp w takes query vectors w, w + 8, ... (as in attn_part_kernel)
        {
            const int w = tid >> 5, lane = tid & 31;
            for (int q = w; q < MV_QV; q += ATT_THREADS / 32) {
                float mx = __int_as_float(0xff800000);
                for (int j = lane; j < nk; j += 32) mx = fmaxf(mx, S[q * TILE + j]);
                mx = warp_max_f(mx);
                const float mold = sm[q];
                const float mnew = fmaxf(mold, mx);
                float sum = 0.f;
                for (int j = lane; j < nk; j += 32) {
                    const float e = expf(__fsub_rn(S[q * TILE + j], mnew));
                    S[q * TILE + j] = e;
                    sum = __fadd_rn(sum, e);
                }
                sum = warp_sum_f(sum);
                if (lane == 0) {
                    const float c = expf(__fsub_rn(mold, mnew));
                    sl[q] = __fadd_rn(__fmul_rn(sl[q], c), sum);
                    sm[q] = mnew;
                    sc[q] = c;
                }
            }
        }
        __syncthreads();
        // P V: each accumulator is the chain over the keys in ascending order, after the tile's correction
#pragma unroll
        for (int i = 0; i < 3; ++i)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][e] = __fmul_rn(acc[i][e], sc[3 * qg + i]);
        for (int c = 0; c < nchunks; ++c) {
            const int j0 = c * MV_CHUNK, n = min(MV_CHUNK, nk - j0);
            if (c + 1 < nchunks) {
                stage(j0 + MV_CHUNK, min(MV_CHUNK, nk - j0 - MV_CHUNK), (c + 1) & 1);
                asm volatile("cp.async.wait_group 1;\n" ::);
            } else {
                asm volatile("cp.async.wait_group 0;\n" ::);
            }
            __syncthreads();                          // chunk c's rows (every thread's copies) are in shared memory
            const unsigned char* vb = vst + (c & 1) * MV_STAGE;
            for (int jj = 0; jj < n; ++jj) {
                const int j = j0 + jj;
                float v[4];
                if (q8) {
                    const unsigned w4 = *reinterpret_cast<const unsigned*>(vb + jj * D + 4 * dq);
                    const float scl = vsc[j];
#pragma unroll
                    for (int e = 0; e < 4; ++e) v[e] = __fmul_rn((float)(int8_t)((w4 >> (8 * e)) & 0xffu), scl);
                } else {
                    const uint2 u = *reinterpret_cast<const uint2*>(vb + jj * MV_ROWB + 8 * dq);
                    const bf16* vp = reinterpret_cast<const bf16*>(&u);
#pragma unroll
                    for (int e = 0; e < 4; ++e) v[e] = bf(vp[e]);
                }
#pragma unroll
                for (int i = 0; i < 3; ++i) {
                    const float sv = S[(3 * qg + i) * TILE + j];
#pragma unroll
                    for (int e = 0; e < 4; ++e) acc[i][e] = __fmaf_rn(sv, v[e], acc[i][e]);
                }
            }
            __syncthreads();                          // the stage is free for the copies of chunk c + 2
        }
    }
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int q = 3 * qg + i;
        const int j = q / BLK, r = q % BLK;
        const size_t idx = (((size_t)b * a.max_parts + part) * nq + (size_t)(g * 3 + j)) * BLK + r;
        *reinterpret_cast<float4*>(&a.part_o[idx * D + 4 * dq]) = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
        if (dq == 0) {
            a.part_ml[idx * 2] = sm[q];
            a.part_ml[idx * 2 + 1] = sl[q];
        }
    }
}

// grid (B*8, nq), 128 threads: merge the partials of (row, head) in order.
template <int GQA>
__global__ void __launch_bounds__(D) attn_merge_kernel(AttnArgs a) {
    gbp_pdl::pdl_wait();     // PDL: as in mix_norm_kernel
    gbp_pdl::pdl_trigger();
    const int row = blockIdx.x, head = blockIdx.y, d = threadIdx.x;
    const int b = row / BLK, r = row % BLK;
    const int nq = GQA * a.nkv;
    int lo, t0, groups;
    ctx_span(a.local != 0, a.req_p[b], lo, t0, groups, GQA == 3 ? mini_group(a.local != 0, a.req_p[b]) : GROUP);
    const int parts = groups + 1;
    auto at = [&](int part) { return (((size_t)b * a.max_parts + part) * nq + head) * BLK + r; };
    float M = __int_as_float(0xff800000);
    for (int pt = 0; pt < parts; ++pt) M = fmaxf(M, a.part_ml[at(pt) * 2]);
    float L = 0.f, O = 0.f;
    for (int pt = 0; pt < parts; ++pt) {
        const size_t i = at(pt);
        const float w = expf(__fsub_rn(a.part_ml[i * 2], M));
        L = __fadd_rn(L, __fmul_rn(a.part_ml[i * 2 + 1], w));
        O = __fadd_rn(O, __fmul_rn(a.part_o[i * D + d], w));
    }
    a.out[(size_t)row * nq * D + (size_t)head * D + d] = tobf(__fdiv_rn(O, L));
}

// ---------------------------------------------------------------------------------------------------------------- MLP

// g [rows][ldg], u [rows][ldu] -> a [rows][n]: a = bf16(float(g / (1 + exp(-g)) * u)) in double (the Small's one gate-up buffer: g = gu, u =
// gu + n, both strides 2n; the Mini's two projection outputs).
__global__ void silu_mul_kernel(const bf16* __restrict__ g_in, int ldg, const bf16* __restrict__ u_in, int ldu, int n, bf16* __restrict__ out) {
    gbp_pdl::pdl_wait();     // PDL: as in mix_norm_kernel
    gbp_pdl::pdl_trigger();
    const int row = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;
    const double g = (double)bf(g_in[(size_t)row * ldg + c]), u = (double)bf(u_in[(size_t)row * ldu + c]);
    out[(size_t)row * n + c] = tobf_d(g / (1.0 + exp(-g)) * u);
}

// ---------------------------------------------------------------------------------------------------------------- Markov head

// out [(b*7 + i)][out_ld] at column out_col0 = [hd row b*8 + 1 + i | f_rnn of the request's slot] (2 HID columns; out_ld and out_col0 multiples of 8).
template <int HID>
__global__ void markov_concat_kernel(const bf16* __restrict__ hd, const bf16* __restrict__ frnn, const int* __restrict__ req_slot,
                                     bf16* __restrict__ out, int out_ld, int out_col0) {
    gbp_pdl::pdl_wait();     // PDL: as in mix_norm_kernel
    gbp_pdl::pdl_trigger();
    const int row = blockIdx.x, b = row / (BLK - 1), i = row % (BLK - 1);
    const uint4* s0 = reinterpret_cast<const uint4*>(hd + (size_t)(b * BLK + 1 + i) * HID);
    const uint4* s1 = reinterpret_cast<const uint4*>(frnn + (size_t)req_slot[b] * HID);
    uint4* o = reinterpret_cast<uint4*>(out + (size_t)row * out_ld + out_col0);
    for (int c = threadIdx.x; c < HID / 8; c += blockDim.x) {
        o[c] = s0[c];
        o[HID / 8 + c] = s1[c];
    }
}

// grid B, 256 threads: step `step` (1..7) of the recurrence. prev = drafts[b][step - 1].
// raw[o] = fp32(dot + fp32(ctx + bias)) for the 768 outputs o, the dot of [state | w1(prev)] (512 values) with the row `o` of wlo: a lane's 16
// consecutive products in one fmaf chain from 0, then the lanes' sums by the shfl_xor tree. Each warp owns the rows o = warp mod 8; a lane's 16 inputs
// stay in registers (they do not depend on o) and the rows go through in batches of 8 whose 128-bit weight loads are all issued first: the step
// is a chain of loads, not arithmetic. The order of every sum is the kernel's original one.
__global__ void __launch_bounds__(256) markov_step_kernel(int step, const int* __restrict__ drafts, bf16* __restrict__ state,
                                                          const bf16* __restrict__ w1, const bf16* __restrict__ wlo,
                                                          const float* __restrict__ ctx_raw, const bf16* __restrict__ brnn,
                                                          bf16* __restrict__ latent) {
    gbp_pdl::pdl_wait();  // PDL: the drafts and the state are the predecessors' outputs
    gbp_pdl::pdl_trigger();
    __shared__ float raw[RNN_OUT];
    const int b = blockIdx.x, tid = threadIdx.x;
    const int prev = drafts[b * BLK + step - 1];
    const int w = tid >> 5, lane = tid & 31;
    // the lane's inputs: state[16 lane ..] for lanes 0..15, w1[prev][16 (lane - 16) ..] for lanes 16..31
    const bf16* src = lane < 16 ? state + (size_t)b * RANK + lane * 16 : w1 + (size_t)prev * RANK + (lane - 16) * 16;
    float x[16];
    {
        const uint4 a = __ldg(reinterpret_cast<const uint4*>(src)), c = __ldg(reinterpret_cast<const uint4*>(src + 8));
        const bf16* pa = reinterpret_cast<const bf16*>(&a);
        const bf16* pc = reinterpret_cast<const bf16*>(&c);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            x[k] = bf(pa[k]);
            x[8 + k] = bf(pc[k]);
        }
    }
    const float* ctx = ctx_raw + ((size_t)b * (BLK - 1) + step - 1) * RNN_OUT;
#pragma unroll 1
    for (int j0 = 0; j0 < RNN_OUT / 8; j0 += 8) {
        uint4 u[8][2];
        float add[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int o = w + 8 * (j0 + r);
            const bf16* wr = wlo + (size_t)o * RNN_LO + lane * 16;
            u[r][0] = __ldg(reinterpret_cast<const uint4*>(wr));
            u[r][1] = __ldg(reinterpret_cast<const uint4*>(wr + 8));
            add[r] = __fadd_rn(ctx[o], bf(brnn[o]));
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const bf16* p0 = reinterpret_cast<const bf16*>(&u[r][0]);
            const bf16* p1 = reinterpret_cast<const bf16*>(&u[r][1]);
            float part = 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k) part = __fmaf_rn(x[k], bf(p0[k]), part);
#pragma unroll
            for (int k = 0; k < 8; ++k) part = __fmaf_rn(x[8 + k], bf(p1[k]), part);
            part = warp_sum_f(part);
            if (lane == 0) raw[w + 8 * (j0 + r)] = __fadd_rn(part, add[r]);
        }
    }
    __syncthreads();
    const float st_in = bf(state[(size_t)b * RANK + tid]);
    const float g = rbf(raw[tid]);
    const float gate = rbf((float)(1.0 / (1.0 + exp(-(double)g))));
    const float cand = rbf((float)tanh((double)rbf(raw[RANK + tid])));
    const float out = rbf(raw[2 * RANK + tid]);
    const float keep = rbf(__fmul_rn(gate, st_in));
    const float upd = rbf(__fmul_rn(rbf(__fsub_rn(1.f, gate)), cand));
    state[(size_t)b * RANK + tid] = tobf(__fadd_rn(keep, upd));
    latent[(size_t)b * RANK + tid] = tobf_d(tanh((double)out));
}

// grid (ceil(n / 256), ceil(B / 4)), 256 threads: logits [b][v] (f32 holding bf16 values) of up to 4 requests. A warp owns 32 consecutive vocabulary
// rows: row by row one 128-bit weight load a lane (8 of the 256 products), the lane's 8 products in one fmaf chain from 0, the lanes' sums by the
// shfl_xor tree (every lane ends with the same bits), and the row's sum is kept by lane (row mod 32); then ALL 32 lanes run the epilogue (the
// double-precision tanh) on their own row. A loaded row serves every request of the block. The order of every sum is the kernel's original one.
constexpr int ML_WARPS = 8;
constexpr int ML_ROWS_WARP = 32;
constexpr int ML_ROWS = ML_WARPS * ML_ROWS_WARP;
constexpr int ML_REQS = 4;
__global__ void __launch_bounds__(ML_WARPS * 32) markov_logits_kernel(int step, const bf16* __restrict__ latent, const bf16* __restrict__ fold_w,
                                                                      const bf16* __restrict__ fold_b, const bf16* __restrict__ base, long long ld_base,
                                                                      int n, int col_base, int valid, int reqs, float* __restrict__ logits) {
    gbp_pdl::pdl_wait();  // PDL: the latent is the predecessor's output
    gbp_pdl::pdl_trigger();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int b0 = blockIdx.y * ML_REQS;
    const int nb = min(ML_REQS, reqs - b0);
    const int v0 = blockIdx.x * ML_ROWS + warp * ML_ROWS_WARP;
    if (v0 >= n) return;  // warp-uniform
    float lat[ML_REQS][8];
#pragma unroll
    for (int bi = 0; bi < ML_REQS; ++bi) {
        if (bi < nb) {
            const uint4 u = __ldg(reinterpret_cast<const uint4*>(latent + (size_t)(b0 + bi) * RANK + lane * 8));
            const bf16* p = reinterpret_cast<const bf16*>(&u);
#pragma unroll
            for (int k = 0; k < 8; ++k) lat[bi][k] = bf(p[k]);
        } else {
#pragma unroll
            for (int k = 0; k < 8; ++k) lat[bi][k] = 0.f;
        }
    }
    float mine[ML_REQS] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
    for (int j0 = 0; j0 < ML_ROWS_WARP; j0 += 8) {
        uint4 u[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int v = v0 + j0 + r;
            u[r] = v < n ? __ldg(reinterpret_cast<const uint4*>(fold_w + (size_t)v * RANK + lane * 8)) : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const bf16* wb = reinterpret_cast<const bf16*>(&u[r]);
#pragma unroll
            for (int bi = 0; bi < ML_REQS; ++bi) {
                if (bi < nb) {  // warp-uniform
                    float part = 0.f;
#pragma unroll
                    for (int k = 0; k < 8; ++k) part = __fmaf_rn(lat[bi][k], bf(wb[k]), part);
                    part = warp_sum_f(part);
                    mine[bi] = lane == j0 + r ? part : mine[bi];
                }
            }
        }
    }
    const int v = v0 + lane;
    if (v < n) {
        const float fb = bf(fold_b[v]);
#pragma unroll
        for (int bi = 0; bi < ML_REQS; ++bi) {
            if (bi < nb) {
                const float bias = rbf(__fadd_rn(mine[bi], fb));
                const float x = rbf(__fadd_rn(bf(base[((size_t)(b0 + bi) * BLK + step) * ld_base + v]), bias));
                logits[(size_t)(b0 + bi) * n + v] =
                    col_base + v >= valid ? __int_as_float(0xff800000) : rbf((float)(30.0 * tanh((double)x / 30.0)));
            }
        }
    }
}

// fold_w [n][256] = bf16(U . W_out), fold_b [n] = bf16(U . b_out), in double. grid ceil(n / 32), 256 threads.
constexpr int FOLD_ROWS = 32;
constexpr int FOLD_K = 256;
__global__ void __launch_bounds__(256) fold_kernel(const bf16* __restrict__ U, int n, const bf16* __restrict__ wout,
                                                   const bf16* __restrict__ bout, bf16* __restrict__ fold_w, bf16* __restrict__ fold_b) {
    __shared__ float us[FOLD_ROWS][FOLD_K + 1];
    const int v0 = blockIdx.x * FOLD_ROWS, tid = threadIdx.x;
    double acc[FOLD_ROWS];
#pragma unroll
    for (int r = 0; r < FOLD_ROWS; ++r) acc[r] = 0.0;
    double accb = 0.0;
    for (int k0 = 0; k0 < H_FOLD; k0 += FOLD_K) {
        for (int idx = tid; idx < FOLD_ROWS * FOLD_K; idx += 256) {
            const int r = idx / FOLD_K, kk = idx % FOLD_K;
            us[r][kk] = v0 + r < n ? bf(U[(size_t)(v0 + r) * H_FOLD + k0 + kk]) : 0.f;
        }
        __syncthreads();
        for (int kk = 0; kk < FOLD_K; ++kk) {
            const double w = (double)bf(wout[(size_t)(k0 + kk) * RANK + tid]);
#pragma unroll
            for (int r = 0; r < FOLD_ROWS; ++r) acc[r] += (double)us[r][kk] * w;
        }
        if (tid < FOLD_ROWS)
            for (int kk = 0; kk < FOLD_K; ++kk) accb += (double)us[tid][kk] * (double)bf(bout[k0 + kk]);
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < FOLD_ROWS; ++r)
        if (v0 + r < n) fold_w[(size_t)(v0 + r) * RANK + tid] = tobf_d(acc[r]);
    if (tid < FOLD_ROWS && v0 + tid < n) fold_b[v0 + tid] = tobf_d(accb);
}


// ---------------------------------------------------------------------------------------------------------------- Mini Markov head
// The Mini's rnn_proj is one EXL3 tensor over the whole 5,120-wide input: its two column halves are two launches of the same tensor on an
// input whose other half is zero (the kernel is linear in the input). markov_in builds the per-step half [state | w1(prev)], the gate
// kernel adds the context half (once for the block, with the bias): raw = fp32(y_step + fp32(y_ctx + bias)), the Small's order.

// x [b][ld]: columns [0, 256) = state[b], [256, 512) = w1[prev]; prev = drafts[b*8 + step - 1]. The other columns are not written.
__global__ void __launch_bounds__(RANK) markov_in_kernel(int step, const int* __restrict__ drafts, const bf16* __restrict__ state,
                                                         const bf16* __restrict__ w1, bf16* __restrict__ x, int ld) {
    gbp_pdl::pdl_wait();  // PDL: the drafts and the state are the predecessors' outputs
    gbp_pdl::pdl_trigger();
    const int b = blockIdx.x, t = threadIdx.x;
    const int prev = drafts[b * BLK + step - 1];
    x[(size_t)b * ld + t] = state[(size_t)b * RANK + t];
    x[(size_t)b * ld + RANK + t] = w1[(size_t)prev * RANK + t];
}

// grid B, 256 threads: raw[o] = fp32(y_step[o] + fp32(ctx[o] + bias[o])), then the gate of markov_step_kernel on the 768 outputs.
__global__ void __launch_bounds__(RANK) markov_gate_kernel(int step, bf16* __restrict__ state, const float* __restrict__ y_step,
                                                           const float* __restrict__ ctx_raw, const bf16* __restrict__ brnn,
                                                           bf16* __restrict__ latent) {
    gbp_pdl::pdl_wait();  // PDL: y_step and the state are the predecessors' outputs
    gbp_pdl::pdl_trigger();
    const int b = blockIdx.x, tid = threadIdx.x;
    const float* ctx = ctx_raw + ((size_t)b * (BLK - 1) + step - 1) * RNN_OUT;
    const float* ys = y_step + (size_t)b * RNN_OUT;
    auto raw = [&](int o) { return __fadd_rn(ys[o], __fadd_rn(ctx[o], bf(brnn[o]))); };
    const float st_in = bf(state[(size_t)b * RANK + tid]);
    const float g = rbf(raw(tid));
    const float gate = rbf((float)(1.0 / (1.0 + exp(-(double)g))));
    const float cand = rbf((float)tanh((double)rbf(raw(RANK + tid))));
    const float out = rbf(raw(2 * RANK + tid));
    const float keep = rbf(__fmul_rn(gate, st_in));
    const float upd = rbf(__fmul_rn(rbf(__fsub_rn(1.f, gate)), cand));
    state[(size_t)b * RANK + tid] = tobf(__fadd_rn(keep, upd));
    latent[(size_t)b * RANK + tid] = tobf_d(tanh((double)out));
}

// fold_w [n][256] = bf16(ft^T), fold_b [n] = bf16(fb): ft is f32 [256][ld_ft] (row r = the unembed applied to hidden_out's column r: U . W_out
// transposed), fb f32 [n] = U . b_out. grid ceil(n / 32), 256 threads.
__global__ void __launch_bounds__(256) fold_pack_kernel(const float* __restrict__ ft, long long ld_ft, const float* __restrict__ fb, int n,
                                                        bf16* __restrict__ fold_w, bf16* __restrict__ fold_b) {
    __shared__ float tile[RANK][33];
    const int v0 = blockIdx.x * 32, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    for (int r = warp; r < RANK; r += 8) tile[r][lane] = v0 + lane < n ? ft[(size_t)r * ld_ft + v0 + lane] : 0.f;
    __syncthreads();
    for (int i = 0; i < 32; ++i)
        if (v0 + i < n) fold_w[(size_t)(v0 + i) * RANK + tid] = tobf(tile[tid][i]);
    if (tid < 32 && v0 + tid < n) fold_b[v0 + tid] = tobf(fb[v0 + tid]);
}

// ---- DraftSlim: the Markov head's argmax without the whole folded table ----------------------------------------------------------------------
// logit[v] = bf16(30 tanh(bf16(base[v] + bf16(dot(latent, fold_w[v]) + fold_b[v])) / 30)) over 200,058 rows, each step a full read of fold_w (103 MB).
// The winner is found in two launches instead: a scan scores every row with a rank-16 PCA proxy of fold_w (proxy [n][16] bf16, vr [16][256] f32 the
// principal axes: dot ~ proxy[v] . (vr latent)), score = base + fold_b + proxy dot (fp32), and writes the scores and each 1,024-row block's two
// best; a pick (SL_PICK_BLOCKS blocks) takes the SL_K-th largest of those as a threshold (they are distinct rows, so at least SL_K rows score that
// or more and every row of proxy rank below SL_K passes), evaluates the rows at or above it EXACTLY as markov_logits_kernel does (the same fmaf
// chain, shfl_xor tree and epilogue: a candidate's logit is the bits of the full kernel's) and keeps the best (value, then the lower index)
// through a 64-bit atomic max; the last block writes the winner to dst[req * dst_ld + step]. The result differs from the full argmax only when
// the true winner's proxy rank is beyond the threshold (1 of 8,379 real-feature steps in the lab test slim_picks_the_full_heads_winner); a draft is verified by
// the target either way.
constexpr int SL_RANK = 16;
constexpr int SL_ROWS = 1024;                  // vocabulary rows a scan block
constexpr int SL_THREADS = 256;
constexpr int SL_PER = SL_ROWS / SL_THREADS;
constexpr int SL_MAXB = 256;                   // scan blocks a request (n <= 262,144 rows)
constexpr int SL_K = 128;
constexpr int SL_PICK_BLOCKS = 48;             // pick blocks a request (the GB10 has 48 SMs)
constexpr int SL_PICK_MAXROWS = 4352;          // rows a pick block holds candidates for: n <= 48 * 4,352

__device__ __forceinline__ float warp_min_f(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fminf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// grid (ceil(n / SL_ROWS), reqs), 256 threads. Writes the block's two best scores (pmax [req][block][2]) next to every row's score.
__global__ void __launch_bounds__(SL_THREADS) slim_scan_kernel(int step, const bf16* __restrict__ latent, const float* __restrict__ vr,
                                                              const bf16* __restrict__ proxy, const bf16* __restrict__ fold_b,
                                                              const bf16* __restrict__ base, long long ld_base, int n, int valid,
                                                              float* __restrict__ scores, float* __restrict__ pmax) {
    gbp_pdl::pdl_wait();  // PDL: the latent is the predecessor's output
    gbp_pdl::pdl_trigger();
    __shared__ float lp[SL_RANK];
    __shared__ float w1[SL_THREADS / 32], w2[SL_THREADS / 32];
    const int b = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    for (int j = warp; j < SL_RANK; j += SL_THREADS / 32) {
        float a = 0.f;
        for (int k = lane; k < RANK; k += 32) a = __fmaf_rn(vr[j * RANK + k], bf(latent[(size_t)b * RANK + k]), a);
        a = warp_sum_f(a);
        if (lane == 0) lp[j] = a;
    }
    __syncthreads();
    float l[SL_RANK];
#pragma unroll
    for (int j = 0; j < SL_RANK; ++j) l[j] = lp[j];
    const float ninf = __int_as_float(0xff800000);
    const bf16* brow = base + ((size_t)b * BLK + step) * ld_base;
    float t1 = ninf, t2 = ninf;
#pragma unroll
    for (int i = 0; i < SL_PER; ++i) {
        const int v = blockIdx.x * SL_ROWS + i * SL_THREADS + tid;
        if (v < n) {
            float s = ninf;
            if (v < valid) {
                const uint4 p0 = __ldg(reinterpret_cast<const uint4*>(proxy + (size_t)v * SL_RANK));
                const uint4 p1 = __ldg(reinterpret_cast<const uint4*>(proxy + (size_t)v * SL_RANK) + 1);
                const bf16* pa = reinterpret_cast<const bf16*>(&p0);
                const bf16* pb = reinterpret_cast<const bf16*>(&p1);
                float acc = __fadd_rn(bf(brow[v]), bf(fold_b[v]));
#pragma unroll
                for (int k = 0; k < 8; ++k) acc = __fmaf_rn(bf(pa[k]), l[k], acc);
#pragma unroll
                for (int k = 0; k < 8; ++k) acc = __fmaf_rn(bf(pb[k]), l[8 + k], acc);
                s = acc;
            }
            scores[(size_t)b * n + v] = s;
            if (s > t1) {
                t2 = t1;
                t1 = s;
            } else if (s > t2) {
                t2 = s;
            }
        }
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {  // merge the lanes' (best, second best) pairs: the lists are disjoint, so the pair of the union is
        const float o1 = __shfl_xor_sync(0xffffffffu, t1, o), o2 = __shfl_xor_sync(0xffffffffu, t2, o);
        t2 = fmaxf(fminf(t1, o1), fmaxf(t2, o2));
        t1 = fmaxf(t1, o1);
    }
    if (lane == 0) {
        w1[warp] = t1;
        w2[warp] = t2;
    }
    __syncthreads();
    if (tid == 0) {
        float a1 = w1[0], a2 = w2[0];
        for (int w = 1; w < SL_THREADS / 32; ++w) {
            const float o1 = w1[w], o2 = w2[w];
            a2 = fmaxf(fminf(a1, o1), fmaxf(a2, o2));
            a1 = fmaxf(a1, o1);
        }
        pmax[((size_t)b * gridDim.x + blockIdx.x) * 2] = a1;
        pmax[((size_t)b * gridDim.x + blockIdx.x) * 2 + 1] = a2;
    }
}

// grid (SL_PICK_BLOCKS, reqs), 256 threads: the block's slice of ceil(n / gridDim.x) rows. nb1 = the scan's block count. gkey u64 [reqs] and gdone
// u32 [reqs] are zero between steps (the last block resets them).
__global__ void __launch_bounds__(SL_THREADS) slim_pick_kernel(int step, const bf16* __restrict__ latent, const float* __restrict__ scores,
                                                              const float* __restrict__ pmax, int nb1, const bf16* __restrict__ fold_w,
                                                              const bf16* __restrict__ fold_b, const bf16* __restrict__ base,
                                                              long long ld_base, int n, int valid, unsigned long long* gkey,
                                                              unsigned* gdone, int* __restrict__ dst, int dst_ld) {
    gbp_pdl::pdl_wait();  // PDL: the scan's scores and block maxima
    gbp_pdl::pdl_trigger();
    constexpr int NW = SL_THREADS / 32;
    __shared__ int cand[SL_PICK_MAXROWS];
    __shared__ int ncand;
    __shared__ unsigned long long wkey[NW];
    const int b = blockIdx.y, nblk = gridDim.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float ninf = __int_as_float(0xff800000);
    const int nv = 2 * nb1;
    if (tid == 0) ncand = 0;
    // the SL_K-th largest of the blocks' two best scores (they are distinct rows: at least SL_K rows score that or more), by bisection on the
    // order-preserving integer image of the floats, two values a thread; absent values are 0 (below every image)
    auto image = [](float x) {
        const unsigned u = __float_as_uint(x);
        return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    };
    const unsigned ka = tid < nv ? image(pmax[(size_t)b * nv + tid]) : 0u;
    const unsigned kb = tid + SL_THREADS < nv ? image(pmax[(size_t)b * nv + tid + SL_THREADS]) : 0u;
    unsigned cur = 0u;
#pragma unroll 1
    for (int bit = 31; bit >= 0; --bit) {
        const unsigned c = cur | (1u << bit);
        if (__syncthreads_count(ka >= c) + __syncthreads_count(kb >= c) >= SL_K) cur = c;
    }
    const float thr = __uint_as_float((cur & 0x80000000u) ? (cur & 0x7fffffffu) : ~cur);
    // the rows of this block: chunks of 32 rows dealt round-robin to the blocks (an id-clustered set of candidates spreads over the blocks), a
    // warp a chunk, four chunks in flight
    const int chunks = (n + 31) / 32;
    for (int k0 = warp; blockIdx.x + k0 * nblk < chunks; k0 += 4 * NW) {
        float s[4];
        int v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int ch = blockIdx.x + (k0 + j * NW) * nblk;
            v[j] = ch * 32 + lane;
            s[j] = ch < chunks && v[j] < valid ? scores[(size_t)b * n + v[j]] : ninf;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (s[j] >= thr && v[j] < valid) cand[atomicAdd(&ncand, 1)] = v[j];
    }
    __syncthreads();
    float lat[8];
    {
        const uint4 u = __ldg(reinterpret_cast<const uint4*>(latent + (size_t)b * RANK + lane * 8));
        const bf16* p = reinterpret_cast<const bf16*>(&u);
#pragma unroll
        for (int k = 0; k < 8; ++k) lat[k] = bf(p[k]);
    }
    const bf16* brow = base + ((size_t)b * BLK + step) * ld_base;
    float bl = ninf;
    int bv = 0x7fffffff;
    const int nc = ncand;
    auto dot = [&](const uint4& u) {
        const bf16* wb = reinterpret_cast<const bf16*>(&u);
        float part = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) part = __fmaf_rn(lat[k], bf(wb[k]), part);
        return warp_sum_f(part);
    };
    auto take = [&](int v, float part) {
        const float bias = rbf(__fadd_rn(part, bf(fold_b[v])));
        const float x = rbf(__fadd_rn(bf(brow[v]), bias));
        float lg = rbf((float)(30.0 * tanh((double)x / 30.0)));
        if (!(lg == lg)) lg = ninf;
        if (lg > bl || (lg == bl && v < bv)) {
            bl = lg;
            bv = v;
        }
    };
    for (int c = warp; c < nc; c += 2 * NW) {  // two rows in flight a warp
        const int c2 = c + NW;
        const int va = cand[c], vb = c2 < nc ? cand[c2] : va;
        const uint4 ua = __ldg(reinterpret_cast<const uint4*>(fold_w + (size_t)va * RANK + lane * 8));
        const uint4 ub = __ldg(reinterpret_cast<const uint4*>(fold_w + (size_t)vb * RANK + lane * 8));
        const float pa = dot(ua), pb = dot(ub);
        if (lane == 0) {
            take(va, pa);
            if (c2 < nc) take(vb, pb);
        }
    }
    unsigned long long key = 0;
    if (lane == 0 && bv != 0x7fffffff) {
        const float lg = bl == 0.f ? 0.f : bl;  // -0 and +0 are one value
        unsigned u = __float_as_uint(lg);
        u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
        key = ((unsigned long long)u << 32) | (0xffffffffu - (unsigned)bv);  // the higher value, then the lower index, is the larger key
    }
    if (lane == 0) wkey[warp] = key;
    __syncthreads();
    if (tid == 0) {
        unsigned long long k = 0;
        for (int w = 0; w < NW; ++w) k = k > wkey[w] ? k : wkey[w];
        if (k) atomicMax(&gkey[b], k);
        __threadfence();
        if (atomicAdd(&gdone[b], 1u) == (unsigned)(nblk - 1)) {
            __threadfence();
            const unsigned long long g = atomicMax(&gkey[b], 0ull);
            dst[(size_t)b * dst_ld + step] = (int)(0xffffffffu - (unsigned)g);
            gkey[b] = 0ull;
            gdone[b] = 0u;
        }
    }
}
}  // namespace

// ---------------------------------------------------------------------------------------------------------------- C ABI

#define I2D_BAD() return (int)cudaErrorInvalidValue

// Mixed + normed features: rows `rows`, mixes mix0 .. mix0 + nmix - 1 (of `mixes`: the draft layers, then the Markov head's). taps bf16 rows of
// [taps_n][hidden] at stride ld_tap elements, row src_rows[i] (null: i); out row dst_rows[i] (null: i) at stride ld_out, mix m at
// + (m - mix0) * mix_stride. alpha f32 [mixes][taps_n], norms bf16 [mixes][hidden]. (hidden, taps_n): (4608, 8) the Small's, (2304, 4) the Mini's.
template <int HID, int TAPN>
static int mix_norm_launch(const void* taps, long long ld_tap, const int* src_rows, int rows, const float* alpha, const void* norms, int mix0,
                           int nmix, void* out, long long ld_out, long long mix_stride, const int* dst_rows, void* stream) {
    gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kInk2), mix_norm_kernel<HID, TAPN>, dim3((unsigned)rows, (unsigned)nmix), dim3(HID / PER), 0,
                        gb_stream(stream), static_cast<const bf16*>(taps), ld_tap, src_rows, alpha, static_cast<const bf16*>(norms), mix0,
                        static_cast<bf16*>(out), ld_out, mix_stride, dst_rows);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_i2d_mix_norm(const void* taps, long long ld_tap, const int* src_rows, int rows, const float* alpha, const void* norms,
                              int mix0, int nmix, int hidden, int taps_n, int mixes, void* out, long long ld_out, long long mix_stride,
                              const int* dst_rows, void* stream) {
    if (rows < 0 || mix0 < 0 || nmix < 1 || mix0 + nmix > mixes || !taps || !alpha || !norms || !out || ld_tap < (long long)taps_n * hidden) I2D_BAD();
    if (rows == 0) return 0;
    if (hidden == 4608 && taps_n == 8)
        return mix_norm_launch<4608, 8>(taps, ld_tap, src_rows, rows, alpha, norms, mix0, nmix, out, ld_out, mix_stride, dst_rows, stream);
    if (hidden == 2304 && taps_n == 4)
        return mix_norm_launch<2304, 4>(taps, ld_tap, src_rows, rows, alpha, norms, mix0, nmix, out, ld_out, mix_stride, dst_rows, stream);
    I2D_BAD();
}

template <int HID>
static int block_input_launch(const void* embed, const void* embed_norm, const void* mask, const int* drafts, int reqs, const void* w0, void* h,
                              void* x, void* stream) {
    gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kInk2), block_input_kernel<HID>, dim3((unsigned)(reqs * BLK)), dim3(HID / PER), 0, gb_stream(stream),
                        static_cast<const bf16*>(embed), static_cast<const bf16*>(embed_norm), static_cast<const bf16*>(mask), drafts,
                        static_cast<const bf16*>(w0), static_cast<bf16*>(h), static_cast<bf16*>(x));
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_i2d_block_input(const void* embed, const void* embed_norm, const void* mask, const int* drafts, int reqs, const void* w0,
                                 int hidden, void* h, void* x, void* stream) {
    if (reqs < 0 || !embed || !embed_norm || !mask || !drafts || !w0 || !h || !x) I2D_BAD();
    if (reqs == 0) return 0;
    if (hidden == 4608) return block_input_launch<4608>(embed, embed_norm, mask, drafts, reqs, w0, h, x, stream);
    if (hidden == 2304) return block_input_launch<2304>(embed, embed_norm, mask, drafts, reqs, w0, h, x, stream);
    I2D_BAD();
}

template <int HID, bool SB>
static int add_norm_launch(void* h, const void* sum, const void* w, void* x, int rows, void* stream) {
    gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kInk2), add_norm_kernel<HID, SB>, dim3((unsigned)rows), dim3(HID / PER), 0, gb_stream(stream),
                        static_cast<bf16*>(h), sum, static_cast<const bf16*>(w), static_cast<bf16*>(x));
    return GB_CHECK_LAUNCH();
}

// sum_bf16 0: `sum` is f32 [rows][hidden] (a bf16 value each); 1: bf16 [rows][hidden].
GB_EXPORT int gb_i2d_add_norm(void* h, const void* sum, const void* w, void* x, int rows, int hidden, int sum_bf16, void* stream) {
    if (rows < 0 || !h || !sum || !w || !x) I2D_BAD();
    if (rows == 0) return 0;
    if (hidden == 4608 && !sum_bf16) return add_norm_launch<4608, false>(h, sum, w, x, rows, stream);
    if (hidden == 4608) return add_norm_launch<4608, true>(h, sum, w, x, rows, stream);
    if (hidden == 2304 && !sum_bf16) return add_norm_launch<2304, false>(h, sum, w, x, rows, stream);
    if (hidden == 2304) return add_norm_launch<2304, true>(h, sum, w, x, rows, stream);
    I2D_BAD();
}

GB_EXPORT int gb_i2d_block_prep(const void* q, int ldq, const void* k, int ldk, const void* v, int ldv, int nq, int nkv, int gqa,
                                const int* req_p, int reqs, const void* q_norm, const void* k_norm, void* q_hat, void* kv, void* stream) {
    if (reqs < 0 || nkv < 1 || gqa < 1 || nq != gqa * nkv || ldq < nq * D || ldk < nkv * D || ldv < nkv * D || !q || !k || !v || !req_p ||
        !q_norm || !k_norm || !q_hat || !kv)
        I2D_BAD();
    if (reqs == 0) return 0;
    gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kInk2), block_prep_kernel, dim3((unsigned)(reqs * BLK), (unsigned)(nq + 2 * nkv)), dim3(D), 0,
                        gb_stream(stream), static_cast<const bf16*>(q), ldq, static_cast<const bf16*>(k), ldk, static_cast<const bf16*>(v), ldv, nq,
                        nkv, req_p, static_cast<const bf16*>(q_norm), static_cast<const bf16*>(k_norm), static_cast<bf16*>(q_hat),
                        static_cast<bf16*>(kv));
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_i2d_ctx_kv(const void* kvr, const void* vsrc, int nkv, int rows, const int* row_slot, const int* row_pos, const void* k_norm,
                            int local, void* dst, int ring_rows, const int* table, int max_blocks, int plane8, void* stream) {
    if (rows < 0 || nkv < 1 || !kvr || !row_slot || !row_pos || !k_norm || !dst || (local && ring_rows < WINDOW + BLK) ||
        (!local && (!table || max_blocks < 1)))
        I2D_BAD();
    if (rows == 0) return 0;
    gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kInk2), ctx_kv_kernel, dim3((unsigned)rows, (unsigned)(2 * nkv)), dim3(D), 0, gb_stream(stream),
                        static_cast<const bf16*>(kvr), static_cast<const bf16*>(vsrc), nkv, row_slot, row_pos, static_cast<const bf16*>(k_norm),
                        local, static_cast<bf16*>(dst), ring_rows, table, max_blocks, plane8);
    return GB_CHECK_LAUNCH();
}

// Partials a request at block start p needs (ctx groups + the block): host twin of ctx_span.
GB_EXPORT int gb_i2d_attn_parts(int local, int p) {
    if (p < 0) return -1;
    const int lo = local ? (p - WINDOW > 0 ? p - WINDOW : 0) : 0;
    if (p <= lo) return 1;
    const int tiles = (p - 1) / TILE - lo / TILE + 1;
    return (tiles + GROUP - 1) / GROUP + 1;
}

// The same for the Mini (3 query heads a KV head): the global layer's partials hold GROUP_MINI_GLOBAL tiles.
GB_EXPORT int gb_i2d_attn_parts_mini(int local, int p) {
    if (p < 0) return -1;
    const int lo = local ? (p - WINDOW > 0 ? p - WINDOW : 0) : 0;
    if (p <= lo) return 1;
    const int tiles = (p - 1) / TILE - lo / TILE + 1;
    const int grp = mini_group(local != 0, p);
    return (tiles + grp - 1) / grp + 1;
}

template <int GQA>
static int attention_launch(const AttnArgs& a, int reqs, void* stream) {
    static bool attr = false;
    constexpr int smem = GQA == 3 ? MV_SMEM : AttG<GQA>::SMEM;
    if (!attr) {
        const cudaError_t e = GQA == 3 ? cudaFuncSetAttribute(attn_part_mini_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)
                                       : cudaFuncSetAttribute(attn_part_kernel<GQA>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        if (e != cudaSuccess) return (int)e;
        attr = true;
    }
    cudaStream_t st = gb_stream(stream);
    if constexpr (GQA == 3)
        gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kInk2), attn_part_mini_kernel, dim3((unsigned)a.max_parts, (unsigned)a.nkv, (unsigned)reqs),
                            dim3(ATT_THREADS), (size_t)smem, st, a);
    else
        gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kInk2), attn_part_kernel<GQA>, dim3((unsigned)a.max_parts, (unsigned)a.nkv, (unsigned)reqs),
                            dim3(ATT_THREADS), (size_t)smem, st, a);
    int rc = GB_CHECK_LAUNCH();
    if (rc) return rc;
    gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kInk2), attn_merge_kernel<GQA>, dim3((unsigned)(reqs * BLK), (unsigned)(GQA * a.nkv)), dim3(D), 0, st, a);
    return GB_CHECK_LAUNCH();
}

// gqa: query heads a KV head (6 the Small's, 3 the Mini's).
GB_EXPORT int gb_i2d_attention(const void* q_hat, const void* kv_blk, const int* req_slot, const int* req_p, int reqs, const void* ring,
                               int ring_rows, const void* plane, int plane8, const int* table, int max_blocks, int local, int nkv, int gqa,
                               int max_parts, void* part_ml, void* part_o, void* out, void* stream) {
    if (reqs < 0 || nkv < 1 || max_parts < 1 || !q_hat || !kv_blk || !req_slot || !req_p || !part_ml || !part_o || !out ||
        (local && (!ring || ring_rows < WINDOW + BLK)) || (!local && (!plane || !table || max_blocks < 1)))
        I2D_BAD();
    if (reqs == 0) return 0;
    AttnArgs a{static_cast<const bf16*>(q_hat), static_cast<const bf16*>(kv_blk), req_slot, req_p, static_cast<const bf16*>(ring),
               ring_rows, plane, table, max_blocks, local, plane8, nkv, max_parts, static_cast<float*>(part_ml),
               static_cast<float*>(part_o), static_cast<bf16*>(out)};
    if (gqa == 6) return attention_launch<6>(a, reqs, stream);
    if (gqa == 3) return attention_launch<3>(a, reqs, stream);
    I2D_BAD();
}

// g [rows][ldg], u [rows][ldu] (bf16) -> out [rows][n].
GB_EXPORT int gb_i2d_silu_mul(const void* g, int ldg, const void* u, int ldu, int rows, int n, void* out, void* stream) {
    if (rows < 0 || n < 1 || ldg < n || ldu < n || !g || !u || !out) I2D_BAD();
    if (rows == 0) return 0;
    gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kInk2), silu_mul_kernel, dim3((unsigned)((n + 255) / 256), (unsigned)rows), dim3(256), 0,
                        gb_stream(stream), static_cast<const bf16*>(g), ldg, static_cast<const bf16*>(u), ldu, n, static_cast<bf16*>(out));
    return GB_CHECK_LAUNCH();
}

template <int HID>
static int markov_concat_launch(const void* hd, const void* frnn, const int* req_slot, int reqs, void* out, int out_ld, int out_col0, void* stream) {
    gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kInk2), markov_concat_kernel<HID>, dim3((unsigned)(reqs * (BLK - 1))), dim3(256), 0, gb_stream(stream),
                        static_cast<const bf16*>(hd), static_cast<const bf16*>(frnn), req_slot, static_cast<bf16*>(out), out_ld, out_col0);
    return GB_CHECK_LAUNCH();
}

// out rows of `out_ld` elements, the [hd | f_rnn] pair (2 hidden) at column out_col0 (the Small: out_ld = 2 hidden, out_col0 = 0).
GB_EXPORT int gb_i2d_markov_concat(const void* hd, const void* frnn, const int* req_slot, int reqs, int hidden, void* out, int out_ld,
                                   int out_col0, void* stream) {
    if (reqs < 0 || !hd || !frnn || !req_slot || !out || out_col0 < 0 || out_col0 % 8 || out_ld % 8 || out_ld < out_col0 + 2 * hidden) I2D_BAD();
    if (reqs == 0) return 0;
    if (hidden == 4608) return markov_concat_launch<4608>(hd, frnn, req_slot, reqs, out, out_ld, out_col0, stream);
    if (hidden == 2304) return markov_concat_launch<2304>(hd, frnn, req_slot, reqs, out, out_ld, out_col0, stream);
    I2D_BAD();
}

GB_EXPORT int gb_i2d_markov_step(int step, const int* drafts, int reqs, void* state, const void* w1, const void* wlo, const float* ctx_raw,
                                 const void* brnn, void* latent, void* stream) {
    if (step < 1 || step >= BLK || reqs < 0 || !drafts || !state || !w1 || !wlo || !ctx_raw || !brnn || !latent) I2D_BAD();
    if (reqs == 0) return 0;
    gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kInk2), markov_step_kernel, dim3((unsigned)reqs), dim3(256), 0, gb_stream(stream), step, drafts,
                        static_cast<bf16*>(state), static_cast<const bf16*>(w1), static_cast<const bf16*>(wlo), ctx_raw,
                        static_cast<const bf16*>(brnn), static_cast<bf16*>(latent));
    return GB_CHECK_LAUNCH();
}

// The Mini's step: the [state | w1(prev)] half of the step's rnn_proj input (the rest of x stays as the caller left it: zero) ...
GB_EXPORT int gb_i2d_markov_in(int step, const int* drafts, int reqs, const void* state, const void* w1, void* x, int ld, void* stream) {
    if (step < 1 || step >= BLK || reqs < 0 || !drafts || !state || !w1 || !x || ld < 2 * RANK) I2D_BAD();
    if (reqs == 0) return 0;
    gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kInk2), markov_in_kernel, dim3((unsigned)reqs), dim3(RANK), 0, gb_stream(stream), step, drafts,
                        static_cast<const bf16*>(state), static_cast<const bf16*>(w1), static_cast<bf16*>(x), ld);
    return GB_CHECK_LAUNCH();
}

// ... and the gate on the step's f32 output y_step [reqs][768] and the block's context half ctx_raw [reqs * 7][768] (no bias in either).
GB_EXPORT int gb_i2d_markov_gate(int step, int reqs, void* state, const float* y_step, const float* ctx_raw, const void* brnn, void* latent,
                                 void* stream) {
    if (step < 1 || step >= BLK || reqs < 0 || !state || !y_step || !ctx_raw || !brnn || !latent) I2D_BAD();
    if (reqs == 0) return 0;
    gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kInk2), markov_gate_kernel, dim3((unsigned)reqs), dim3(RANK), 0, gb_stream(stream), step,
                        static_cast<bf16*>(state), y_step, ctx_raw, static_cast<const bf16*>(brnn), static_cast<bf16*>(latent));
    return GB_CHECK_LAUNCH();
}

// logits [b][n] (f32 holding bf16 values) of step `step`; base rows [b*8 + step] at stride ld_base elements.
GB_EXPORT int gb_i2d_markov_logits_ld(int step, const void* latent, int reqs, const void* fold_w, const void* fold_b, const void* base,
                                      long long ld_base, int n, int col_base, int valid, float* logits, void* stream) {
    if (step < 1 || step >= BLK || reqs < 0 || n < 1 || ld_base < n || !latent || !fold_w || !fold_b || !base || !logits) I2D_BAD();
    if (reqs == 0) return 0;
    gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kInk2), markov_logits_kernel, dim3((unsigned)((n + ML_ROWS - 1) / ML_ROWS), (unsigned)((reqs + ML_REQS - 1) / ML_REQS)),
                        dim3(ML_WARPS * 32), 0, gb_stream(stream), step, static_cast<const bf16*>(latent), static_cast<const bf16*>(fold_w),
                        static_cast<const bf16*>(fold_b), static_cast<const bf16*>(base), ld_base, n, col_base, valid, reqs, logits);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_i2d_markov_logits(int step, const void* latent, int reqs, const void* fold_w, const void* fold_b, const void* base, int n,
                                   int col_base, int valid, float* logits, void* stream) {
    return gb_i2d_markov_logits_ld(step, latent, reqs, fold_w, fold_b, base, n, n, col_base, valid, logits, stream);
}

// DraftSlim's Markov step (above): scores [reqs][n] f32 and pmax [reqs][2 ceil(n / 1024)] f32 are scratch, gkey u64 [reqs] and gdone u32 [reqs] are
// zero on entry and on exit, dst [req][dst_ld] i32 receives the step's pick at column `step`.
GB_EXPORT int gb_i2d_markov_slim(int step, const void* latent, int reqs, const void* vr, const void* proxy, const void* fold_b,
                                 const void* fold_w, const void* base, long long ld_base, int n, int valid, float* scores, float* pmax,
                                 void* gkey, void* gdone, int* dst, int dst_ld, void* stream) {
    const int nblk = (n + SL_ROWS - 1) / SL_ROWS;
    if (step < 1 || step >= BLK || reqs < 0 || reqs > 65535 || n < 1 || ld_base < n || valid < 1 || valid > n || nblk > SL_MAXB || dst_ld <= step ||
        ((n + 31) / 32 + SL_PICK_BLOCKS - 1) / SL_PICK_BLOCKS * 32 > SL_PICK_MAXROWS ||
        !latent || !vr || !proxy || !fold_b || !fold_w || !base || !scores || !pmax || !gkey || !gdone || !dst)
        I2D_BAD();
    if (reqs == 0) return 0;
    cudaStream_t st = gb_stream(stream);
    const int rc = gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kInk2), slim_scan_kernel, dim3((unsigned)nblk, (unsigned)reqs), dim3(SL_THREADS), 0, st,
                                       step, static_cast<const bf16*>(latent), static_cast<const float*>(vr), static_cast<const bf16*>(proxy),
                                       static_cast<const bf16*>(fold_b), static_cast<const bf16*>(base), ld_base, n, valid, scores, pmax);
    if (rc != 0) return rc;
    gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kInk2), slim_pick_kernel, dim3((unsigned)SL_PICK_BLOCKS, (unsigned)reqs), dim3(SL_THREADS), 0, st, step,
                        static_cast<const bf16*>(latent), static_cast<const float*>(scores), static_cast<const float*>(pmax), nblk,
                        static_cast<const bf16*>(fold_w), static_cast<const bf16*>(fold_b), static_cast<const bf16*>(base), ld_base, n, valid,
                        static_cast<unsigned long long*>(gkey), static_cast<unsigned*>(gdone), dst, dst_ld);
    return GB_CHECK_LAUNCH();
}

// Variant (c) of the Markov head (no fold): the logits of step `step` from the base rows and the unembed's output for the head's hidden state.
// grid (ceil(n / 256), reqs), 256 threads: x = bf16(base + delta), logit = bf16(float(30 tanh(x / 30))) in double, -inf past the valid vocabulary.
__global__ void __launch_bounds__(256) markov_logits_delta_kernel(int step, const bf16* __restrict__ delta, const bf16* __restrict__ base,
                                                                  long long ld_base, int n, int col_base, int valid, float* __restrict__ logits) {
    const int v = blockIdx.x * 256 + threadIdx.x;
    if (v >= n) return;
    const size_t b = blockIdx.y;
    const float x = rbf(__fadd_rn(bf(base[(b * BLK + step) * ld_base + v]), bf(delta[b * n + v])));
    logits[b * n + v] = col_base + v >= valid ? __int_as_float(0xff800000) : rbf((float)(30.0 * tanh((double)x / 30.0)));
}

// out [rows][n] bf16 = bf16(y [rows][n] f32 + bias [n] bf16): one fp32 add, one rounding.
__global__ void __launch_bounds__(256) bias_bf16_kernel(const float* __restrict__ y, const bf16* __restrict__ bias, int rows, int n, bf16* __restrict__ out) {
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= (size_t)rows * n) return;
    out[i] = tobf(__fadd_rn(y[i], bf(bias[i % n])));
}

GB_EXPORT int gb_i2d_markov_logits_delta(int step, const void* delta, int reqs, const void* base, long long ld_base, int n, int col_base, int valid,
                                         float* logits, void* stream) {
    if (step < 1 || step >= BLK || reqs < 0 || n < 1 || ld_base < n || !delta || !base || !logits) I2D_BAD();
    if (reqs == 0) return 0;
    markov_logits_delta_kernel<<<dim3((unsigned)((n + 255) / 256), (unsigned)reqs), 256, 0, gb_stream(stream)>>>(
        step, static_cast<const bf16*>(delta), static_cast<const bf16*>(base), ld_base, n, col_base, valid, logits);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_i2d_bias_bf16(const float* y, const void* bias, int rows, int n, void* out, void* stream) {
    if (rows < 0 || n < 1 || !y || !bias || !out) I2D_BAD();
    if (rows == 0) return 0;
    const long long total = (long long)rows * n;
    bias_bf16_kernel<<<(unsigned)((total + 255) / 256), 256, 0, gb_stream(stream)>>>(y, static_cast<const bf16*>(bias), rows, n,
                                                                                      static_cast<bf16*>(out));
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_i2d_fold_pack(const float* ft, long long ld_ft, const float* fb, int n, void* fold_w, void* fold_b, void* stream) {
    if (n < 1 || ld_ft < n || !ft || !fb || !fold_w || !fold_b) I2D_BAD();
    fold_pack_kernel<<<(unsigned)((n + 31) / 32), 256, 0, gb_stream(stream)>>>(ft, ld_ft, fb, n, static_cast<bf16*>(fold_w),
                                                                                static_cast<bf16*>(fold_b));
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_i2d_fold(const void* unembed, int n, const void* wout, const void* bout, void* fold_w, void* fold_b, void* stream) {
    if (n < 1 || !unembed || !wout || !bout || !fold_w || !fold_b) I2D_BAD();
    fold_kernel<<<(unsigned)((n + FOLD_ROWS - 1) / FOLD_ROWS), 256, 0, gb_stream(stream)>>>(
        static_cast<const bf16*>(unembed), n, static_cast<const bf16*>(wout), static_cast<const bf16*>(bout), static_cast<bf16*>(fold_w),
        static_cast<bf16*>(fold_b));
    return GB_CHECK_LAUNCH();
}
