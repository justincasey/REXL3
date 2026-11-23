// gb-nvcc: --fmad=false
// Inkling 2's vision tower (the port spec §5; vLLM PR #67325 @1448919f `vllm/models/inkling2/nvidia/{vision.py,ops/vision.py}`): the
// stages around the bf16 linears (`inkling2_linear.cu`, which the Rust side calls for every projection). bf16 storage, fp32 math,
// rounded to bf16 exactly where the reference's eager ops round:
//
//   embed     hidden = bf16(bf16(patch) + bf16(lerp(pos grid)))      (CLS: bf16(class + cls_position))
//             hidden = bf16(ln_pre(hidden)),  normed = bf16(ln_1^0(hidden))
//   qkv post  u = bf16(acc + b); q, k rotated in fp32 (2D axial interleaved RoPE), rounded to bf16
//   attention non-causal over the image's own rows (CLS + its native patches), fp32 online softmax, bf16 out
//   residual  u = bf16(acc + b); hidden = bf16(hidden + bf16(u * gamma)); normed = bf16(LN(hidden))
//   gelu      out = bf16(gelu_erf(bf16(acc [+ b])))
//
// --fmad=false: every fused multiply-add below is an explicit fmaf where the reference has one (LayerNorm's affine, the lerp, the
// rotation); nothing else contracts. Every reduction has one fixed order (per-thread strided partials, then a fixed shuffle tree, then
// the warps in order), so a row's bits depend on that row's inputs alone: the same at every row count and batch composition.

#include <stdint.h>

#include "common.cuh"

namespace {

constexpr int DIM = 1024;      // tower width
constexpr int HD = 64;         // head dim
constexpr int HEADS = 16;
constexpr int GRID_SIDE = 32;  // posemb_grid_size
constexpr int LN_THREADS = 256;
constexpr int PER = DIM / LN_THREADS;  // 4 columns a thread: tid, tid + 256, ...

__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float ld(const __nv_bfloat16* p) { return __bfloat162float(*p); }

// Sum over the 256 threads of a block in one fixed order: shuffle tree within each warp, then the 8 warp sums in order.
__device__ __forceinline__ float block_sum(float v, float* red) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    __syncthreads();  // `red` may still be read by a previous call
    if (lane == 0) red[warp] = v;
    __syncthreads();
    float s = red[0];
#pragma unroll
    for (int w = 1; w < LN_THREADS / 32; ++w) s += red[w];
    return s;
}

// LayerNorm of the thread's PER columns (x already bf16 values), torch's fp32 statistics: mean, then the mean of squared deviations.
__device__ __forceinline__ void layer_norm(const float (&x)[PER], const __nv_bfloat16* __restrict__ w, const __nv_bfloat16* __restrict__ b,
                                           float eps, float* red, float (&y)[PER]) {
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < PER; ++j) s += x[j];
    const float mean = block_sum(s, red) / (float)DIM;
    float d[PER], q = 0.f;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        d[j] = x[j] - mean;
        q += d[j] * d[j];
    }
    const float rstd = rsqrtf(block_sum(q, red) / (float)DIM + eps);
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int c = threadIdx.x + j * LN_THREADS;
        y[j] = fmaf(ld(w + c), d[j] * rstd, ld(b + c));
    }
}

// align_corners=False bilinear source coordinates on a GRID_SIDE grid, clamped.
__device__ __forceinline__ void source_coords(int index, int target, int& s0, int& s1, float& w0, float& w1) {
    float c = __fdiv_rn((float)GRID_SIDE * ((float)index + 0.5f), (float)target) - 0.5f;
    c = fmaxf(0.f, fminf(c, (float)(GRID_SIDE - 1)));
    s0 = (int)floorf(c);
    s1 = min(s0 + 1, GRID_SIDE - 1);
    w1 = c - (float)s0;
    w0 = 1.f - w1;
}

__device__ __forceinline__ float lerp(float a, float b, float wa, float wb) { return wa >= wb ? fmaf(a, wa, b * wb) : fmaf(b, wb, a * wa); }
// Row metadata (int4): .x = native y, .y = native x, .z = native grid h, .w = native grid w; CLS rows have y = x = -1. `prow` is the
// row's patch embedding (unused on CLS).
__global__ void __launch_bounds__(LN_THREADS)
    embed_kernel(const __nv_bfloat16* __restrict__ pe, const int4* __restrict__ meta, const int* __restrict__ prow,
                 const __nv_bfloat16* __restrict__ grid, const __nv_bfloat16* __restrict__ cls, const __nv_bfloat16* __restrict__ cls_pos,
                 const __nv_bfloat16* __restrict__ pre_w, const __nv_bfloat16* __restrict__ pre_b, const __nv_bfloat16* __restrict__ ln_w,
                 const __nv_bfloat16* __restrict__ ln_b, __nv_bfloat16* __restrict__ hidden, __nv_bfloat16* __restrict__ normed, float eps) {
    __shared__ float red[LN_THREADS / 32];
    const size_t row = blockIdx.x;
    const int4 m = meta[row];
    float x[PER];
    if (m.x < 0) {
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            const int c = threadIdx.x + j * LN_THREADS;
            x[j] = bf16r(ld(cls + c) + ld(cls_pos + c));
        }
    } else {
        int y0, y1, x0, x1;
        float wy0, wy1, wx0, wx1;
        source_coords(m.x, m.z, y0, y1, wy0, wy1);
        source_coords(m.y, m.w, x0, x1, wx0, wx1);
        const __nv_bfloat16* p = pe + (size_t)prow[row] * DIM;
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            const int c = threadIdx.x + j * LN_THREADS;
            const float v00 = ld(grid + (size_t)(y0 * GRID_SIDE + x0) * DIM + c), v01 = ld(grid + (size_t)(y0 * GRID_SIDE + x1) * DIM + c);
            const float v10 = ld(grid + (size_t)(y1 * GRID_SIDE + x0) * DIM + c), v11 = ld(grid + (size_t)(y1 * GRID_SIDE + x1) * DIM + c);
            const float top = lerp(v00, v01, wx0, wx1), bottom = lerp(v10, v11, wx0, wx1);
            x[j] = bf16r(ld(p + c) + bf16r(lerp(top, bottom, wy0, wy1)));
        }
    }
    float y[PER];
    layer_norm(x, pre_w, pre_b, eps, red, y);
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        x[j] = bf16r(y[j]);
        hidden[row * DIM + threadIdx.x + j * LN_THREADS] = __float2bfloat16_rn(x[j]);
    }
    layer_norm(x, ln_w, ln_b, eps, red, y);
#pragma unroll
    for (int j = 0; j < PER; ++j) normed[row * DIM + threadIdx.x + j * LN_THREADS] = __float2bfloat16_rn(y[j]);
}

// qkv = bf16(acc + bias) for `rows` rows starting at token row `row0`; q and k pairs rotated: pair p of a head turns by
// (x + 1) * inv_freq[p] for p < 16 and (y + 1) * inv_freq[p - 16] above (CLS: angle 0). The projection comes as three fp32 matrices
// (q, k, v: row r of each at `lda * r`, 1024 columns): the Small's fused [rows, 3072] product is the same three pointers one 1024
// apart with lda 3072, the Mini's three dense EXL3 outputs are three [rows, 1024] buffers with lda 1024. `bias` (bf16 [3072], q then k
// then v) is added in fp32 before the rounding; null when the projection's epilogue already added it.
__global__ void qkv_post_kernel(const float* __restrict__ accq, const float* __restrict__ acck, const float* __restrict__ accv, int lda,
                                const __nv_bfloat16* __restrict__ bias, const int4* __restrict__ meta, const float* __restrict__ inv_freq,
                                __nv_bfloat16* __restrict__ qkv, int row0, int rows) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;  // pair index over [rows, 3 * DIM / 2]
    constexpr int PAIRS = 3 * DIM / 2;
    if (i >= (size_t)rows * PAIRS) return;
    const size_t r = i / PAIRS;
    const int col = (int)(i % PAIRS) * 2;
    const int which = col / DIM;  // 0 q, 1 k, 2 v
    const float* a = (which == 0 ? accq : which == 1 ? acck : accv) + r * lda + (col - which * DIM);
    float e = bf16r(bias ? a[0] + ld(bias + col) : a[0]), o = bf16r(bias ? a[1] + ld(bias + col + 1) : a[1]);
    if (col < 2 * DIM) {
        const int pair = (col % HD) / 2;
        const int4 m = meta[row0 + r];
        const int pos = (pair < HD / 4 ? m.y : m.x) + 1;
        const float ang = (float)pos * inv_freq[pair % (HD / 4)];
        const float cs = cosf(ang), sn = sinf(ang);
        const float e2 = fmaf(e, cs, -(o * sn)), o2 = fmaf(o, cs, e * sn);
        e = e2;
        o = o2;
    }
    __nv_bfloat16* out = qkv + (size_t)(row0 + r) * (3 * DIM) + col;
    out[0] = __float2bfloat16_rn(e);
    out[1] = __float2bfloat16_rn(o);
}

// Non-causal attention of every row of an image over the image's rows (`cu[img] .. cu[img + 1]`), one thread a query row and head,
// keys in tiles of KT through shared memory (fp32), an online softmax with one rescale per SUB keys. The key order is the image's
// row order; nothing depends on the other images or on how many query rows share a block.
constexpr int QB = 128;  // query rows a block
constexpr int KT = 64;   // keys a tile
constexpr int SUB = 16;  // keys per softmax update

__global__ void __launch_bounds__(QB) attn_kernel(const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ cu,
                                                  __nv_bfloat16* __restrict__ out, float scale) {
    __shared__ __align__(16) float ks[KT][HD];
    __shared__ __align__(16) float vs[KT][HD];
    const int img = blockIdx.z, head = blockIdx.y;
    const int start = cu[img], len = cu[img + 1] - start;
    const int qi = blockIdx.x * QB + threadIdx.x;
    if (blockIdx.x * QB >= len) return;  // the whole block is past this image
    const bool live = qi < len;
    float q[HD], acc[HD];
    if (live) {
        const __nv_bfloat16* qp = qkv + (size_t)(start + qi) * (3 * DIM) + head * HD;
#pragma unroll
        for (int d = 0; d < HD; ++d) {
            q[d] = ld(qp + d);
            acc[d] = 0.f;
        }
    }
    float mx = -INFINITY, l = 0.f;
    for (int k0 = 0; k0 < len; k0 += KT) {
        const int nk = min(KT, len - k0);
        __syncthreads();
        for (int idx = threadIdx.x; idx < KT * HD; idx += QB) {
            const int j = idx / HD, d = idx % HD;
            float kv = 0.f, vv = 0.f;
            if (j < nk) {
                const __nv_bfloat16* base = qkv + (size_t)(start + k0 + j) * (3 * DIM) + head * HD + d;
                kv = ld(base + DIM);
                vv = ld(base + 2 * DIM);
            }
            ks[j][d] = kv;
            vs[j][d] = vv;
        }
        __syncthreads();
        if (!live) continue;
        for (int j0 = 0; j0 < nk; j0 += SUB) {
            float s[SUB];
            float m2 = mx;
#pragma unroll
            for (int j = 0; j < SUB; ++j) {
                if (j0 + j < nk) {
                    const float4* kr = reinterpret_cast<const float4*>(ks[j0 + j]);
                    float dot = 0.f;
#pragma unroll
                    for (int d4 = 0; d4 < HD / 4; ++d4) {
                        const float4 kk = kr[d4];
                        dot = fmaf(q[4 * d4], kk.x, dot);
                        dot = fmaf(q[4 * d4 + 1], kk.y, dot);
                        dot = fmaf(q[4 * d4 + 2], kk.z, dot);
                        dot = fmaf(q[4 * d4 + 3], kk.w, dot);
                    }
                    s[j] = dot * scale;
                    m2 = fmaxf(m2, s[j]);
                } else {
                    s[j] = -INFINITY;
                }
            }
            const float corr = expf(mx - m2);  // exp(-inf) = 0 on the first update
            l *= corr;
#pragma unroll
            for (int d = 0; d < HD; ++d) acc[d] *= corr;
            mx = m2;
#pragma unroll
            for (int j = 0; j < SUB; ++j) {
                if (j0 + j < nk) {
                    const float p = expf(s[j] - mx);
                    l += p;
                    const float4* vr = reinterpret_cast<const float4*>(vs[j0 + j]);
#pragma unroll
                    for (int d4 = 0; d4 < HD / 4; ++d4) {
                        const float4 vv = vr[d4];
                        acc[4 * d4] = fmaf(p, vv.x, acc[4 * d4]);
                        acc[4 * d4 + 1] = fmaf(p, vv.y, acc[4 * d4 + 1]);
                        acc[4 * d4 + 2] = fmaf(p, vv.z, acc[4 * d4 + 2]);
                        acc[4 * d4 + 3] = fmaf(p, vv.w, acc[4 * d4 + 3]);
                    }
                }
            }
        }
    }
    if (!live) return;
    const float inv = 1.f / l;
    __nv_bfloat16* op = out + (size_t)(start + qi) * DIM + head * HD;
#pragma unroll
    for (int d = 0; d < HD; ++d) op[d] = __float2bfloat16_rn(acc[d] * inv);
}

// hidden = bf16(hidden + bf16(bf16(acc + bias) * gamma)) for `rows` rows from `row0` (`bias` null: the projection's epilogue added it);
// with ln_w, normed = bf16(LN(hidden)).
__global__ void __launch_bounds__(LN_THREADS)
    resid_kernel(const float* __restrict__ acc, const __nv_bfloat16* __restrict__ bias, const __nv_bfloat16* __restrict__ gamma,
                 __nv_bfloat16* __restrict__ hidden, const __nv_bfloat16* __restrict__ ln_w, const __nv_bfloat16* __restrict__ ln_b,
                 __nv_bfloat16* __restrict__ normed, int row0, float eps) {
    __shared__ float red[LN_THREADS / 32];
    const size_t r = blockIdx.x, row = row0 + r;
    float x[PER];
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int c = threadIdx.x + j * LN_THREADS;
        const float u = bf16r(bias ? acc[r * DIM + c] + ld(bias + c) : acc[r * DIM + c]);
        x[j] = bf16r(ld(hidden + row * DIM + c) + bf16r(u * ld(gamma + c)));
        hidden[row * DIM + c] = __float2bfloat16_rn(x[j]);
    }
    if (ln_w == nullptr) return;
    float y[PER];
    layer_norm(x, ln_w, ln_b, eps, red, y);
#pragma unroll
    for (int j = 0; j < PER; ++j) normed[row * DIM + threadIdx.x + j * LN_THREADS] = __float2bfloat16_rn(y[j]);
}

// out [rows, n] (row stride n) = bf16(gelu_erf(bf16(acc + bias))); bias may be null (the projector has none).
__global__ void bias_gelu_kernel(const float* __restrict__ acc, const __nv_bfloat16* __restrict__ bias, __nv_bfloat16* __restrict__ out,
                                 int n, size_t total) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int c = (int)(i % n);
    const float u = bf16r(bias ? acc[i] + ld(bias + c) : acc[i]);
    out[i] = __float2bfloat16_rn((u * 0.5f) * (1.f + erff(u * 0.70710678118654752440f)));
}

unsigned blocks_for(size_t n, int threads) { return (unsigned)((n + threads - 1) / threads); }

}  // namespace

// ---------------------------------------------------------------------------------------------------------------
// C ABI. Every launcher launches on `stream` and returns without synchronising; the Rust wrapper checks buffer sizes.

// pe bf16 [patches, 1024]; meta int4 [rows] (y, x, h, w; CLS: x = y = -1); prow int [rows]; grid bf16 [32 * 32, 1024]; cls, cls_pos,
// pre_w/b, ln_w/b bf16 [1024]; hidden, normed bf16 [rows, 1024].
GB_EXPORT int gb_inkling2_vis_embed(const void* pe, const void* meta, const void* prow, const void* grid, const void* cls, const void* cls_pos,
                                    const void* pre_w, const void* pre_b, const void* ln_w, const void* ln_b, void* hidden, void* normed,
                                    int rows, float eps, void* stream) {
    if (rows < 0) return (int)cudaErrorInvalidValue;
    if (rows == 0) return 0;
    embed_kernel<<<rows, LN_THREADS, 0, gb_stream(stream)>>>(
        static_cast<const __nv_bfloat16*>(pe), static_cast<const int4*>(meta), static_cast<const int*>(prow),
        static_cast<const __nv_bfloat16*>(grid), static_cast<const __nv_bfloat16*>(cls), static_cast<const __nv_bfloat16*>(cls_pos),
        static_cast<const __nv_bfloat16*>(pre_w), static_cast<const __nv_bfloat16*>(pre_b), static_cast<const __nv_bfloat16*>(ln_w),
        static_cast<const __nv_bfloat16*>(ln_b), static_cast<__nv_bfloat16*>(hidden), static_cast<__nv_bfloat16*>(normed), eps);
    return GB_CHECK_LAUNCH();
}

// acc f32 [rows, 3072] (the fused qkv linear of token rows row0 .. row0 + rows); bias bf16 [3072]; meta int4 [all rows]; inv_freq f32
// [16]; qkv bf16 [all rows, 3072].
GB_EXPORT int gb_inkling2_vis_qkv_post(const void* acc, const void* bias, const void* meta, const void* inv_freq, void* qkv, int row0,
                                       int rows, void* stream) {
    if (rows < 0 || row0 < 0) return (int)cudaErrorInvalidValue;
    if (rows == 0) return 0;
    const size_t n = (size_t)rows * (3 * DIM / 2);
    const float* a = static_cast<const float*>(acc);
    qkv_post_kernel<<<blocks_for(n, 256), 256, 0, gb_stream(stream)>>>(
        a, a + DIM, a + 2 * DIM, 3 * DIM, static_cast<const __nv_bfloat16*>(bias), static_cast<const int4*>(meta),
        static_cast<const float*>(inv_freq), static_cast<__nv_bfloat16*>(qkv), row0, rows);
    return GB_CHECK_LAUNCH();
}

// The same from three projections: accq, acck, accv f32 [rows, 1024] each (token rows row0 .. row0 + rows, row stride `lda` >= 1024),
// bias bf16 [3072] (q, k, v concatenated) or null when the projections' epilogues added it.
GB_EXPORT int gb_inkling2_vis_qkv_post3(const void* accq, const void* acck, const void* accv, int lda, const void* bias, const void* meta,
                                        const void* inv_freq, void* qkv, int row0, int rows, void* stream) {
    if (rows < 0 || row0 < 0 || lda < DIM) return (int)cudaErrorInvalidValue;
    if (rows == 0) return 0;
    const size_t n = (size_t)rows * (3 * DIM / 2);
    qkv_post_kernel<<<blocks_for(n, 256), 256, 0, gb_stream(stream)>>>(
        static_cast<const float*>(accq), static_cast<const float*>(acck), static_cast<const float*>(accv), lda,
        static_cast<const __nv_bfloat16*>(bias), static_cast<const int4*>(meta), static_cast<const float*>(inv_freq),
        static_cast<__nv_bfloat16*>(qkv), row0, rows);
    return GB_CHECK_LAUNCH();
}

// qkv bf16 [rows, 3072]; cu int [images + 1] (row offsets); out bf16 [rows, 1024]; max_len the longest image's rows.
GB_EXPORT int gb_inkling2_vis_attention(const void* qkv, const void* cu, void* out, int images, int max_len, float scale, void* stream) {
    if (images < 0 || max_len < 0) return (int)cudaErrorInvalidValue;
    if (images == 0 || max_len == 0) return 0;
    const dim3 grid(blocks_for((size_t)max_len, QB), HEADS, (unsigned)images);
    attn_kernel<<<grid, QB, 0, gb_stream(stream)>>>(static_cast<const __nv_bfloat16*>(qkv), static_cast<const int*>(cu),
                                                    static_cast<__nv_bfloat16*>(out), scale);
    return GB_CHECK_LAUNCH();
}

// acc f32 [rows, 1024] (token rows row0 ..); bias (null: already in acc), gamma bf16 [1024]; hidden bf16 [all rows, 1024]; ln_w/b null for no norm.
GB_EXPORT int gb_inkling2_vis_resid(const void* acc, const void* bias, const void* gamma, void* hidden, const void* ln_w, const void* ln_b,
                                    void* normed, int row0, int rows, float eps, void* stream) {
    if (rows < 0 || row0 < 0 || (ln_w && (!ln_b || !normed))) return (int)cudaErrorInvalidValue;
    if (rows == 0) return 0;
    resid_kernel<<<rows, LN_THREADS, 0, gb_stream(stream)>>>(
        static_cast<const float*>(acc), static_cast<const __nv_bfloat16*>(bias), static_cast<const __nv_bfloat16*>(gamma),
        static_cast<__nv_bfloat16*>(hidden), static_cast<const __nv_bfloat16*>(ln_w), static_cast<const __nv_bfloat16*>(ln_b),
        static_cast<__nv_bfloat16*>(normed), row0, eps);
    return GB_CHECK_LAUNCH();
}

// out bf16 [rows, n] = gelu(bf16(acc f32 [rows, n] + bias)); bias bf16 [n] or null.
GB_EXPORT int gb_inkling2_vis_bias_gelu(const void* acc, const void* bias, void* out, int rows, int n, void* stream) {
    if (rows < 0 || n <= 0) return (int)cudaErrorInvalidValue;
    if (rows == 0) return 0;
    const size_t total = (size_t)rows * n;
    bias_gelu_kernel<<<blocks_for(total, 256), 256, 0, gb_stream(stream)>>>(
        static_cast<const float*>(acc), static_cast<const __nv_bfloat16*>(bias), static_cast<__nv_bfloat16*>(out), n, total);
    return GB_CHECK_LAUNCH();
}
