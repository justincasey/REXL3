// gb-nvcc: --fmad=false
// Inkling 2's vocabulary-parallel top-k / argmax (the numerics notes U14, the port spec §3.15). Each rank holds a 50,256-column shard of the fp32
// soft-capped logits (gb_inkling2_lin mode 3: padding columns >= 200,058 are already -inf). The order is total: a value is better when it
// is larger, equal values go to the LOWER global index, and NaN counts as -inf. Greedy is k = 1.
//
//   local:  the shard's best k (value, global index) a row, in that order, written as f32 pairs into this rank's block of an exchange
//           buffer [ranks, rows, k, 2] (the index as an f32, exact below 2^24); the other ranks' blocks get -0.0 (fill), so the buffer
//           summed over the ranks in fp32 (the family's one-shot all-reduce) is the gather, bit for bit (x + -0.0 == x)
//   merge:  the global best k from the gathered buffer: a k-way merge of the ranks' sorted lists under the same order
//
// Equal to the first-max argmax over the whole unpadded vocabulary for k = 1, on any shard split (tested).

#include <stdint.h>

#include "common.cuh"
#include "pdl.cuh"

namespace {

constexpr int kThreads = 1024;
constexpr int kMaxK = 64;
constexpr int kMaxRanks = 16;

__device__ __forceinline__ bool better(float av, int ai, float bv, int bi) { return av > bv || (av == bv && ai < bi); }

__device__ __forceinline__ float clean(float v) { return v != v ? __int_as_float(0xff800000) : v; }

// Block (row): k rounds; round r finds the best element strictly after the previous pick in the total order.
__global__ void __launch_bounds__(kThreads) local_kernel(const float* __restrict__ logits, int ld, int n, int base, int valid, int k,
                                                         int rank, int ranks, int rows, float* __restrict__ exch) {
    gbp_pdl::pdl_wait();     // PDL: nothing is read or written before the predecessor has completed
    gbp_pdl::pdl_trigger();
    __shared__ float sv[kThreads / 32];
    __shared__ int si[kThreads / 32];
    const int row = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const float ninf = __int_as_float(0xff800000);
    const float* l = logits + (size_t)row * ld;
    float pv = __int_as_float(0x7f800000);   // previous pick: +inf, index -1 (everything is after it)
    int pi = -1;
    float* outp = exch + (((size_t)rank * rows + row) * k) * 2;
    for (int r = 0; r < k; ++r) {
        float bv = ninf;
        int bi = 0x7fffffff;
        for (int c = threadIdx.x; c < n; c += kThreads) {
            const int g = base + c;
            if (g >= valid) break;
            const float v = clean(l[c]);
            if (better(pv, pi, v, g) && better(v, g, bv, bi)) {
                bv = v;
                bi = g;
            }
        }
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (better(ov, oi, bv, bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            sv[warp] = bv;
            si[warp] = bi;
        }
        __syncthreads();
        if (warp == 0) {
            bv = sv[lane];
            bi = si[lane];
#pragma unroll
            for (int o = 16; o >= 1; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (better(ov, oi, bv, bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                sv[0] = bv;
                si[0] = bi;
            }
        }
        __syncthreads();
        // no candidate left keeps the sentinel (-inf, INT_MAX): nothing is after it, so the later rounds find none either
        pv = sv[0];
        pi = si[0];
        __syncthreads();
        if (threadIdx.x == 0) {
            // fewer than k candidates: a -inf entry with index -1 (merged after every real one)
            const bool none = pi == 0x7fffffff;
            outp[2 * r] = none ? ninf : pv;
            outp[2 * r + 1] = none ? -1.0f : (float)pi;
        }
    }
}

__global__ void fill_kernel(float* __restrict__ exch, int rank, int ranks, size_t per_rank) {
    gbp_pdl::pdl_wait();     // PDL: nothing is read or written before the predecessor has completed
    gbp_pdl::pdl_trigger();
    const float nz = __int_as_float(0x80000000);
    const size_t total = (size_t)ranks * per_rank;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x)
        if (i / per_rank != (size_t)rank) exch[i] = nz;
}

// One thread a row: merge the ranks' sorted lists.
__global__ void merge_kernel(const float* __restrict__ exch, int ranks, int rows, int k, float* __restrict__ vals, int* __restrict__ idx) {
    gbp_pdl::pdl_wait();     // PDL: nothing is read or written before the predecessor has completed
    gbp_pdl::pdl_trigger();
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    int at[kMaxRanks];
    for (int r = 0; r < ranks; ++r) at[r] = 0;
    for (int j = 0; j < k; ++j) {
        int br = -1;
        float bv = 0.f;
        int bi = -1;
        for (int r = 0; r < ranks; ++r) {
            if (at[r] >= k) continue;
            const float* p = exch + (((size_t)r * rows + row) * k + at[r]) * 2;
            const float v = clean(p[0]);
            const int i = p[1] < 0.f ? 0x7fffffff : (int)p[1];
            if (br < 0 || better(v, i, bv, bi)) {
                br = r;
                bv = v;
                bi = i;
            }
        }
        at[br] += 1;
        vals[(size_t)row * k + j] = bi == 0x7fffffff ? __int_as_float(0xff800000) : bv;
        idx[(size_t)row * k + j] = bi == 0x7fffffff ? -1 : bi;
    }
}

}  // namespace

// This rank's best k a row of logits [rows, ld] f32 (n shard columns, column c = global index base + c, global indices >= valid ignored)
// into exch [ranks, rows, k, 2] f32 at block `rank` (value, index as f32; -inf / -1 past the candidates); fill != 0 also writes -0.0
// into every other rank's block (the disjoint-support gather by fp32 sum). k <= 64, ranks <= 16.
GB_EXPORT int gb_inkling2_vocab_topk_local(const void* logits, int ld, int n, int base, int valid, int k, int rank, int ranks, int rows,
                                           int fill, void* exch, void* stream) {
    if (rows < 0 || n <= 0 || ld < n || base < 0 || k < 1 || k > kMaxK || ranks < 1 || ranks > kMaxRanks || rank < 0 || rank >= ranks ||
        !logits || !exch)
        return (int)cudaErrorInvalidValue;
    if (rows == 0) return 0;
    cudaStream_t st = gb_stream(stream);
    if (fill && ranks > 1) {
        const size_t per = (size_t)rows * k * 2;
        gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kInk2), fill_kernel,
                            dim3((unsigned)((ranks * per + 255) / 256 < 1024 ? (ranks * per + 255) / 256 : 1024)), dim3(256), 0, st,
                            static_cast<float*>(exch), rank, ranks, per);
        if (cudaGetLastError() != cudaSuccess) return (int)cudaErrorLaunchFailure;
    }
    gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kInk2), local_kernel, dim3((unsigned)rows), dim3(kThreads), 0, st,
                        static_cast<const float*>(logits), ld, n, base, valid, k, rank, ranks, rows, static_cast<float*>(exch));
    return GB_CHECK_LAUNCH();
}

// vals [rows, k] f32 and idx [rows, k] i32 (global token ids, best first; -1 / -inf past the candidates) from the gathered exch
// [ranks, rows, k, 2].
GB_EXPORT int gb_inkling2_vocab_topk_merge(const void* exch, int ranks, int rows, int k, void* vals, void* idx, void* stream) {
    if (rows < 0 || k < 1 || k > kMaxK || ranks < 1 || ranks > kMaxRanks || !exch || !vals || !idx) return (int)cudaErrorInvalidValue;
    if (rows == 0) return 0;
    gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kInk2), merge_kernel, dim3((unsigned)((rows + 127) / 128)), dim3(128), 0, gb_stream(stream),
                        static_cast<const float*>(exch), ranks, rows, k, static_cast<float*>(vals), static_cast<int*>(idx));
    return GB_CHECK_LAUNCH();
}

// ---- the split top-k: one shard, many blocks ---------------------------------------------------------------------------------------------
// The same selection as local + merge on one rank (the same total order, so the same pairs, bit for bit), without the one-block scan that
// takes 64 rounds over every column of a row: stage 1 gives each block of 2,048 columns its own sorted best k (64 rounds over what a block
// holds, in registers), stage 2 takes a row's best k of those candidates (one block a row, the candidates in registers). The order is
// total (a larger value first, the lower index among equals, NaN as -inf), so any exact selection returns the same list.
namespace {

constexpr int kSplitThreads = 256;
constexpr int kSplitPer = 8;
constexpr int kSplitCols = kSplitThreads * kSplitPer;
constexpr int kMergeThreads = 1024;
constexpr int kMergePer = 8;
constexpr int kMergeMax = kMergeThreads * kMergePer;
constexpr int kNone = 0x7fffffff;

// The block's best (value, index) under the order, in every thread: shuffles inside a warp, one sync, then every warp reduces the
// per-warp bests itself. `sv`/`si` are the round's buffers (two rounds alternate, so one sync a round is enough).
template <int THREADS>
__device__ __forceinline__ void block_best(float& bv, int& bi, float* sv, int* si) {
    constexpr int WARPS = THREADS / 32;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (better(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if (lane == 0) {
        sv[warp] = bv;
        si[warp] = bi;
    }
    __syncthreads();
    bv = lane < WARPS ? sv[lane] : __int_as_float(0xff800000);
    bi = lane < WARPS ? si[lane] : kNone;
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (better(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    }
}

// Grid (blocks of 2,048 columns, rows): the block's best k, sorted, as (value, index as f32) pairs at part[row][block][k][2]; -inf / -1 past
// the block's candidates.
__global__ void __launch_bounds__(kSplitThreads) split_local_kernel(const float* __restrict__ logits, int ld, int lim, int k,
                                                                    float* __restrict__ part) {
    gbp_pdl::pdl_wait();     // PDL: nothing is read or written before the predecessor has completed
    gbp_pdl::pdl_trigger();
    __shared__ float sv[2][kSplitThreads / 32];
    __shared__ int si[2][kSplitThreads / 32];
    const int blk = blockIdx.x, row = blockIdx.y, nblk = gridDim.x;
    const float ninf = __int_as_float(0xff800000);
    const float* l = logits + (size_t)row * ld;
    float ev[kSplitPer];
    int ei[kSplitPer];
#pragma unroll
    for (int j = 0; j < kSplitPer; ++j) {
        const int c = blk * kSplitCols + j * kSplitThreads + threadIdx.x;
        ev[j] = c < lim ? clean(l[c]) : ninf;
        ei[j] = c < lim ? c : kNone;
    }
    float pv = __int_as_float(0x7f800000);   // previous pick: +inf, index -1 (everything is after it)
    int pi = -1;
    float* outp = part + (((size_t)row * nblk + blk) * k) * 2;
    for (int r = 0; r < k; ++r) {
        float bv = ninf;
        int bi = kNone;
#pragma unroll
        for (int j = 0; j < kSplitPer; ++j)
            if (ei[j] != kNone && better(pv, pi, ev[j], ei[j]) && better(ev[j], ei[j], bv, bi)) {
                bv = ev[j];
                bi = ei[j];
            }
        block_best<kSplitThreads>(bv, bi, sv[r & 1], si[r & 1]);
        pv = bv;
        pi = bi;
        if (threadIdx.x == 0) {
            outp[2 * r] = pi == kNone ? ninf : pv;
            outp[2 * r + 1] = pi == kNone ? -1.0f : (float)pi;
        }
    }
}

// Grid (rows): the row's best k of its `cand` candidates (the blocks' lists, in any order), sorted: vals [rows, k], idx [rows, k].
__global__ void __launch_bounds__(kMergeThreads) split_merge_kernel(const float* __restrict__ part, int cand, int k, float* __restrict__ vals,
                                                                    int* __restrict__ idx) {
    gbp_pdl::pdl_wait();     // PDL: nothing is read or written before the predecessor has completed
    gbp_pdl::pdl_trigger();
    __shared__ float sv[2][kMergeThreads / 32];
    __shared__ int si[2][kMergeThreads / 32];
    const int row = blockIdx.x;
    const float ninf = __int_as_float(0xff800000);
    const float* p = part + (size_t)row * cand * 2;
    float ev[kMergePer];
    int ei[kMergePer];
#pragma unroll
    for (int j = 0; j < kMergePer; ++j) {
        const int i = j * kMergeThreads + threadIdx.x;
        const bool in = i < cand;
        const float f = in ? p[2 * i + 1] : -1.0f;
        ev[j] = in ? clean(p[2 * i]) : ninf;
        ei[j] = f < 0.f ? kNone : (int)f;
    }
    float pv = __int_as_float(0x7f800000);
    int pi = -1;
    for (int r = 0; r < k; ++r) {
        float bv = ninf;
        int bi = kNone;
#pragma unroll
        for (int j = 0; j < kMergePer; ++j)
            if (ei[j] != kNone && better(pv, pi, ev[j], ei[j]) && better(ev[j], ei[j], bv, bi)) {
                bv = ev[j];
                bi = ei[j];
            }
        block_best<kMergeThreads>(bv, bi, sv[r & 1], si[r & 1]);
        pv = bv;
        pi = bi;
        if (threadIdx.x == 0) {
            vals[(size_t)row * k + r] = pi == kNone ? ninf : pv;
            idx[(size_t)row * k + r] = pi == kNone ? -1 : pi;
        }
    }
}

}  // namespace

// The global best k a row of logits [rows, ld] f32 (columns >= min(n, valid) ignored; global index = column) into vals [rows, k] f32 and idx
// [rows, k] i32 (best first; -1 / -inf past the candidates): the bits of gb_inkling2_vocab_topk_local on one rank followed by
// gb_inkling2_vocab_topk_merge. `part` holds rows * blocks * k pairs of f32, blocks = ceil(min(n, valid) / 2048) (at most 8192 / k).
GB_EXPORT int gb_inkling2_vocab_topk_split(const void* logits, int ld, int n, int valid, int k, int rows, void* part, void* vals, void* idx,
                                           void* stream) {
    if (rows < 0 || n <= 0 || ld < n || valid <= 0 || k < 1 || k > kMaxK || !logits || !part || !vals || !idx) return (int)cudaErrorInvalidValue;
    if (rows == 0) return 0;
    const int lim = n < valid ? n : valid;
    const int nblk = (lim + kSplitCols - 1) / kSplitCols;
    if (nblk * k > kMergeMax || rows > 65535) return (int)cudaErrorInvalidValue;
    cudaStream_t st = gb_stream(stream);
    const int rc = gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kInk2), split_local_kernel, dim3((unsigned)nblk, (unsigned)rows), dim3(kSplitThreads), 0,
                                       st, static_cast<const float*>(logits), ld, lim, k, static_cast<float*>(part));
    if (rc != 0) return rc;   // the launch's own code: a refused capture must stay a capture refusal
    gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kInk2), split_merge_kernel, dim3((unsigned)rows), dim3(kMergeThreads), 0, st,
                        static_cast<const float*>(part), nblk * k, k, static_cast<float*>(vals), static_cast<int*>(idx));
    return GB_CHECK_LAUNCH();
}

// ---- the logit epilogue of an EXL3 unembed -------------------------------------------------------------------------------------------------
// The Mini's unembed is a dense EXL3 linear that stores raw fp32 logits z (the numerics notes U6: z = fp32(h . U^T)); this finishes them in place:
// cap * tanh(z / cap) where the global column col_base + c is below `valid`, -inf from there on (the padding columns). It is the
// expression of the bf16 linear's mode 3 (inkling2_linear.cu: `e.cap * tanhf(v / e.cap)`), compiled with the same flags, so the same z gives
// the same bits.
namespace {

__global__ void __launch_bounds__(256) epilogue_kernel(float* __restrict__ logits, int ld, int n, int rows, float cap, int col_base, int valid) {
    gbp_pdl::pdl_wait();     // PDL: nothing is read or written before the predecessor has completed
    gbp_pdl::pdl_trigger();
    const int col = blockIdx.x * 256 + threadIdx.x, row = blockIdx.y;
    if (col >= n || row >= rows) return;
    float* p = logits + (size_t)row * ld + col;
    const float ninf = __int_as_float(0xff800000);
    *p = col_base + col < valid ? cap * tanhf(*p / cap) : ninf;
}

}  // namespace

// logits [rows, ld] f32, n columns a row, finished in place (see above). rows <= 65,535.
GB_EXPORT int gb_inkling2_logit_epilogue(void* logits, int ld, int n, int rows, float cap, int col_base, int valid, void* stream) {
    if (rows < 0 || rows > 65535 || n <= 0 || ld < n || col_base < 0 || !(cap > 0.f) || !logits) return (int)cudaErrorInvalidValue;
    if (rows == 0) return 0;
    gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kInk2), epilogue_kernel, dim3((unsigned)((n + 255) / 256), (unsigned)rows), dim3(256), 0,
                        gb_stream(stream), static_cast<float*>(logits), ld, n, rows, cap, col_base, valid);
    return GB_CHECK_LAUNCH();
}
