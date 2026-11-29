// gb-nvcc: --fmad=false
// The attention of one Inkling 2 rank, at the Small's shape (one tensor-parallel rank: 12 query heads over 2 KV heads, GQA 6,
// the port spec 3.4-3.11 in the lab notes) and at the Mini's (24 over 8, GQA 3; the same equations at TP1): head dim 128, no RoPE, a
// learned relative-distance bias, an input-conditioned sink and a per-element sigmoid output gate. Every kernel is a template on the
// shape <KV, GR> (KV kv heads, GR query heads each); the shapes launched are <2, 6> and <8, 3> (Args::nkv and Args::grp choose).
// Local (sliding) layers keep a bf16 ring per slot; the global layers keep int8 pages (inkling2_kv8_mini.cuh: a power-of-two scale per
// (token, kv head)). The Rust side is crates/cuda/src/inkling2_attn.rs, the CPU reference inkling2_attn_ref.rs.
//
//   gb_i2_plan       one CTA: the rows' segments (a segment is the rows of one slot, contiguous in the call at consecutive positions),
//                    the row blocks (up to RB consecutive rows of one segment) and each row's offset into the chunk partials.
//   gb_i2_prologue   one CTA a row: the K/V short convolution (static 4 taps on local layers, the input-conditioned taps on global ones)
//                    over the slot's conv state and the segment's earlier rows; k l2 clip; value norm without gamma; q and r l2 clips
//                    with their learned scales; log scaling of q and r by absolute position (global); the row's bf16 relative-bias
//                    table; the raw K/V record of the row; and on global layers the int8 KV write into the row's page.
//   gb_i2_attn       one CTA per (row block, kv head[, chunk]): tensor-core flash attention (bf16 m16n8k16, fp32 accumulate).
//   gb_i2_merge      (launched by gb_i2_attn in partial mode) one CTA per (row, query head): folds the row's chunk partials and
//                    applies the epilogue.
//   gb_i2_ring_write local layers, after attention: the segment's last rows' k/v into the slot's ring (position mod ring rows).
//   gb_i2_conv_commit after acceptance: the slot's conv state becomes the raw inputs of the 3 positions before its next row.
//
// THE PROLOGUE's sums (all fp32, every rounding explicit): q and k/v norms are a warp's butterfly over 32 lanes of 4 consecutive
// dimensions each (lane partials in dimension order); r's norm is sequential over its 16 dimensions; the conv is fused multiply-adds
// in tap order (static: oldest tap first; dynamic: newest first, tap = static_w + dyn rounded to fp32) then (acc + x_t) * fp32(5^-1/2)
// (fp32(9^-1/2) dynamic); a bias entry is 16 fused multiply-adds over j in order. tau is evaluated in f64 and rounded to fp32.
// The bias table of a row at position p is stored by key: entry j (0..1023) holds bf16(r . rel_proj[:, (p - j) mod 1024]), the bias of
// the one key in [p - 1023, p] congruent to j, so a 64-key tile reads 64 consecutive entries.
//
// THE ARITHMETIC OF A ROW (the determinism contract: every launch reproduces it bit for bit):
//   * Keys are cut into absolute chunks of CK keys (CK = 512 on global layers, 256 on local layers: chunk c is [c CK, c CK + CK)),
//     and a chunk into absolute 64-key tiles. A row at position p sees keys [lo, p] (lo = 0 global, max(0, p - 1023) local).
//   * Chunk state: an online softmax over the chunk's tiles in ascending order, starting empty (m = -inf, l = 0, o = 0). Per tile:
//     S = q.K^T by mma (q and K are exact bf16 values; 8 k-steps of 16 dimensions in order), t = (S * 128^-1/2 + bias) * log2(e) with
//     bias = the bf16 table entry when p - key < 1024 else 0, masked keys excluded by absolute index; m' = max(m, tile max);
//     a = 1 if m' == m else exp2(m - m'); p = exp2(t - m'); l = l a + (the thread's 16 p, in key order); o = o a, then
//     o += bf16(P).V by mma (4 k-steps of 16 keys in order). At the chunk's end l is summed over the row's 4 lanes ((x0 + x1) + (x2 + x3)).
//   * The row's state is the LEFT FOLD of its chunk states in ascending chunk order (fold(): the empty state is an exact identity on
//     either side), and out = bf16(o / l * sigmoid(gate) * sigmoid(lse - sink)), lse = (m + log2 l) ln 2.
//   Nothing in it depends on the call: not on the other rows (a tile that is fully masked for a row is an exact no-op for it: a = 1,
//   p = 0), not on which rows share a CTA or an m16 tile (one mma output element depends on its own A row and B column), not on the
//   row block size, not on decode vs prefill, and not on the mode: fold mode folds the chunks inside the CTA, partial mode writes one
//   partial per (row, chunk) and the merge folds them in the same order with the same function. Compiled with --fmad=false and every
//   rounding written out (__fmul_rn/__fadd_rn/__fmaf_rn). The interior-tile fast paths (no mask, no bias) perform the same operations
//   on the same values as the general path.
//   Local rows read keys before their segment's first position from the ring and the segment's own keys from the step's k/v rows (the
//   same bf16 values); global rows read every key from the int8 pages (dequantised exactly into bf16 tiles), the call's own rows
//   included, so a key is the same bytes whichever step wrote it.
//
// THE LAUNCH GEOMETRY and why no arithmetic depends on it. A launch shape is a choice of which thread computes which output element; the
// arithmetic of an element is the contract above (and the prologue's order below) and is a function of that element's operands only.
//   * prologue: one CTA serves 12 query heads and KV / (NQ / 12) kv heads: the Small's CTA unchanged (512 threads), the Mini's two a row
//     (blockIdx.y; 640 threads each). The Small's single-CTA map at 24 + 16 warps would be 1,280 threads, over the 1,024 limit. A
//     query head's norm is one warp's butterfly, r's norm one lane's sequential sum, a kv head's conv and norm one warp, a bias entry 16
//     fused multiply-adds: the same operations on the same values wherever they run.
//   * attention core: a CTA is (a block of RB rows of one segment, one kv head[, one chunk]); its m16 tiles hold (row, query head) pairs
//     row-major: NW = RB * GR / 16 warps (RB 8 / 16 at GR 6, RB 16 / 32 at GR 3: whole m16 tiles). One mma output element depends on
//     its own A row and B column and the k-order of the 16-wide steps, never on its neighbours in the tile, so a row's three (GR = 3)
//     query heads may sit in two warps and the result is the same as at GR = 6.
//   * log scaling: tau = 1 + alpha ln(max((p + 1) / n_floor, 1)) in f64 rounded to fp32; n_floor and alpha come from the config through
//     Args (Small 128,000, Mini 8,192; the port spec 3.7, tau is exactly 1 below n_floor).
// The oracle's engine emulation (the Python reference oracle `Emulation.attn_bf16_p` / `attention_core_tiled`) models the chunks (512 keys
// global, 256 local) of 64-key tiles, the online softmax per chunk with bf16 P, the left fold of the chunk states and the epilogue:
// exactly the structure fixed above and nothing of the launch geometry, so the Mini keeps the Small's tile and chunk sizes and the
// emulation's knobs (tile 64, chunks 512 / 256) are the Mini's too.
#include <stddef.h>
#include <stdint.h>

#include "common.cuh"
#include "pdl.cuh"
#include "inkling2_kv8_mini.cuh"

namespace {

constexpr int D = 128, DR = 16, REL = 1024, WIN = 1024, PAGE = 256, TILE = 64;
constexpr int CK_GLOBAL = 512, CK_LOCAL = 256;
constexpr float SCALE = 0.08838834764831845f;  // 128^-1/2
constexpr float LOG2E = 1.4426950408889634f;
constexpr float LN2 = 0.6931471805599453f;
constexpr float QK_CLIP = 22.627416997969522f;  // sqrt(512)
constexpr float REL_CLIP = 8.0f;
constexpr float EPS = 1e-6f;
constexpr float CONV5 = 0.4472135954999579f;  // fp32(5^-1/2)
constexpr float CONV9 = 0.3333333333333333f;  // fp32(9^-1/2)
constexpr int PLAN_HDR = 4;

// Every pointer and size of one layer's step, mirrored by `Args` in crates/cuda/src/inkling2_attn.rs (#[repr(C)], same order).
// Sizes in the comments below are the Small's; at the Mini NQ = 24 and NKV = 8 scale them (Args::nkv, Args::grp, the shape).
struct Args {
    int rows;
    int global;
    int fold;
    int chunk_bound;  // partial mode: the grid's chunk dimension (global: absolute chunks; local: chunks from the block's first)
    int nkv;          // kv heads of the shape (2 or 8)
    int grp;          // query heads per kv head (6 or 3)
    const int* slot;
    const int* pos;
    int* plan;
    const __nv_bfloat16* q;
    const __nv_bfloat16* r;
    const __nv_bfloat16* gate;
    const __nv_bfloat16* sink;
    const __nv_bfloat16* k_raw;
    const __nv_bfloat16* v_raw;
    const __nv_bfloat16* dyn_k;
    const __nv_bfloat16* dyn_v;
    int ld_q, ld_r, ld_gate, ld_sink, ld_k, ld_v, ld_dk, ld_dv;
    const __nv_bfloat16* q_scale;   // [12][128]
    const __nv_bfloat16* r_scale;   // [12][16]
    const __nv_bfloat16* rel_proj;  // [16][1024]
    const __nv_bfloat16* k_w;       // local [256][4] (tap 3 = current token); global static_w [4][256] (row = lag)
    const __nv_bfloat16* v_w;
    __nv_bfloat16* conv;  // [slot][3 taps, oldest first][512] (K 256 | V 256), slot stride conv_ld elements
    int conv_ld;
    int ring_rows;
    __nv_bfloat16* ring;  // [slot][ring_rows][512]
    uint8_t* kc;          // int8 pages (nemotron_kv8.cuh), K and V
    uint8_t* vc;
    const int* table;
    int max_blocks;
    int part_cap;
    __nv_bfloat16* q_hat;   // [rows][12][128]
    __nv_bfloat16* bias;    // [rows][12][1024], by key mod 1024
    __nv_bfloat16* kv_hat;  // [rows][512]
    __nv_bfloat16* rec;     // [rows][512] raw K | V
    float2* part_ml;        // [part_cap][12]
    float* part_o;          // [part_cap][12][128]
    __nv_bfloat16* out;     // [rows][ld_out], 12 x 128 used
    int ld_out;
    const int* keep;  // conv commit: rows kept, at each segment's first row (null: the whole segment)
    double log_floor;  // log scaling: n_floor (Small 128000, Mini 8192)
    double log_alpha;  // log scaling: alpha (0.1)
};

// The layout the Rust `Args` has (`args_layout_matches_the_kernel_struct` pins the same table): a field added on one side only breaks a build.
static_assert(offsetof(Args, rows) == 0, "Args::rows");
static_assert(offsetof(Args, global) == 4, "Args::global");
static_assert(offsetof(Args, fold) == 8, "Args::fold");
static_assert(offsetof(Args, chunk_bound) == 12, "Args::chunk_bound");
static_assert(offsetof(Args, nkv) == 16, "Args::nkv");
static_assert(offsetof(Args, grp) == 20, "Args::grp");
static_assert(offsetof(Args, slot) == 24, "Args::slot");
static_assert(offsetof(Args, pos) == 32, "Args::pos");
static_assert(offsetof(Args, plan) == 40, "Args::plan");
static_assert(offsetof(Args, q) == 48, "Args::q");
static_assert(offsetof(Args, r) == 56, "Args::r");
static_assert(offsetof(Args, gate) == 64, "Args::gate");
static_assert(offsetof(Args, sink) == 72, "Args::sink");
static_assert(offsetof(Args, k_raw) == 80, "Args::k_raw");
static_assert(offsetof(Args, v_raw) == 88, "Args::v_raw");
static_assert(offsetof(Args, dyn_k) == 96, "Args::dyn_k");
static_assert(offsetof(Args, dyn_v) == 104, "Args::dyn_v");
static_assert(offsetof(Args, ld_q) == 112, "Args::ld_q");
static_assert(offsetof(Args, ld_r) == 116, "Args::ld_r");
static_assert(offsetof(Args, ld_gate) == 120, "Args::ld_gate");
static_assert(offsetof(Args, ld_sink) == 124, "Args::ld_sink");
static_assert(offsetof(Args, ld_k) == 128, "Args::ld_k");
static_assert(offsetof(Args, ld_v) == 132, "Args::ld_v");
static_assert(offsetof(Args, ld_dk) == 136, "Args::ld_dk");
static_assert(offsetof(Args, ld_dv) == 140, "Args::ld_dv");
static_assert(offsetof(Args, q_scale) == 144, "Args::q_scale");
static_assert(offsetof(Args, r_scale) == 152, "Args::r_scale");
static_assert(offsetof(Args, rel_proj) == 160, "Args::rel_proj");
static_assert(offsetof(Args, k_w) == 168, "Args::k_w");
static_assert(offsetof(Args, v_w) == 176, "Args::v_w");
static_assert(offsetof(Args, conv) == 184, "Args::conv");
static_assert(offsetof(Args, conv_ld) == 192, "Args::conv_ld");
static_assert(offsetof(Args, ring_rows) == 196, "Args::ring_rows");
static_assert(offsetof(Args, ring) == 200, "Args::ring");
static_assert(offsetof(Args, kc) == 208, "Args::kc");
static_assert(offsetof(Args, vc) == 216, "Args::vc");
static_assert(offsetof(Args, table) == 224, "Args::table");
static_assert(offsetof(Args, max_blocks) == 232, "Args::max_blocks");
static_assert(offsetof(Args, part_cap) == 236, "Args::part_cap");
static_assert(offsetof(Args, q_hat) == 240, "Args::q_hat");
static_assert(offsetof(Args, bias) == 248, "Args::bias");
static_assert(offsetof(Args, kv_hat) == 256, "Args::kv_hat");
static_assert(offsetof(Args, rec) == 264, "Args::rec");
static_assert(offsetof(Args, part_ml) == 272, "Args::part_ml");
static_assert(offsetof(Args, part_o) == 280, "Args::part_o");
static_assert(offsetof(Args, out) == 288, "Args::out");
static_assert(offsetof(Args, ld_out) == 296, "Args::ld_out");
static_assert(offsetof(Args, keep) == 304, "Args::keep");
static_assert(offsetof(Args, log_floor) == 312, "Args::log_floor");
static_assert(offsetof(Args, log_alpha) == 320, "Args::log_alpha");
static_assert(sizeof(Args) == 328, "sizeof(Args)");

__device__ __forceinline__ float neg_inf() { return __int_as_float(0xff800000); }
__device__ __forceinline__ float bf(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ __nv_bfloat16 tobf(float x) { return __float2bfloat16_rn(x); }
__device__ __forceinline__ float rbf(float x) { return bf(tobf(x)); }
__device__ __forceinline__ float ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ int seg0_of(const Args& a, int r) { return a.plan[PLAN_HDR + r]; }
__device__ __forceinline__ int seglen_at(const Args& a, int r0) { return a.plan[PLAN_HDR + a.rows + r0]; }
__device__ __forceinline__ int poff_of(const Args& a, int r, bool glb) { return a.plan[PLAN_HDR + (glb ? 3 : 2) * a.rows + r]; }
__device__ __forceinline__ int2 block_of(const Args& a, int b) {
    return reinterpret_cast<const int2*>(a.plan + PLAN_HDR + 4 * a.rows)[b];
}
__device__ __forceinline__ int row_lo(int p, bool glb) { return glb ? 0 : max(0, p - (WIN - 1)); }

// The sum over a warp in the butterfly order (each pair's sum is commutative, so every lane ends with the same bits).
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// The left fold of two softmax states (m in the exp2 domain): the empty state (m = -inf) is an exact identity on either side.
__device__ __forceinline__ void fold(float& M, float& L, float& O, float m, float l, float o) {
    if (m == neg_inf()) return;
    if (M == neg_inf()) {
        M = m;
        L = l;
        O = o;
        return;
    }
    const float mn = fmaxf(M, m);
    const float sa = (M == mn) ? 1.f : ex2(__fsub_rn(M, mn));
    const float sb = (m == mn) ? 1.f : ex2(__fsub_rn(m, mn));
    L = __fadd_rn(__fmul_rn(L, sa), __fmul_rn(l, sb));
    O = __fadd_rn(__fmul_rn(O, sa), __fmul_rn(o, sb));
    M = mn;
}

// out = o / l * sigmoid(gate) * sigmoid(lse - sink), lse = (m + log2 l) ln 2: one element, the same code in both kernels.
__device__ __forceinline__ float epilogue(float o, float m, float l, float gate, float sink) {
    const float lse = __fmul_rn(__fadd_rn(m, log2f(l)), LN2);
    const float sg = __frcp_rn(__fadd_rn(1.f, expf(-gate)));
    const float ss = __frcp_rn(__fadd_rn(1.f, expf(__fsub_rn(sink, lse))));
    return __fmul_rn(__fmul_rn(__fdiv_rn(o, l), sg), ss);
}

// ------------------------------------------------------------------------------------------------------------------------- plan

// Inclusive scan over the block (op = sum or max), one value a thread; `sh` holds 32 ints. All values are non-negative.
template <bool MAX>
__device__ int block_scan(int v, int* sh) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int u = __shfl_up_sync(0xffffffffu, v, o);
        if (lane >= o) v = MAX ? max(v, u) : v + u;
    }
    if (lane == 31) sh[warp] = v;
    __syncthreads();
    if (warp == 0) {
        int w = lane < nw ? sh[lane] : 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int u = __shfl_up_sync(0xffffffffu, w, o);
            if (lane >= o) w = MAX ? max(w, u) : w + u;
        }
        sh[lane] = w;
    }
    __syncthreads();
    if (warp > 0) v = MAX ? max(v, sh[warp - 1]) : v + sh[warp - 1];
    __syncthreads();
    return v;
}

constexpr int PLAN_THREADS = 1024, PLAN_ITEMS = 8;  // up to 8,192 rows a call

// plan: [0] row blocks, [1] local partials, [2] global partials, [3] rb; then seg0[rows], seglen[rows] (at segment starts),
// poff_local[rows], poff_global[rows], blocks[rows] (first row, rows) pairs.
__global__ void __launch_bounds__(PLAN_THREADS) plan_kernel(const int* __restrict__ slot, const int* __restrict__ pos, int rows, int rb,
                                                            int* __restrict__ plan) {
    gbp_pdl::pdl_wait();     // PDL: nothing is read or written before the predecessor has completed
    gbp_pdl::pdl_trigger();
    __shared__ int sh[32];
    __shared__ int last[PLAN_THREADS];
    const int t = threadIdx.x, r0 = t * PLAN_ITEMS;
    int* seg0 = plan + PLAN_HDR;
    int* seglen = seg0 + rows;
    int* poff_l = seg0 + 2 * rows;
    int* poff_g = seg0 + 3 * rows;
    int2* blocks = reinterpret_cast<int2*>(seg0 + 4 * rows);
    // segment starts, as a max-scan of the start rows
    int run = 0;
    int loc[PLAN_ITEMS];
#pragma unroll
    for (int i = 0; i < PLAN_ITEMS; ++i) {
        const int r = r0 + i;
        int v = 0;
        if (r < rows) v = (r == 0 || slot[r - 1] != slot[r] || pos[r - 1] + 1 != pos[r]) ? r : 0;
        run = max(run, v);
        loc[i] = run;
    }
    last[t] = block_scan<true>(run, sh);  // inclusive over threads: the latest start up to this thread's last row
    __syncthreads();
    const int before = t > 0 ? last[t - 1] : 0;
#pragma unroll
    for (int i = 0; i < PLAN_ITEMS; ++i) {
        const int r = r0 + i;
        if (r < rows) seg0[r] = max(before, loc[i]);
    }
    __syncthreads();
    // segment lengths at the starts; block starts every rb rows of a segment; chunk counts
    int nb = 0, nl = 0, ng = 0;
    int cb[PLAN_ITEMS], cl[PLAN_ITEMS], cg[PLAN_ITEMS];
#pragma unroll
    for (int i = 0; i < PLAN_ITEMS; ++i) {
        const int r = r0 + i;
        cb[i] = cl[i] = cg[i] = 0;
        if (r < rows) {
            const int s0 = seg0[r];
            if (r == rows - 1 || seg0[r + 1] != s0) seglen[s0] = r - s0 + 1;
            cb[i] = ((r - s0) % rb) == 0;
            const int p = pos[r];
            cl[i] = p / CK_LOCAL - row_lo(p, false) / CK_LOCAL + 1;
            cg[i] = p / CK_GLOBAL + 1;
        }
        nb += cb[i];
        nl += cl[i];
        ng += cg[i];
    }
    const int eb = block_scan<false>(nb, sh) - nb;
    const int el = block_scan<false>(nl, sh) - nl;
    const int eg = block_scan<false>(ng, sh) - ng;
    int ib = eb, il = el, ig = eg;
#pragma unroll
    for (int i = 0; i < PLAN_ITEMS; ++i) {
        const int r = r0 + i;
        if (r < rows) {
            poff_l[r] = il;
            poff_g[r] = ig;
            if (cb[i]) {
                const int s0 = seg0[r];
                int n = 1;
                while (n < rb && r + n < rows && seg0[r + n] == s0) ++n;
                blocks[ib] = make_int2(r, n);
            }
        }
        ib += cb[i];
        il += cl[i];
        ig += cg[i];
    }
    if (t == (int)blockDim.x - 1) {
        plan[0] = ib;
        plan[1] = il;
        plan[2] = ig;
        plan[3] = rb;
    }
}

// ------------------------------------------------------------------------------------------------------------------------- prologue

constexpr int PRO_Q = 12;  // query heads a prologue CTA serves (and the bias tables of its heads)

template <int KV, int GR>
struct Pro {
    static constexpr int NQ = KV * GR;
    static constexpr int PARTS = NQ / PRO_Q;             // CTAs a row (blockIdx.y)
    static constexpr int KVC = KV / PARTS;               // kv heads a CTA
    static constexpr int WARPS = PRO_Q + 2 * KVC;        // a warp a query head, a warp a K or V head
    static constexpr int THREADS = WARPS * 32;           // Small 512, Mini 640
    static constexpr int BU = (REL + THREADS - 1) / THREADS;  // bias entries a thread: Small 2 (exactly), Mini up to 2
    static_assert(NQ % PRO_Q == 0 && KV % PARTS == 0 && THREADS <= 1024, "a prologue CTA is at most 1,024 threads");
    // The Mini's relative-bias tables take most of the prologue's time (2 CTAs a row make 24 x 1,024 entries): its own kernel (`bias_kernel`,
    // many CTAs) makes them, the entry's arithmetic unchanged. The Small's prologue keeps making them itself.
    static constexpr bool SPLIT = KV == 8;
    static constexpr int NB = SPLIT ? 0 : BU;
};

// The raw conv input at position `q` of row r's slot (channel ch of 2 KV D: K then V): an earlier row of the segment, the slot's conv
// state for the 3 positions before the segment, or 0 before the sequence.
template <int KV>
__device__ __forceinline__ float conv_in(const Args& a, int q, int p0, int s0row, int s, int ch) {
    if (q < 0) return 0.f;
    if (q >= p0) {
        const int rr = s0row + (q - p0);
        return ch < KV * D ? bf(a.k_raw[(size_t)rr * a.ld_k + ch]) : bf(a.v_raw[(size_t)rr * a.ld_v + ch - KV * D]);
    }
    const int tap = q - p0 + 3;  // 0..2, oldest first
    return bf(a.conv[(size_t)s * a.conv_ld + tap * 2 * KV * D + ch]);
}

// One CTA a (row, part), Pro<KV, GR>::WARPS warps: warps 0..11 the part's 12 query heads (and warp 11's first lanes r), the next 2 KVC
// warps K head 0..KVC-1 then V head 0..KVC-1 of the part; then all threads the bias table entries of the part's 12 heads. Every input is
// loaded before anything is stored (no store can alias a later load), so the loads of a decode row overlap.
template <int KV, int GR, bool GLB>
__global__ void __launch_bounds__(Pro<KV, GR>::THREADS) prologue_kernel(Args a) {
    gbp_pdl::pdl_wait();     // PDL: nothing is read or written before the predecessor has completed
    gbp_pdl::pdl_trigger();
    using P = Pro<KV, GR>;
    constexpr int NQ = P::NQ, KVC = P::KVC, THREADS = P::THREADS, BU = P::BU, KD = KV * D, KVROW = 2 * KV * D;
    __shared__ float rhat[PRO_Q][DR];
    const int r = blockIdx.x, part = blockIdx.y, tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const int p = a.pos[r], s = a.slot[r];
    const int s0row = seg0_of(a, r), p0 = a.pos[s0row];
    float tau = 1.f;
    // tau in f64 (fp64 is slow on this part: one lane a warp, broadcast)
    if (GLB && w < PRO_Q) {
        if (lane == 0) tau = (float)(1.0 + a.log_alpha * log(fmax(((double)p + 1.0) / a.log_floor, 1.0)));
        tau = __shfl_sync(0xffffffffu, tau, 0);
    }

    // ---- loads
    float rp[P::NB > 0 ? P::NB : 1][DR];  // rel_proj columns of this thread's bias entries
#pragma unroll
    for (int u = 0; u < P::NB; ++u) {
        const int j = tid + u * THREADS;
        const int dl = (p - j) & (REL - 1);
        if (j < REL) {
#pragma unroll
            for (int jj = 0; jj < DR; ++jj) rp[u][jj] = bf(a.rel_proj[jj * REL + dl]);
        }
    }
    const int d0 = 4 * lane;
    float x[4], sc[4];  // q head w (warps 0..11)
    float rx[DR], rs[DR];  // r head lane (warp 11, lanes 0..11)
    float hx[4][4], wt[4][4], dyn[4];  // k/v (warps 12..): raw inputs `back` positions before this row, taps, dynamic taps
    const bool qw = w < PRO_Q, rw = !P::SPLIT && w == PRO_Q - 1 && lane < PRO_Q, kvw = w >= PRO_Q;
    const int qh = part * PRO_Q + w;  // the query head of a query warp
    if (qw) {
        const uint2 qv = *reinterpret_cast<const uint2*>(a.q + (size_t)r * a.ld_q + qh * D + d0);
        const uint2 sv = *reinterpret_cast<const uint2*>(a.q_scale + qh * D + d0);
        const __nv_bfloat16* qh_ = reinterpret_cast<const __nv_bfloat16*>(&qv);
        const __nv_bfloat16* sh = reinterpret_cast<const __nv_bfloat16*>(&sv);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            x[i] = bf(qh_[i]);
            sc[i] = bf(sh[i]);
        }
    }
    const int rhd = part * PRO_Q + lane;  // the query head of a lane of the r warp
    if (rw) {
#pragma unroll
        for (int j = 0; j < DR; ++j) {
            rx[j] = bf(a.r[(size_t)r * a.ld_r + rhd * DR + j]);
            rs[j] = bf(a.r_scale[rhd * DR + j]);
        }
    }
    const int kvi = w - PRO_Q;
    const bool is_v = kvi >= KVC;
    const int head = part * KVC + (kvi % KVC), ch0 = (is_v ? KD : 0) + head * D + d0, c0 = head * D + d0;
    if (kvw) {
        const __nv_bfloat16* wsrc = is_v ? a.v_w : a.k_w;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int b = 0; b < 4; ++b) hx[b][i] = conv_in<KV>(a, p - b, p0, s0row, s, ch0 + i);
#pragma unroll
            for (int k = 0; k < 4; ++k) wt[k][i] = GLB ? bf(wsrc[k * KD + c0 + i]) : bf(wsrc[(c0 + i) * 4 + k]);
        }
        if (GLB) {
            const __nv_bfloat16* dr = is_v ? a.dyn_v + (size_t)r * a.ld_dv : a.dyn_k + (size_t)r * a.ld_dk;
#pragma unroll
            for (int l = 0; l < 4; ++l) dyn[l] = bf(dr[head * 4 + l]);
        }
    }

    // ---- q: lane holds dimensions 4 lane .. 4 lane + 3 of head qh
    if (qw) {
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            x[i] = __fmul_rn(x[i], sc[i]);
            ss = __fadd_rn(ss, __fmul_rn(x[i], x[i]));
        }
        ss = warp_sum(ss);
        const float f = fminf(__fdiv_rn(QK_CLIP, __fadd_rn(__fsqrt_rn(ss), EPS)), 1.f);
        __nv_bfloat16 o[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float v = rbf(__fmul_rn(x[i], f));
            if (GLB) v = rbf(__fmul_rn(v, tau));
            o[i] = tobf(v);
        }
        *reinterpret_cast<uint2*>(a.q_hat + ((size_t)r * NQ + qh) * D + d0) = *reinterpret_cast<const uint2*>(o);
    }
    // ---- r: one head a lane, 16 dimensions in order
    if (rw) {
        float ss = 0.f;
#pragma unroll
        for (int j = 0; j < DR; ++j) {
            rx[j] = __fmul_rn(rx[j], rs[j]);
            ss = __fadd_rn(ss, __fmul_rn(rx[j], rx[j]));
        }
        const float f = fminf(__fdiv_rn(REL_CLIP, __fadd_rn(__fsqrt_rn(ss), EPS)), 1.f);
#pragma unroll
        for (int j = 0; j < DR; ++j) {
            float v = rbf(__fmul_rn(rx[j], f));
            if (GLB) v = rbf(__fmul_rn(v, tau));
            rhat[lane][j] = v;
        }
    }
    // ---- k and v: lane holds channels 4 lane .. +3 of the head
    if (kvw) {
        float y[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float xt = hx[0][i];
            float acc = 0.f;
            if (GLB) {
                // y = (sum over lags l = 0..3, newest first, of (static_w[l][c] + dyn[l]) x_{t-l} + x_t) 9^-1/2
#pragma unroll
                for (int l = 0; l < 4; ++l) acc = __fmaf_rn(__fadd_rn(wt[l][i], dyn[l]), hx[l][i], acc);
                y[i] = rbf(__fmul_rn(__fadd_rn(acc, xt), CONV9));
            } else {
                // y = (sum over taps k = 0..3, oldest first, of w[c][k] x_{t-3+k} + x_t) 5^-1/2
#pragma unroll
                for (int k = 0; k < 4; ++k) acc = __fmaf_rn(wt[k][i], hx[3 - k][i], acc);
                y[i] = rbf(__fmul_rn(__fadd_rn(acc, xt), CONV5));
            }
        }
        float ss = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) ss = __fadd_rn(ss, __fmul_rn(y[i], y[i]));
        ss = warp_sum(ss);
        float f;
        if (!is_v) {
            f = fminf(__fdiv_rn(QK_CLIP, __fadd_rn(__fsqrt_rn(ss), EPS)), 1.f);
        } else {
            f = __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(__fmul_rn(ss, 1.f / D), EPS)));
        }
        float o[4];
        __nv_bfloat16 ob[4], rb[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            o[i] = rbf(__fmul_rn(y[i], f));
            ob[i] = tobf(o[i]);
            rb[i] = tobf(hx[0][i]);
        }
        *reinterpret_cast<uint2*>(a.kv_hat + (size_t)r * KVROW + ch0) = *reinterpret_cast<const uint2*>(ob);
        *reinterpret_cast<uint2*>(a.rec + (size_t)r * KVROW + ch0) = *reinterpret_cast<const uint2*>(rb);
        if (GLB) {
            // int8 at the (token, kv head)'s power-of-two scale (inkling2_kv8_mini.cuh)
            using Pg = kv8m::Page<KV>;
            const float amax = warp_max(fmaxf(fmaxf(fabsf(o[0]), fabsf(o[1])), fmaxf(fabsf(o[2]), fabsf(o[3]))));
            const int e = kv8m::exponent_i8(amax);
            uint8_t* pg = (is_v ? a.vc : a.kc) + (size_t)a.table[s * a.max_blocks + p / PAGE] * Pg::PAGE_BYTES;
            const int t = p % PAGE;
            uint32_t packed = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) packed |= (uint32_t)kv8m::quant_i8(o[i], e) << (8 * i);
            *reinterpret_cast<uint32_t*>(pg + (size_t)t * KV * D + head * D + d0) = packed;
            if (lane == 0) pg[Pg::EXP_OFF + t * KV + head] = (uint8_t)(int8_t)e;
        }
    }
    __syncthreads();
    // ---- the relative-bias table by key: entry j holds the bias at distance (p - j) mod 1024, the sum over j' in order of
    // r_hat[h][j'] rel_proj[j'][distance] by fused multiply-adds; BU entries a thread, the part's 12 heads
    __nv_bfloat16* bt = a.bias + ((size_t)r * NQ + (size_t)part * PRO_Q) * REL;
#pragma unroll
    for (int u = 0; u < P::NB; ++u) {
        const int j = tid + u * THREADS;
        if (j < REL) {
#pragma unroll
            for (int h = 0; h < PRO_Q; ++h) {
                float acc = 0.f;
#pragma unroll
                for (int jj = 0; jj < DR; ++jj) acc = __fmaf_rn(rhat[h][jj], rp[u][jj], acc);
                bt[h * REL + j] = tobf(acc);
            }
        }
    }
}

// The Mini's relative-bias tables of a row (the second half of the prologue, split out): entry (h, j) of the row's table holds the bias at
// distance (p - j) mod 1024, the fused-multiply-add chain over j' = 0..15 of r_hat[h][j'] rel_proj[j'][distance], rounded to bf16, where
// r_hat is the head's r (times its scale) clipped to norm 8 (times tau on a global layer) and rounded to bf16 at each step, exactly as the
// prologue's r warp makes it. Grid (rows, NQ / BIAS_HEADS, REL / BIAS_THREADS): a CTA makes BIAS_HEADS heads of 256 keys.
constexpr int BIAS_HEADS = 6, BIAS_THREADS = 256;

template <int KV, int GR, bool GLB>
__global__ void __launch_bounds__(BIAS_THREADS) bias_kernel(Args a) {
    gbp_pdl::pdl_wait();     // PDL: nothing is read or written before the predecessor has completed
    gbp_pdl::pdl_trigger();
    constexpr int NQ = KV * GR;
    __shared__ float rhat[BIAS_HEADS][DR];
    const int r = blockIdx.x, h0 = blockIdx.y * BIAS_HEADS, tid = threadIdx.x;
    const int p = a.pos[r];
    if (tid < BIAS_HEADS) {
        float tau = 1.f;
        if (GLB) tau = (float)(1.0 + a.log_alpha * log(fmax(((double)p + 1.0) / a.log_floor, 1.0)));
        const int hd = h0 + tid;
        float rx[DR], rs[DR];
#pragma unroll
        for (int j = 0; j < DR; ++j) {
            rx[j] = bf(a.r[(size_t)r * a.ld_r + hd * DR + j]);
            rs[j] = bf(a.r_scale[hd * DR + j]);
        }
        float ss = 0.f;
#pragma unroll
        for (int j = 0; j < DR; ++j) {
            rx[j] = __fmul_rn(rx[j], rs[j]);
            ss = __fadd_rn(ss, __fmul_rn(rx[j], rx[j]));
        }
        const float f = fminf(__fdiv_rn(REL_CLIP, __fadd_rn(__fsqrt_rn(ss), EPS)), 1.f);
#pragma unroll
        for (int j = 0; j < DR; ++j) {
            float v = rbf(__fmul_rn(rx[j], f));
            if (GLB) v = rbf(__fmul_rn(v, tau));
            rhat[tid][j] = v;
        }
    }
    __syncthreads();
    const int j = blockIdx.z * BIAS_THREADS + tid;
    const int dl = (p - j) & (REL - 1);
    float rp[DR];
#pragma unroll
    for (int jj = 0; jj < DR; ++jj) rp[jj] = bf(a.rel_proj[jj * REL + dl]);
    __nv_bfloat16* bt = a.bias + ((size_t)r * NQ + h0) * REL;
#pragma unroll
    for (int h = 0; h < BIAS_HEADS; ++h) {
        float acc = 0.f;
#pragma unroll
        for (int jj = 0; jj < DR; ++jj) acc = __fmaf_rn(rhat[h][jj], rp[jj], acc);
        bt[h * REL + j] = tobf(acc);
    }
}

// ------------------------------------------------------------------------------------------------------------------------- attention

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool valid) {
    const int sz = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(sz));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}
__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}
__device__ __forceinline__ void mma_bf16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack_bf2(float lo, float hi) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}
// Four int8 (low byte first) times 2^e as two bf16 pairs: exact (7 significant bits, e in [-24, 8]).
__device__ __forceinline__ uint2 dq4(uint32_t four, float sc) {
    const float x0 = (float)(int)(int8_t)(four & 0xffu), x1 = (float)(int)(int8_t)((four >> 8) & 0xffu);
    const float x2 = (float)(int)(int8_t)((four >> 16) & 0xffu), x3 = (float)(int)(int8_t)(four >> 24);
    return make_uint2(pack_bf2(__fmul_rn(x0, sc), __fmul_rn(x1, sc)), pack_bf2(__fmul_rn(x2, sc), __fmul_rn(x3, sc)));
}

constexpr int ROW_BYTES = D * 2;              // one key's 128 bf16 of one kv head
constexpr int TILE_BYTES = TILE * ROW_BYTES;  // 16 KiB
constexpr int Q_WARP_BYTES = 16 * ROW_BYTES;  // one warp's 16 query rows, 4 KiB
constexpr int ROW8 = D;                       // one key's 128 int8 of one kv head
constexpr int TILE8 = TILE * ROW8;            // 8 KiB
// shared 16-byte chunk c of row k at chunk c ^ (k & 7): the 8 rows one ldmatrix reads fall in 8 different bank groups
__device__ __forceinline__ uint32_t swz(int key, int chunk) { return (uint32_t)(key * ROW_BYTES + ((chunk ^ (key & 7)) << 4)); }

template <int KV, int GR, bool GLB, int RB>
struct Geo {
    static_assert((RB * GR) % 16 == 0, "a row block is whole m16 tiles of (row, query head) pairs");
    static constexpr int NW = RB * GR / 16;
    static constexpr int THREADS = NW * 32;
    static constexpr int CK = GLB ? CK_GLOBAL : CK_LOCAL;
    static constexpr int EXP_TILE = TILE * KV;  // a tile's exponent bytes of K (or of V): one a (key, kv head)
    static constexpr int EXP_CH = EXP_TILE / 16;  // as 16-byte copies
    static constexpr int STAGE8 = 2 * TILE8 + 2 * EXP_TILE;
    static_assert(!GLB || THREADS >= 2 * EXP_CH, "the exponent copies of a tile are one a thread");
    static constexpr int Q_OFF = 0;
    static constexpr int ST_OFF = NW * Q_WARP_BYTES;
    // local: 2 stages of (K tile, V tile) bf16; global: 2 int8 stages then one bf16 K tile and V tile
    static constexpr int KB_OFF = GLB ? ST_OFF + 2 * STAGE8 : ST_OFF;
    static constexpr int SMEM = GLB ? KB_OFF + 2 * TILE_BYTES : ST_OFF + 4 * TILE_BYTES;
    static_assert(SMEM <= 99 * 1024, "a CTA may take 99 KiB of shared memory on this part");
};

// grid (row block bound, kv head, chunk bound or 1). See the header for the arithmetic. FOLD: the CTA folds all its chunks and applies
// the epilogue; else it serves one chunk and writes its partials.
template <int KV, int GR, bool GLB, int RB, bool FOLD>
__global__ void __launch_bounds__(Geo<KV, GR, GLB, RB>::THREADS) attn_kernel(Args a) {
    gbp_pdl::pdl_wait();     // PDL: nothing is read or written before the predecessor has completed
    gbp_pdl::pdl_trigger();
    using G = Geo<KV, GR, GLB, RB>;
    constexpr int NKV = KV, GRP = GR, NQ = KV * GR, KVROW = 2 * KV * D;
    constexpr int CK = G::CK, THREADS = G::THREADS, EXP_TILE = G::EXP_TILE, EXP_CH = G::EXP_CH, STAGE8 = G::STAGE8;
    extern __shared__ __align__(128) uint8_t smem[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g8 = lane >> 2, t4 = lane & 3;
    if ((int)blockIdx.x >= a.plan[0]) return;  // CTA-uniform: fewer row blocks than the launch was made for
    const int2 blk = block_of(a, blockIdx.x);
    const int first = blk.x, nr = blk.y, g = blockIdx.y;
    const int s = a.slot[first], s0row = seg0_of(a, first), p0 = a.pos[s0row];
    const int pmin = a.pos[first], pmax = pmin + nr - 1;
    const int lo_blk = row_lo(pmin, GLB);
    int c_begin = lo_blk / CK, c_end = pmax / CK;  // the CTA's chunks, inclusive
    if (!FOLD) {
        const int c = GLB ? (int)blockIdx.z : c_begin + (int)blockIdx.z;
        if (c > c_end) return;  // CTA-uniform
        c_begin = c_end = c;
    }
    const int key_lo = max(c_begin * CK, lo_blk), key_hi = min(c_end * CK + CK - 1, pmax);
    const int t_first = key_lo / TILE, t_last = key_hi / TILE;
    const int ntiles = t_last - t_first + 1;

    // this thread's two m-rows (g8 and g8 + 8 of the warp's m16): (row, query head) pairs, row-major over the block's rows, and the
    // keys each sees in the CTA's range ([vlo, vhi], empty for a row past the block)
    int mrow[2], mpos[2], mhq[2], vlo[2], vhi[2];
    bool mval[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int qi = warp * 16 + g8 + 8 * i, rl = qi / GRP;
        mval[i] = rl < nr;
        mrow[i] = first + (mval[i] ? rl : 0);
        mpos[i] = mval[i] ? pmin + rl : -1;
        mhq[i] = g * GRP + qi % GRP;
        vlo[i] = mval[i] ? max(row_lo(mpos[i], GLB), key_lo) : 0x7fffffff;
        vhi[i] = mval[i] ? mpos[i] : -1;
    }
    // the warp's rows: the lowest and highest positions among them (all rows of a block are consecutive positions)
    const int w_first = warp * 16 / GRP;
    const bool w_any = w_first < nr;
    const int w_last = min(nr - 1, (warp * 16 + 15) / GRP);
    const int w_pmin = pmin + w_first, w_pmax = pmin + w_last;
    const int w_lo_min = max(row_lo(w_pmin, GLB), key_lo), w_lo_max = max(row_lo(w_pmax, GLB), key_lo);

    // Q of the warp's 16 m-rows into shared memory (zeros for rows past the block)
    {
        uint8_t* qs = smem + G::Q_OFF + warp * Q_WARP_BYTES;
        for (int idx = lane; idx < 16 * 16; idx += 32) {
            const int i = idx >> 4, ch = idx & 15;
            const int qi = warp * 16 + i, rl = qi / GRP;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (rl < nr) v = *reinterpret_cast<const uint4*>(a.q_hat + ((size_t)(first + rl) * NQ + g * GRP + qi % GRP) * D + ch * 8);
            *reinterpret_cast<uint4*>(qs + swz(i, ch)) = v;
        }
    }
    const uint32_t qb = smem_u32(smem + G::Q_OFF + warp * Q_WARP_BYTES);
    const int* tab = a.table + (size_t)s * a.max_blocks;
    const __nv_bfloat16* btab[2] = {a.bias + ((size_t)mrow[0] * NQ + mhq[0]) * REL, a.bias + ((size_t)mrow[1] * NQ + mhq[1]) * REL};

    auto load_tile = [&](int tt, int stage) {
        const int ts = tt * TILE;
        if constexpr (GLB) {
            const size_t pg = (size_t)tab[ts / PAGE] * kv8m::Page<NKV>::PAGE_BYTES;  // a tile never straddles a page
            const int kt0 = ts % PAGE;
            const uint32_t sb = smem_u32(smem + G::ST_OFF + stage * STAGE8);
            for (int c = tid; c < TILE * 8; c += THREADS) {
                const int key = c >> 3, ch = c & 7;
                const int k = ts + key;
                const bool ok = k >= key_lo && k <= key_hi;
                const size_t src = pg + (size_t)(kt0 + (ok ? key : 0)) * NKV * D + g * D + ch * 16;
                cp_async16(sb + key * ROW8 + ch * 16, a.kc + src, ok);
                cp_async16(sb + TILE8 + key * ROW8 + ch * 16, a.vc + src, ok);
            }
            if (tid < EXP_CH) cp_async16(sb + 2 * TILE8 + tid * 16, a.kc + pg + kv8m::Page<NKV>::EXP_OFF + kt0 * NKV + tid * 16, true);
            else if (tid < 2 * EXP_CH) cp_async16(sb + 2 * TILE8 + EXP_TILE + (tid - EXP_CH) * 16, a.vc + pg + kv8m::Page<NKV>::EXP_OFF + kt0 * NKV + (tid - EXP_CH) * 16, true);
        } else {
            const uint32_t kb = smem_u32(smem + G::ST_OFF + stage * 2 * TILE_BYTES), vb = kb + TILE_BYTES;
            for (int c = tid; c < TILE * 16; c += THREADS) {
                const int key = c >> 4, ch = c & 15;
                const int k = ts + key;
                const bool ok = k >= key_lo && k <= key_hi;
                const __nv_bfloat16* src;
                if (!ok) src = a.kv_hat;
                else if (k >= p0) src = a.kv_hat + (size_t)(s0row + (k - p0)) * KVROW;
                else src = a.ring + ((size_t)s * a.ring_rows + (k % a.ring_rows)) * KVROW;
                cp_async16(kb + swz(key, ch), src + g * D + ch * 8, ok);
                cp_async16(vb + swz(key, ch), src + NKV * D + g * D + ch * 8, ok);
            }
        }
    };

    float m_run[2] = {neg_inf(), neg_inf()}, l_run[2] = {0.f, 0.f};
    float o_run[FOLD ? 16 : 1][4];
    float m[2], l[2];
    float o[16][4];
    if (FOLD) {
#pragma unroll
        for (int i = 0; i < (FOLD ? 16 : 1); ++i) o_run[i][0] = o_run[i][1] = o_run[i][2] = o_run[i][3] = 0.f;
    }
    auto reset_chunk = [&]() {
        m[0] = m[1] = neg_inf();
        l[0] = l[1] = 0.f;
#pragma unroll
        for (int i = 0; i < 16; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    };
    // the chunk's end: l over the quad, then a partial (partial mode) or a fold into the running state (fold mode)
    auto end_chunk = [&](int c) {
        float lq[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float x1 = __shfl_xor_sync(0xffffffffu, l[i], 1);
            const float s01 = __fadd_rn(l[i], x1);
            const float x2 = __shfl_xor_sync(0xffffffffu, s01, 2);
            lq[i] = __fadd_rn(s01, x2);
        }
        if constexpr (FOLD) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                // fold() per element with the running (m, l) as they were, then the (m, l) themselves: the merge kernel's fold
#pragma unroll
                for (int dn = 0; dn < 16; ++dn) {
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        float Mx = m_run[i], Lx = l_run[i];
                        fold(Mx, Lx, o_run[dn][2 * i + e], m[i], lq[i], o[dn][2 * i + e]);
                    }
                }
                float dummy = 0.f;
                fold(m_run[i], l_run[i], dummy, m[i], lq[i], 0.f);
            }
        } else {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                if (!mval[i]) continue;
                const int p = mpos[i];
                const int clo = row_lo(p, GLB) / CK, chi = p / CK;
                if (c < clo || c > chi) continue;
                const int idx = poff_of(a, mrow[i], GLB) + (c - clo);
                if (idx >= a.part_cap) continue;
                const size_t base = (size_t)idx * NQ + mhq[i];
                if (t4 == 0) a.part_ml[base] = make_float2(m[i], lq[i]);
                float* po = a.part_o + base * D;
#pragma unroll
                for (int dn = 0; dn < 16; ++dn) {
                    const int d = dn * 8 + 2 * t4;
                    *reinterpret_cast<float2*>(po + d) = make_float2(o[dn][2 * i], o[dn][2 * i + 1]);
                }
            }
        }
    };

    reset_chunk();
    load_tile(t_first, 0);
    cp_commit();
    for (int it = 0; it < ntiles; ++it) {
        const int tt = t_first + it, ts = tt * TILE;
        if (it > 0 && (ts % CK) == 0) {  // a chunk boundary: the previous chunk is complete
            end_chunk(ts / CK - 1);
            reset_chunk();
        }
        if (it + 1 < ntiles) load_tile(tt + 1, (it + 1) & 1);
        cp_commit();
        // the bias entries this thread's rows need in this tile, requested before the wait so their latency overlaps it
        const bool w_live = w_any && ts <= w_pmax && ts + TILE - 1 >= w_lo_min;
        const bool nobias = GLB && ts + TILE - 1 + REL <= w_pmin;  // global: every key of the tile is 1,024 or more back for every row
        uint32_t bq[8][2];
        if (w_live && !nobias) {
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int j = (ts & (REL - 1)) + nt * 8 + 2 * t4;
#pragma unroll
                for (int i = 0; i < 2; ++i) bq[nt][i] = mval[i] ? __ldg(reinterpret_cast<const uint32_t*>(btab[i] + j)) : 0u;
            }
        }
        cp_wait<1>();
        __syncthreads();  // tile it is resident in stage it & 1
        uint32_t kb, vb;
        if constexpr (GLB) {
            const uint8_t* sb = smem + G::ST_OFF + (it & 1) * STAGE8;
            uint8_t* kh = smem + G::KB_OFF;
            for (int c = tid; c < TILE * 8; c += THREADS) {
                const int key = c >> 3, ch = c & 7;  // 16 int8 values: dimensions 16 ch .. 16 ch + 15
                const int k = ts + key;
                const bool ok = k >= key_lo && k <= key_hi;
                uint4 k0 = make_uint4(0u, 0u, 0u, 0u), k1 = k0, v0 = k0, v1 = k0;
                if (ok) {
                    const uint4 rk = *reinterpret_cast<const uint4*>(sb + key * ROW8 + ch * 16);
                    const uint4 rv = *reinterpret_cast<const uint4*>(sb + TILE8 + key * ROW8 + ch * 16);
                    const float ek = kv8m::pow2((int)(int8_t)sb[2 * TILE8 + key * NKV + g]);
                    const float ev = kv8m::pow2((int)(int8_t)sb[2 * TILE8 + EXP_TILE + key * NKV + g]);
                    uint2 x;
                    x = dq4(rk.x, ek); k0.x = x.x; k0.y = x.y;
                    x = dq4(rk.y, ek); k0.z = x.x; k0.w = x.y;
                    x = dq4(rk.z, ek); k1.x = x.x; k1.y = x.y;
                    x = dq4(rk.w, ek); k1.z = x.x; k1.w = x.y;
                    x = dq4(rv.x, ev); v0.x = x.x; v0.y = x.y;
                    x = dq4(rv.y, ev); v0.z = x.x; v0.w = x.y;
                    x = dq4(rv.z, ev); v1.x = x.x; v1.y = x.y;
                    x = dq4(rv.w, ev); v1.z = x.x; v1.w = x.y;
                }
                *reinterpret_cast<uint4*>(kh + swz(key, 2 * ch)) = k0;
                *reinterpret_cast<uint4*>(kh + swz(key, 2 * ch + 1)) = k1;
                *reinterpret_cast<uint4*>(kh + TILE_BYTES + swz(key, 2 * ch)) = v0;
                *reinterpret_cast<uint4*>(kh + TILE_BYTES + swz(key, 2 * ch + 1)) = v1;
            }
            __syncthreads();  // the bf16 tiles are complete
            kb = smem_u32(kh);
            vb = kb + TILE_BYTES;
        } else {
            kb = smem_u32(smem + G::ST_OFF + (it & 1) * 2 * TILE_BYTES);
            vb = kb + TILE_BYTES;
        }

        // warp-uniform: a tile that holds no visible key of any of the warp's rows is an exact no-op for all of them
        if (w_live) {
            float sc[8][4];
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.f;
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t qa[4];
                ldsm_x4(qa, qb + swz((lane & 7) + (((lane >> 3) & 1) << 3), ks * 2 + (lane >> 4)));
#pragma unroll
                for (int jp = 0; jp < 4; ++jp) {
                    const int krow = jp * 16 + (lane & 7) + ((lane >> 4) << 3);
                    const int chunk = ks * 2 + ((lane >> 3) & 1);
                    uint32_t b[4];
                    ldsm_x4(b, kb + swz(krow, chunk));
                    mma_bf16(sc[2 * jp], qa, b[0], b[1]);
                    mma_bf16(sc[2 * jp + 1], qa, b[2], b[3]);
                }
            }
            // scores in the exp2 domain: t = (s * scale + bias) * log2(e); masked keys -inf (absolute key index)
            const bool nomask = ts >= w_lo_max && ts + TILE - 1 <= w_pmin;
            float tm[2] = {neg_inf(), neg_inf()};
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int i = e >> 1, key = ts + nt * 8 + 2 * t4 + (e & 1);
                    float bias = 0.f;
                    if (!nobias) {
                        const uint32_t pair = bq[nt][i];
                        const float b = __uint_as_float((e & 1) ? (pair & 0xffff0000u) : (pair << 16));
                        bias = (mpos[i] - key < REL) ? b : 0.f;
                    }
                    const float t = __fmul_rn(__fadd_rn(__fmul_rn(sc[nt][e], SCALE), bias), LOG2E);
                    const bool vis = nomask || (key >= vlo[i] && key <= vhi[i]);
                    sc[nt][e] = vis ? t : neg_inf();
                    tm[i] = fmaxf(tm[i], sc[nt][e]);
                }
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                tm[i] = fmaxf(tm[i], __shfl_xor_sync(0xffffffffu, tm[i], 1));
                tm[i] = fmaxf(tm[i], __shfl_xor_sync(0xffffffffu, tm[i], 2));
            }
            float al[2], mn[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                mn[i] = fmaxf(m[i], tm[i]);
                al[i] = (mn[i] == m[i]) ? 1.f : ex2(__fsub_rn(m[i], mn[i]));
                m[i] = mn[i];
            }
            uint32_t pk[8][2];
            float ls[2] = {0.f, 0.f};
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                float pv[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int i = e >> 1;
                    pv[e] = sc[nt][e] == neg_inf() ? 0.f : ex2(__fsub_rn(sc[nt][e], mn[i]));
                }
                ls[0] = __fadd_rn(__fadd_rn(ls[0], pv[0]), pv[1]);
                ls[1] = __fadd_rn(__fadd_rn(ls[1], pv[2]), pv[3]);
                pk[nt][0] = pack_bf2(pv[0], pv[1]);
                pk[nt][1] = pack_bf2(pv[2], pv[3]);
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) l[i] = __fadd_rn(__fmul_rn(l[i], al[i]), ls[i]);
#pragma unroll
            for (int dn = 0; dn < 16; ++dn) {
                o[dn][0] = __fmul_rn(o[dn][0], al[0]);
                o[dn][1] = __fmul_rn(o[dn][1], al[0]);
                o[dn][2] = __fmul_rn(o[dn][2], al[1]);
                o[dn][3] = __fmul_rn(o[dn][3], al[1]);
            }
#pragma unroll
            for (int kc = 0; kc < 4; ++kc) {
                const uint32_t pa[4] = {pk[2 * kc][0], pk[2 * kc][1], pk[2 * kc + 1][0], pk[2 * kc + 1][1]};
                const int vrow = kc * 16 + (lane & 7) + (((lane >> 3) & 1) << 3);
#pragma unroll
                for (int dp = 0; dp < 8; ++dp) {
                    const int chunk = dp * 2 + (lane >> 4);
                    uint32_t b[4];
                    ldsm_x4_t(b, vb + swz(vrow, chunk));
                    mma_bf16(o[2 * dp], pa, b[0], b[1]);
                    mma_bf16(o[2 * dp + 1], pa, b[2], b[3]);
                }
            }
        }
        __syncthreads();  // every warp is done with this tile's shared memory before the next load or dequantisation overwrites it
    }
    cp_wait<0>();
    end_chunk(t_last * TILE / CK);
    if constexpr (FOLD) {
        // the epilogue straight from the running state
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (!mval[i]) continue;
            const int row = mrow[i], hq = mhq[i];
            const float sink = bf(a.sink[(size_t)row * a.ld_sink + hq]);
            const __nv_bfloat16* gr = a.gate + (size_t)row * a.ld_gate + hq * D;
            __nv_bfloat16* orow = a.out + (size_t)row * a.ld_out + hq * D;
#pragma unroll
            for (int dn = 0; dn < 16; ++dn) {
                const int d = dn * 8 + 2 * t4;
                const float y0 = epilogue(o_run[dn][2 * i], m_run[i], l_run[i], bf(gr[d]), sink);
                const float y1 = epilogue(o_run[dn][2 * i + 1], m_run[i], l_run[i], bf(gr[d + 1]), sink);
                *reinterpret_cast<__nv_bfloat162*>(orow + d) = __floats2bfloat162_rn(y0, y1);
            }
        }
    }
}

// grid (row, query head), one thread a dimension: the row's chunk partials folded left in ascending order, then the epilogue. fold()'s
// running max is the prefix max of the chunks' m, so the coefficients of every chunk (sa, sb, or take / skip for the empty cases) are
// computed in parallel, 256 chunks a pass, and each thread then runs the sequential (l, o) recurrence of its dimension with them: the
// same operations on the same values as fold(), in the same order.
template <int KV, int GR, bool GLB>
__global__ void __launch_bounds__(D) merge_kernel(Args a) {
    gbp_pdl::pdl_wait();     // PDL: nothing is read or written before the predecessor has completed
    gbp_pdl::pdl_trigger();
    constexpr int NQ = KV * GR;
    constexpr int CK = GLB ? CK_GLOBAL : CK_LOCAL, BLK = 2 * D, NW = D / 32, G = 16;
    __shared__ float4 s_co[BLK];  // (sa, sb, l, mode): mode 0: L sa + l sb, 1: take (the running state is empty), 2: skip (empty chunk)
    __shared__ float s_wmax[NW];
    const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x, lane = d & 31, warp = d >> 5;
    const int p = a.pos[r];
    const int n = p / CK - row_lo(p, GLB) / CK + 1;
    const int base = poff_of(a, r, GLB);
    const int cnt = min(n, a.part_cap - base);
    float M = neg_inf(), L = 0.f, O = 0.f;
    for (int b0 = 0; b0 < cnt; b0 += BLK) {
        const int nb = min(BLK, cnt - b0);
        float mv[2], lv[2];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int c = 2 * d + u;
            mv[u] = neg_inf();
            lv[u] = 0.f;
            if (c < nb) {
                const float2 ml = a.part_ml[(size_t)(base + b0 + c) * NQ + h];
                mv[u] = ml.x;
                lv[u] = ml.y;
            }
        }
        // the running max before this thread's chunks: M, then every earlier thread's chunks
        float inc = fmaxf(mv[0], mv[1]);
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const float u = __shfl_up_sync(0xffffffffu, inc, o);
            if (lane >= o) inc = fmaxf(inc, u);
        }
        if (lane == 31) s_wmax[warp] = inc;
        __syncthreads();
        float prev = M;
        for (int w2 = 0; w2 < warp; ++w2) prev = fmaxf(prev, s_wmax[w2]);
        const float up = __shfl_up_sync(0xffffffffu, inc, 1);
        if (lane > 0) prev = fmaxf(prev, up);
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int c = 2 * d + u;
            if (c >= nb) continue;
            const float m = mv[u];
            int mode = 0;
            float sa = 1.f, sb = 1.f;
            if (m == neg_inf()) {
                mode = 2;
            } else if (prev == neg_inf()) {
                mode = 1;
                prev = m;
            } else {
                const float mn = fmaxf(prev, m);
                sa = (prev == mn) ? 1.f : ex2(__fsub_rn(prev, mn));
                sb = (m == mn) ? 1.f : ex2(__fsub_rn(m, mn));
                prev = mn;
            }
            s_co[c] = make_float4(sa, sb, lv[u], (float)mode);
        }
        float total = M;
#pragma unroll
        for (int w2 = 0; w2 < NW; ++w2) total = fmaxf(total, s_wmax[w2]);
        __syncthreads();  // the coefficients are complete
        // the recurrence of this thread's dimension: group g + 1's loads are in flight while group g is folded (selects: fold()'s cases)
        auto load = [&](float (&v)[G], int c0) {
#pragma unroll
            for (int u = 0; u < G; ++u) v[u] = c0 + u < nb ? a.part_o[((size_t)(base + b0 + c0 + u) * NQ + h) * D + d] : 0.f;
        };
        float cur[G];
        load(cur, 0);
        for (int c0 = 0; c0 < nb; c0 += G) {
            float nxt[G];
            if (c0 + G < nb) load(nxt, c0 + G);
#pragma unroll
            for (int u = 0; u < G; ++u) {
                const int c = c0 + u;
                if (c < nb) {
                    const float4 co = s_co[c];
                    const float ln = __fadd_rn(__fmul_rn(L, co.x), __fmul_rn(co.z, co.y));
                    const float on = __fadd_rn(__fmul_rn(O, co.x), __fmul_rn(cur[u], co.y));
                    L = co.w == 1.f ? co.z : (co.w == 2.f ? L : ln);
                    O = co.w == 1.f ? cur[u] : (co.w == 2.f ? O : on);
                }
            }
#pragma unroll
            for (int u = 0; u < G; ++u) cur[u] = nxt[u];
        }
        M = total;
        __syncthreads();  // the next pass rewrites the coefficients
    }
    const float y = epilogue(O, M, L, bf(a.gate[(size_t)r * a.ld_gate + h * D + d]), bf(a.sink[(size_t)r * a.ld_sink + h]));
    a.out[(size_t)r * a.ld_out + h * D + d] = tobf(y);
}

// ------------------------------------------------------------------------------------------------------------------------- commits

// One CTA a row, KVROW / 8 threads of 16 bytes (Small 64, Mini 256): the row's k/v into its ring row, unless a later row of its segment
// owns the same ring row.
template <int KV>
__global__ void __launch_bounds__(2 * KV * D / 8) ring_write_kernel(Args a) {
    gbp_pdl::pdl_wait();     // PDL: nothing is read or written before the predecessor has completed
    gbp_pdl::pdl_trigger();
    constexpr int KVROW = 2 * KV * D;
    const int r = blockIdx.x;
    const int s0 = seg0_of(a, r);
    if (r + a.ring_rows < s0 + seglen_at(a, s0)) return;  // CTA-uniform
    const int s = a.slot[r], p = a.pos[r];
    const uint4* src = reinterpret_cast<const uint4*>(a.kv_hat + (size_t)r * KVROW);
    uint4* dst = reinterpret_cast<uint4*>(a.ring + ((size_t)s * a.ring_rows + p % a.ring_rows) * KVROW);
    dst[threadIdx.x] = src[threadIdx.x];
}

// One layer's operands of the KV conv commit: its window record and its conv state.
struct KvLayer {
    __nv_bfloat16* rec;
    __nv_bfloat16* conv;
};

// Threads a conv commit CTA: one a channel (Small 512), at most 1,024: the Mini's 2,048 channels take two each.
template <int KV>
struct Cc {
    static constexpr int KVROW = 2 * KV * D;
    static constexpr int THREADS = KVROW < 1024 ? KVROW : 1024;
};

// One CTA a segment (at its first row)[, blockIdx.y a layer of `tab`: that entry's rec and conv instead of the arguments'], threads
// striding the channels: the conv state becomes the 3 raw inputs before position p0 + n (n = rows kept): the last of the kept rows'
// records and, for a short segment, the older state. A channel is read and written by one thread only.
template <int KV>
__global__ void __launch_bounds__(Cc<KV>::THREADS) conv_commit_kernel(Args a, const KvLayer* __restrict__ tab) {
    gbp_pdl::pdl_wait();     // PDL: nothing is read or written before the predecessor has completed
    gbp_pdl::pdl_trigger();
    constexpr int KVROW = Cc<KV>::KVROW, THREADS = Cc<KV>::THREADS;
    const int r = blockIdx.x;
    if (seg0_of(a, r) != r) return;  // CTA-uniform
    const int len = seglen_at(a, r);
    const int n = a.keep ? min(max(a.keep[r], 0), len) : len;
    const int s = a.slot[r];
    const __nv_bfloat16* rec = tab ? tab[blockIdx.y].rec : a.rec;
    __nv_bfloat16* conv = tab ? tab[blockIdx.y].conv : a.conv;
    for (int ch = threadIdx.x; ch < KVROW; ch += THREADS) {
        __nv_bfloat16* st = conv + (size_t)s * a.conv_ld + ch;
        __nv_bfloat16 v[3];
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const int j = n - 3 + i;  // the kept sequence's index: < 0 is the old state's tap 3 + j
            v[i] = j >= 0 ? rec[(size_t)(r + j) * KVROW + ch] : st[(3 + j) * KVROW];
        }
#pragma unroll
        for (int i = 0; i < 3; ++i) st[i * KVROW] = v[i];
    }
}

template <int KV, int GR, bool GLB, int RB, bool FOLD>
int launch_attn(const Args& a, int block_bound, cudaStream_t st) {
    using G = Geo<KV, GR, GLB, RB>;
    static const int configured =
        (int)cudaFuncSetAttribute(attn_kernel<KV, GR, GLB, RB, FOLD>, cudaFuncAttributeMaxDynamicSharedMemorySize, G::SMEM);
    if (configured != 0) return configured;
    dim3 grid(block_bound, KV, FOLD ? 1 : a.chunk_bound);
    gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kInk2), attn_kernel<KV, GR, GLB, RB, FOLD>, grid, dim3(G::THREADS), (size_t)G::SMEM, st, a);
    return GB_CHECK_LAUNCH();
}

template <int KV, int GR, bool GLB, int RB>
int launch_attn_mode(const Args& a, int block_bound, cudaStream_t st) {
    return a.fold ? launch_attn<KV, GR, GLB, RB, true>(a, block_bound, st) : launch_attn<KV, GR, GLB, RB, false>(a, block_bound, st);
}

// The row block sizes a shape supports: whole m16 tiles of (row, query head) pairs within the 99 KiB of shared memory.
template <int KV, int GR, int RB0, int RB1>
int launch_attn_rb(const Args& a, int rb, int block_bound, cudaStream_t st) {
    if (rb == RB0) return a.global ? launch_attn_mode<KV, GR, true, RB0>(a, block_bound, st) : launch_attn_mode<KV, GR, false, RB0>(a, block_bound, st);
    if (rb == RB1) return a.global ? launch_attn_mode<KV, GR, true, RB1>(a, block_bound, st) : launch_attn_mode<KV, GR, false, RB1>(a, block_bound, st);
    return (int)cudaErrorInvalidValue;
}

template <int KV, int GR>
int launch_merge(const Args& a, cudaStream_t st) {
    dim3 grid(a.rows, KV * GR);
    if (a.global) gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kInk2), merge_kernel<KV, GR, true>, grid, dim3(D), 0, st, a);
    else gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kInk2), merge_kernel<KV, GR, false>, grid, dim3(D), 0, st, a);
    return GB_CHECK_LAUNCH();
}

template <int KV, int GR>
int launch_prologue(const Args& a, cudaStream_t st) {
    using P = Pro<KV, GR>;
    const dim3 grid(a.rows, P::PARTS), block(P::THREADS);
    const int rc = a.global ? gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kInk2), prologue_kernel<KV, GR, true>, grid, block, 0, st, a)
                            : gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kInk2), prologue_kernel<KV, GR, false>, grid, block, 0, st, a);
    if (P::SPLIT) {
        // the launch's own code (a refused capture is 900-series, not a device fault): never a constant of ours
        if (rc != 0) return rc;
        static_assert(P::NQ % BIAS_HEADS == 0 && REL % BIAS_THREADS == 0, "the bias kernel's grid covers whole tables");
        const dim3 bgrid(a.rows, P::NQ / BIAS_HEADS, REL / BIAS_THREADS);
        if (a.global) gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kInk2), bias_kernel<KV, GR, true>, bgrid, dim3(BIAS_THREADS), 0, st, a);
        else gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kInk2), bias_kernel<KV, GR, false>, bgrid, dim3(BIAS_THREADS), 0, st, a);
    }
    return GB_CHECK_LAUNCH();
}

// The two shapes: the Small's rank (2 kv heads, GQA 6) and the Mini (8 kv heads, GQA 3).
bool shape_is(const Args& a, int kv, int gr) { return a.nkv == kv && a.grp == gr; }

}  // namespace

GB_EXPORT int gb_i2_plan(const int* slot, const int* pos, int rows, int rb, int* plan, void* stream) {
    if (rows <= 0 || rows > PLAN_THREADS * PLAN_ITEMS || rb <= 0) return (int)cudaErrorInvalidValue;
    const int threads = min(PLAN_THREADS, max(32, ((rows + PLAN_ITEMS - 1) / PLAN_ITEMS + 31) / 32 * 32));
    gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kInk2), plan_kernel, dim3(1), dim3(threads), 0, gb_stream(stream), slot, pos, rows, rb, plan);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_i2_prologue(const Args* a, void* stream) {
    if (a->rows <= 0) return 0;
    if (a->global && !(a->log_floor > 0.0)) return (int)cudaErrorInvalidValue;
    if (shape_is(*a, 2, 6)) return launch_prologue<2, 6>(*a, gb_stream(stream));
    if (shape_is(*a, 8, 3)) return launch_prologue<8, 3>(*a, gb_stream(stream));
    return (int)cudaErrorInvalidValue;
}

// `rb` is the plan's row block size (Small 8 or 16, Mini 16 or 32); `block_bound` an upper bound of the plan's row blocks.
GB_EXPORT int gb_i2_attn(const Args* a, int rb, int block_bound, void* stream) {
    if (a->rows <= 0 || block_bound <= 0) return 0;
    if (!a->fold && a->chunk_bound <= 0) return (int)cudaErrorInvalidValue;
    const cudaStream_t st = gb_stream(stream);
    int rc;
    if (shape_is(*a, 2, 6)) rc = launch_attn_rb<2, 6, 8, 16>(*a, rb, block_bound, st);
    else if (shape_is(*a, 8, 3)) rc = launch_attn_rb<8, 3, 16, 32>(*a, rb, block_bound, st);
    else return (int)cudaErrorInvalidValue;
    if (rc != 0 || a->fold) return rc;
    return shape_is(*a, 2, 6) ? launch_merge<2, 6>(*a, st) : launch_merge<8, 3>(*a, st);
}

GB_EXPORT int gb_i2_ring_write(const Args* a, void* stream) {
    if (a->rows <= 0) return 0;
    if (shape_is(*a, 2, 6)) gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kInk2), ring_write_kernel<2>, dim3(a->rows), dim3(2 * 2 * D / 8), 0, gb_stream(stream), *a);
    else if (shape_is(*a, 8, 3)) gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kInk2), ring_write_kernel<8>, dim3(a->rows), dim3(2 * 8 * D / 8), 0, gb_stream(stream), *a);
    else return (int)cudaErrorInvalidValue;
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_i2_conv_commit(const Args* a, void* stream) {
    if (a->rows <= 0) return 0;
    const KvLayer* none = nullptr;
    if (shape_is(*a, 2, 6)) gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kInk2), conv_commit_kernel<2>, dim3(a->rows), dim3(Cc<2>::THREADS), 0, gb_stream(stream), *a, none);
    else if (shape_is(*a, 8, 3)) gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kInk2), conv_commit_kernel<8>, dim3(a->rows), dim3(Cc<8>::THREADS), 0, gb_stream(stream), *a, none);
    else return (int)cudaErrorInvalidValue;
    return GB_CHECK_LAUNCH();
}

// gb_i2_conv_commit for `layers` layers at once: tab [layers] of {rec, conv} device pointers; `a` carries the row plan and keep (its own rec and
// conv are not used). Each layer's result is what its own gb_i2_conv_commit launch gives (the same kernel).
GB_EXPORT int gb_i2_conv_commit_layers(const Args* a, const void* tab, int layers, void* stream) {
    if (a->rows <= 0 || layers <= 0 || !tab) return a->rows <= 0 || layers == 0 ? 0 : (int)cudaErrorInvalidValue;
    const KvLayer* t = static_cast<const KvLayer*>(tab);
    if (shape_is(*a, 2, 6)) gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kInk2), conv_commit_kernel<2>, dim3(a->rows, (unsigned)layers), dim3(Cc<2>::THREADS), 0, gb_stream(stream), *a, t);
    else if (shape_is(*a, 8, 3)) gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kInk2), conv_commit_kernel<8>, dim3(a->rows, (unsigned)layers), dim3(Cc<8>::THREADS), 0, gb_stream(stream), *a, t);
    else return (int)cudaErrorInvalidValue;
    return GB_CHECK_LAUNCH();
}
