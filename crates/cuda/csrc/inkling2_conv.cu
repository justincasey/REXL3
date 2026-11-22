// gb-nvcc: --fmad=false
// Inkling 2's static short convolution, W = 4 taps, causal, with a per-slot state of the last 3 raw inputs (the port spec §3.4, the numerics notes U4,
// U12). Used for attn_sconv / mlp_sconv on the replicated 4608-wide streams and for the local layers' k/v static convs (256 channels a
// rank):
//
//   y_t[c] = bf16( (fmaf chain over taps k = 0..3, oldest first, from 0, of w[c, k] * x_{t-3+k}[c]) + x_t[c]) * fp32(5^-1/2) )
//
// x_{<window start} comes from the slot's state [3, C] (oldest first). The inputs are bf16 (an f32 input, the fp32 rank-order sum of a
// TP all-reduce, is rounded to bf16 when read: the all-reduce's one bf16 rounding). The optional fused residual of the mlp_sconv
// (§3.2): p_out = bf16( (fp32(P) + fp32(a)) + y ), or bf16(fp32(a) + y) without P (a block's first layer).
//
// The conv never writes the state. A window's raw inputs are optionally recorded (rec, the window record), and gb_inkling2_conv_commit
// moves a slot's state forward by the accepted rows of a window afterwards: the last 3 of (state ++ accepted rows). So a verify window
// rolls back by committing fewer rows, and a prompt chunk commits all of its rows. Every output element reads only its own row's taps:
// streaming == batch == any chunking, and the result does not depend on the other rows of the launch.

#include <stdint.h>

#include "common.cuh"
#include "pdl.cuh"

namespace {

constexpr int kThreads = 128;

__device__ __forceinline__ void unpack8(const uint4& u, float (&v)[8]) {
    const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(b[i]);
        v[2 * i] = f.x;
        v[2 * i + 1] = f.y;
    }
}

__device__ __forceinline__ uint4 pack8(const float (&v)[8]) {
    uint4 u;
    __nv_bfloat162* b = reinterpret_cast<__nv_bfloat162*>(&u);
#pragma unroll
    for (int i = 0; i < 4; ++i) b[i] = __floats2bfloat162_rn(v[2 * i], v[2 * i + 1]);
    return u;
}

// 8 channels of row `row` of x as bf16 values (an f32 x is rounded to bf16).
__device__ __forceinline__ void load_x(const void* x, int x_f32, size_t ld, int row, int c, float (&v)[8]) {
    if (x_f32) {
        const float* p = static_cast<const float*>(x) + (size_t)row * ld + c;
        const float4 a = *reinterpret_cast<const float4*>(p), b = *reinterpret_cast<const float4*>(p + 4);
        const float f[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = __bfloat162float(__float2bfloat16_rn(f[j]));
    } else {
        unpack8(*reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(x) + (size_t)row * ld + c), v);
    }
}

struct ConvArgs {
    const void* x;
    int x_f32, ldx;
    const int2* desc;                 // [T] (slot, j): j = the row's position in its window, the rows of a window contiguous
    const __nv_bfloat16* state;       // [slots, 3, C]
    const __nv_bfloat16* w;           // [C, 4]
    __nv_bfloat16* y;                 // [T, ldy] or null
    int ldy;
    const __nv_bfloat16* res_p;       // [T, ldr] or null
    const __nv_bfloat16* res_a;       // [T, ldr] or null (no residual)
    __nv_bfloat16* p_out;             // [T, ldr]
    int ldr;
    __nv_bfloat16* rec;               // [slots, rec_rows, C] or null
    int rec_rows;
    int C;
};

__global__ void __launch_bounds__(kThreads) conv_kernel(ConvArgs a) {
    gbp_pdl::pdl_wait();     // PDL: nothing is read or written before the predecessor has completed
    gbp_pdl::pdl_trigger();
    const int t = blockIdx.x;
    const int c = (blockIdx.y * kThreads + threadIdx.x) * 8;
    if (c >= a.C) return;
    const int2 d = a.desc[t];
    const int slot = d.x, j = d.y;
    float tap[4][8];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int back = 3 - k;          // x_{t - back}
        if (j - back >= 0)
            load_x(a.x, a.x_f32, a.ldx, t - back, c, tap[k]);
        else
            unpack8(*reinterpret_cast<const uint4*>(a.state + ((size_t)slot * 3 + (3 + j - back)) * a.C + c), tap[k]);
    }
    load_x(a.x, a.x_f32, a.ldx, t, c, tap[3]);
    float wv[8][4];
    {
        const uint4* wp = reinterpret_cast<const uint4*>(a.w + (size_t)c * 4);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float f[8];
            unpack8(wp[i], f);   // channels c + 2i, c + 2i + 1, 4 taps each
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                wv[2 * i][k] = f[k];
                wv[2 * i + 1][k] = f[4 + k];
            }
        }
    }
    const float scale = 0.44721359549995793928f;   // fp32(5^-1/2)
    float y[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float acc = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) acc = fmaf(tap[k][i], wv[i][k], acc);
        acc = acc + tap[3][i];
        y[i] = __bfloat162float(__float2bfloat16_rn(acc * scale));
    }
    if (a.y) *reinterpret_cast<uint4*>(a.y + (size_t)t * a.ldy + c) = pack8(y);
    if (a.rec) *reinterpret_cast<uint4*>(a.rec + ((size_t)slot * a.rec_rows + j) * a.C + c) = pack8(tap[3]);
    if (a.res_a) {
        float av[8], o[8];
        unpack8(*reinterpret_cast<const uint4*>(a.res_a + (size_t)t * a.ldr + c), av);
        if (a.res_p) {
            float pv[8];
            unpack8(*reinterpret_cast<const uint4*>(a.res_p + (size_t)t * a.ldr + c), pv);
#pragma unroll
            for (int i = 0; i < 8; ++i) o[i] = (pv[i] + av[i]) + y[i];
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) o[i] = av[i] + y[i];
        }
        *reinterpret_cast<uint4*>(a.p_out + (size_t)t * a.ldr + c) = pack8(o);
    }
}

// One layer's commit operands: the conv input (a window record) and the state it advances.
struct LayerPtr {
    const void* src;
    void* state;
};

// Block (slot entry, channel block[, layer entry]): state[slot] = the last 3 rows of (state[slot] ++ src rows row0 .. row0 + n - 1). With a
// table (`tab`, blockIdx.z indexes it) src and state are the entry's; without, the arguments.
__global__ void __launch_bounds__(kThreads) commit_kernel(const void* src, int src_f32, int ld, const int4* __restrict__ desc,
                                                          __nv_bfloat16* state, const LayerPtr* __restrict__ tab, int C) {
    gbp_pdl::pdl_wait();     // PDL: nothing is read or written before the predecessor has completed
    gbp_pdl::pdl_trigger();
    if (tab) {
        src = tab[blockIdx.z].src;
        state = static_cast<__nv_bfloat16*>(tab[blockIdx.z].state);
    }
    const int c = (blockIdx.y * kThreads + threadIdx.x) * 8;
    if (c >= C) return;
    const int4 d = desc[blockIdx.x];
    const int slot = d.x, row0 = d.y, n = d.z;
    if (n <= 0) return;
    float v[3][8];
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int at = i + n;             // index into state ++ rows
        if (at < 3)
            unpack8(*reinterpret_cast<const uint4*>(state + ((size_t)slot * 3 + at) * C + c), v[i]);
        else
            load_x(src, src_f32, ld, row0 + at - 3, c, v[i]);
    }
#pragma unroll
    for (int i = 0; i < 3; ++i) *reinterpret_cast<uint4*>(state + ((size_t)slot * 3 + i) * C + c) = pack8(v[i]);
}

}  // namespace

// The conv of T rows. x [T, ldx] bf16 (x_f32 = 0) or f32 (1, rounded to bf16 when read); desc [T] int2 (slot, j) with the rows of one window
// contiguous and in order (row t - b is x_{t-b} of the same slot whenever j >= b); state [slots, 3, C] bf16; w [C, 4] bf16 (the
// checkpoint's [C, 1, 4]); y [T, ldy] bf16 (may be null when only the residual is wanted). Residual (res_a not null): p_out [T, ldr] =
// bf16((P + a) + y) with res_p = P (or bf16(a + y) when res_p is null); p_out may alias res_p. rec (not null): row (slot, j) of
// [slots, rec_rows, C] bf16 receives the row's raw input (j < rec_rows). C % 8 == 0, leading dimensions multiples of 8.
GB_EXPORT int gb_inkling2_conv(const void* x, int x_f32, int ldx, const void* desc, const void* state, const void* w, void* y, int ldy,
                               const void* res_p, const void* res_a, void* p_out, int ldr, void* rec, int rec_rows, int T, int C,
                               void* stream) {
    if (T < 0 || C <= 0 || C % 8 || ldx < C || ldx % 8 || !x || !desc || !state || !w || (!y && !res_a) || (y && (ldy < C || ldy % 8)) ||
        (res_a && (!p_out || ldr < C || ldr % 8)) || (rec && rec_rows < 1))
        return (int)cudaErrorInvalidValue;
    if (T == 0) return 0;
    const ConvArgs a{x, x_f32, ldx, static_cast<const int2*>(desc), static_cast<const __nv_bfloat16*>(state),
                     static_cast<const __nv_bfloat16*>(w), static_cast<__nv_bfloat16*>(y), ldy, static_cast<const __nv_bfloat16*>(res_p),
                     static_cast<const __nv_bfloat16*>(res_a), static_cast<__nv_bfloat16*>(p_out), ldr, static_cast<__nv_bfloat16*>(rec),
                     rec_rows, C};
    const dim3 grid((unsigned)T, (unsigned)((C / 8 + kThreads - 1) / kThreads));
    gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kInk2), conv_kernel, grid, dim3(kThreads), 0, gb_stream(stream), a);
    return GB_CHECK_LAUNCH();
}

// Moves `n` slots' states forward: desc [n] int4 (slot, row0, accepted rows, unused); state[slot] = the last 3 of (state[slot] ++ src rows
// row0 .. row0 + accepted - 1). src [*, ld] bf16 (src_f32 = 0) or f32 (rounded to bf16): the conv's own x (a prompt chunk) or its window
// record viewed as [slots * rec_rows, C] (row0 = slot * rec_rows). Accepted 0: unchanged. Two entries must not name one slot.
GB_EXPORT int gb_inkling2_conv_commit(const void* src, int src_f32, int ld, const void* desc, void* state, int n, int C, void* stream) {
    if (n < 0 || C <= 0 || C % 8 || ld < C || ld % 8 || !src || !desc || !state) return (int)cudaErrorInvalidValue;
    if (n == 0) return 0;
    const dim3 grid((unsigned)n, (unsigned)((C / 8 + kThreads - 1) / kThreads));
    gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kInk2), commit_kernel, grid, dim3(kThreads), 0, gb_stream(stream), src, src_f32, ld,
                        static_cast<const int4*>(desc), static_cast<__nv_bfloat16*>(state), static_cast<const LayerPtr*>(nullptr), C);
    return GB_CHECK_LAUNCH();
}

// [`gb_inkling2_conv_commit`] for `entries` convs at once: tab [entries] of {src, state} device pointers (a window record viewed as
// [slots * rec_rows, C] and the state it advances), every entry committed with the same desc [n], ld and C. Each entry's result is
// what its own gb_inkling2_conv_commit launch gives (the kernel is the same).
GB_EXPORT int gb_inkling2_conv_commit_layers(const void* tab, int entries, int src_f32, int ld, const void* desc, int n, int C,
                                             void* stream) {
    if (n < 0 || entries < 0 || C <= 0 || C % 8 || ld < C || ld % 8 || !desc || (entries > 0 && !tab)) return (int)cudaErrorInvalidValue;
    if (n == 0 || entries == 0) return 0;
    const dim3 grid((unsigned)n, (unsigned)((C / 8 + kThreads - 1) / kThreads), (unsigned)entries);
    gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kInk2), commit_kernel, grid, dim3(kThreads), 0, gb_stream(stream),
                        static_cast<const void*>(nullptr), src_f32, ld, static_cast<const int4*>(desc),
                        static_cast<__nv_bfloat16*>(nullptr), static_cast<const LayerPtr*>(tab), C);
    return GB_CHECK_LAUNCH();
}
