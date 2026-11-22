#include "common.cuh"
#include <cuda_bf16.h>
#include "pdl.cuh"

// The local half of the one-shot collective of the tensor-parallel Nemotron engine (docs/NEMOTRON_TP.md, "one-shot collective"): every
// rank has received the other ranks' buffers into staging slots and sums the R operands of one range in FIXED RANK ORDER,
//
//     out[i] = (((s[0][i] + s[1][i]) + s[2][i]) + ... + s[R-1][i])
//
// where s[r] is rank r's operand (the staging slot of rank r, or the rank's own buffer in place of its own slot). `out` may alias one of
// the operands (in place): every thread reads all of the operands of element i before it writes out[i], and no thread touches another
// element, so the alias is safe.
//
// Exactness: the engine's buffers have DISJOINT SUPPORT (each rank holds its own elements and exact -0.0 elsewhere), and
// `x + (-0.0) == x` for EVERY x (the sign of a zero and every subnormal included), so the sum is a copy of the owner's element in ANY
// order and for any R. With two operands it is `a + b`, bit-identical to the ring's. On dense data (no disjoint support) the fixed
// order makes every rank compute the same bits, which a ring does not guarantee for R > 2.
//
// No flush-to-zero anywhere: `x + (-0.0) == x` fails for a subnormal `x` under FTZ. The add is therefore written as PTX `add.rn.f32`
// WITHOUT `.ftz` (the same as `tp_loopback.cu`), which keeps subnormals whatever --ftz / --use_fast_math this file is built with, and
// no fused multiply-add can contract an add that has no multiply. Do not replace it with `a + b`, `__fadd_rn` or `fadd`.

namespace {

constexpr int kMaxSlots = 16;  // ranks of a group: the operand pointers travel in the kernel's parameters

struct SlotPtrs {
    const void* p[kMaxSlots];
};

__device__ __forceinline__ float add_rn_keep_denormals(float a, float b) {
    float r;
    asm volatile("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__global__ void tp_sum_slots_vec_k(SlotPtrs s, int n_slots, float4* out, size_t n4) {
    gbp_pdl::pdl_wait();     // PDL: nothing is read or written before the predecessor has completed
    gbp_pdl::pdl_trigger();
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t)gridDim.x * blockDim.x) {
        float4 acc = static_cast<const float4*>(s.p[0])[i];
        for (int r = 1; r < n_slots; ++r) {
            const float4 v = static_cast<const float4*>(s.p[r])[i];
            acc.x = add_rn_keep_denormals(acc.x, v.x);
            acc.y = add_rn_keep_denormals(acc.y, v.y);
            acc.z = add_rn_keep_denormals(acc.z, v.z);
            acc.w = add_rn_keep_denormals(acc.w, v.w);
        }
        out[i] = acc;
    }
}

__global__ void tp_sum_slots_k(SlotPtrs s, int n_slots, float* out, size_t n) {
    gbp_pdl::pdl_wait();     // PDL: nothing is read or written before the predecessor has completed
    gbp_pdl::pdl_trigger();
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        float acc = static_cast<const float*>(s.p[0])[i];
        for (int r = 1; r < n_slots; ++r) acc = add_rn_keep_denormals(acc, static_cast<const float*>(s.p[r])[i]);
        out[i] = acc;
    }
}

// bf16-valued operands. A rank's layer partial is `bf16(acc)` held as f32 (LinOut::F32OfBf16, the MoE combine's BF16OUT): its low 16 bits are zero, so
// the f32 is exactly the bf16 in its high half, and a message of the bf16 halves is lossless. `bf16_bits` is that half; `from_bf16` shifts it back
// (every bit pattern, NaNs, infinities, subnormals and signed zeros included, round-trips). The sum below adds the operands' f32 values in rank
// order with the same PTX add as tp_sum_slots_*, so its bits are the f32 sum's.
__device__ __forceinline__ float from_bf16(unsigned h) { return __uint_as_float(h << 16); }

// out[i] = bf16 half of in[i] (the high 16 bits). `check`: trap if any dropped bit is set (the operand was not bf16-valued): a lab guard that proves
// the invariant on real traffic.
__global__ void tp_pack_bf16_vec_k(const float4* in, uint2* out, size_t n4, int check) {
    gbp_pdl::pdl_wait();
    gbp_pdl::pdl_trigger();
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t)gridDim.x * blockDim.x) {
        const float4 v = in[i];
        const unsigned a = __float_as_uint(v.x), b = __float_as_uint(v.y), c = __float_as_uint(v.z), d = __float_as_uint(v.w);
        if (check && ((a | b | c | d) & 0xFFFFu) != 0) __trap();
        out[i] = make_uint2((a >> 16) | (b & 0xFFFF0000u), (c >> 16) | (d & 0xFFFF0000u));
    }
}

__global__ void tp_pack_bf16_k(const float* in, unsigned short* out, size_t n, int check) {
    gbp_pdl::pdl_wait();
    gbp_pdl::pdl_trigger();
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const unsigned a = __float_as_uint(in[i]);
        if (check && (a & 0xFFFFu) != 0) __trap();
        out[i] = (unsigned short)(a >> 16);
    }
}

__global__ void tp_sum_slots_bf16_vec_k(SlotPtrs s, int n_slots, float4* out, size_t n4) {
    gbp_pdl::pdl_wait();
    gbp_pdl::pdl_trigger();
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t)gridDim.x * blockDim.x) {
        const uint2 u0 = static_cast<const uint2*>(s.p[0])[i];
        float4 acc = make_float4(from_bf16(u0.x & 0xFFFFu), from_bf16(u0.x >> 16), from_bf16(u0.y & 0xFFFFu), from_bf16(u0.y >> 16));
        for (int r = 1; r < n_slots; ++r) {
            const uint2 u = static_cast<const uint2*>(s.p[r])[i];
            acc.x = add_rn_keep_denormals(acc.x, from_bf16(u.x & 0xFFFFu));
            acc.y = add_rn_keep_denormals(acc.y, from_bf16(u.x >> 16));
            acc.z = add_rn_keep_denormals(acc.z, from_bf16(u.y & 0xFFFFu));
            acc.w = add_rn_keep_denormals(acc.w, from_bf16(u.y >> 16));
        }
        out[i] = acc;
    }
}

__global__ void tp_sum_slots_bf16_k(SlotPtrs s, int n_slots, float* out, size_t n) {
    gbp_pdl::pdl_wait();
    gbp_pdl::pdl_trigger();
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        float acc = from_bf16(static_cast<const unsigned short*>(s.p[0])[i]);
        for (int r = 1; r < n_slots; ++r) acc = add_rn_keep_denormals(acc, from_bf16(static_cast<const unsigned short*>(s.p[r])[i]));
        out[i] = acc;
    }
}

// out[i] = the bf16 of in[i], rounded to nearest even (`__float2bfloat16_rn`: what the conv kernels make of an f32 they read as bf16, `load_x`).
__device__ __forceinline__ unsigned bf16_rne_bits(float f) { return (unsigned)__bfloat16_as_ushort(__float2bfloat16_rn(f)); }

__global__ void tp_pack_bf16_rne_vec_k(const float4* in, uint2* out, size_t n4) {
    gbp_pdl::pdl_wait();
    gbp_pdl::pdl_trigger();
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t)gridDim.x * blockDim.x) {
        const float4 v = in[i];
        out[i] = make_uint2(bf16_rne_bits(v.x) | (bf16_rne_bits(v.y) << 16), bf16_rne_bits(v.z) | (bf16_rne_bits(v.w) << 16));
    }
}

__global__ void tp_pack_bf16_rne_k(const float* in, unsigned short* out, size_t n) {
    gbp_pdl::pdl_wait();
    gbp_pdl::pdl_trigger();
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        out[i] = (unsigned short)bf16_rne_bits(in[i]);
}

// out[i] (f32) = the bf16 in[i] shifted into the high half (every bit pattern round-trips).
__global__ void tp_expand_bf16_vec_k(const uint2* in, float4* out, size_t n4) {
    gbp_pdl::pdl_wait();
    gbp_pdl::pdl_trigger();
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t)gridDim.x * blockDim.x) {
        const uint2 u = in[i];
        out[i] = make_float4(from_bf16(u.x & 0xFFFFu), from_bf16(u.x >> 16), from_bf16(u.y & 0xFFFFu), from_bf16(u.y >> 16));
    }
}

__global__ void tp_expand_bf16_k(const unsigned short* in, float* out, size_t n) {
    gbp_pdl::pdl_wait();
    gbp_pdl::pdl_trigger();
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) out[i] = from_bf16(in[i]);
}

}  // namespace

// out[0..n) = srcs[0][0..n) + srcs[1][0..n) + ... + srcs[n_srcs-1][0..n), left to right, f32, one IEEE add per element per operand.
// `srcs` is a HOST array of n_srcs device pointers (1 to 16; the kernel receives them by value, so the array may be a temporary).
// `out` may equal any of the srcs (in place); the ranges must otherwise be disjoint. Returns cudaErrorInvalidValue without launching for
// n_srcs outside 1..16, a null pointer or a negative n.
GB_EXPORT int gb_tp_sum_slots_f32(const void* const* srcs, int n_srcs, void* out, long long n, void* stream) {
    if (n < 0 || n_srcs < 1 || n_srcs > kMaxSlots || !srcs || (n > 0 && !out)) return (int)cudaErrorInvalidValue;
    if (n == 0) return 0;
    SlotPtrs s;
    size_t any = (size_t)out;
    for (int r = 0; r < kMaxSlots; ++r) s.p[r] = nullptr;
    for (int r = 0; r < n_srcs; ++r) {
        if (!srcs[r]) return (int)cudaErrorInvalidValue;
        s.p[r] = srcs[r];
        any |= (size_t)srcs[r];
    }
    const bool vec = n % 4 == 0 && (any & 15) == 0;
    const size_t units = vec ? (size_t)n / 4 : (size_t)n;
    size_t blocks = (units + 255) / 256;
    if (blocks > 1u << 16) blocks = 1u << 16;
    if (vec)
        gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kInk2), tp_sum_slots_vec_k, dim3((unsigned)blocks), dim3(256), 0, gb_stream(stream), s, n_srcs,
                            static_cast<float4*>(out), units);
    else
        gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kInk2), tp_sum_slots_k, dim3((unsigned)blocks), dim3(256), 0, gb_stream(stream), s, n_srcs,
                            static_cast<float*>(out), units);
    return GB_CHECK_LAUNCH();
}

static size_t grid_for(size_t units) {
    size_t blocks = (units + 255) / 256;
    return blocks > (1u << 16) ? (1u << 16) : blocks;
}

// out (bf16, n elements) = the high halves of in (f32, n elements): the lossless pack of a bf16-valued f32 range. `check` != 0 traps on a value with a
// dropped bit set. n >= 0; null pointers refused.
GB_EXPORT int gb_tp_pack_bf16_from_f32(const void* in, void* out, long long n, int check, void* stream) {
    if (n < 0 || (n > 0 && (!in || !out))) return (int)cudaErrorInvalidValue;
    if (n == 0) return 0;
    const bool vec = n % 4 == 0 && (((size_t)in | (size_t)out) & 15) == 0;
    const size_t units = vec ? (size_t)n / 4 : (size_t)n;
    if (vec)
        gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kInk2), tp_pack_bf16_vec_k, dim3((unsigned)grid_for(units)), dim3(256), 0, gb_stream(stream),
                            static_cast<const float4*>(in), static_cast<uint2*>(out), units, check);
    else
        gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kInk2), tp_pack_bf16_k, dim3((unsigned)grid_for(units)), dim3(256), 0, gb_stream(stream),
                            static_cast<const float*>(in), static_cast<unsigned short*>(out), units, check);
    return GB_CHECK_LAUNCH();
}

// out (f32, n elements) = srcs[0] + srcs[1] + ... + srcs[n_srcs-1], left to right, every operand a bf16 range of n elements read as its f32 value, one
// IEEE add (add.rn.f32, no ftz, no fma) per element per operand: the bits of gb_tp_sum_slots_f32 over the operands' f32 values. `srcs` is a HOST
// array of n_srcs (1 to 16) device pointers; `out` must not overlap an operand.
GB_EXPORT int gb_tp_sum_slots_bf16(const void* const* srcs, int n_srcs, void* out, long long n, void* stream) {
    if (n < 0 || n_srcs < 1 || n_srcs > kMaxSlots || !srcs || (n > 0 && !out)) return (int)cudaErrorInvalidValue;
    if (n == 0) return 0;
    SlotPtrs s;
    size_t any = 0;
    for (int r = 0; r < kMaxSlots; ++r) s.p[r] = nullptr;
    for (int r = 0; r < n_srcs; ++r) {
        if (!srcs[r]) return (int)cudaErrorInvalidValue;
        s.p[r] = srcs[r];
        any |= (size_t)srcs[r];
    }
    const bool vec = n % 4 == 0 && ((size_t)out & 15) == 0 && (any & 7) == 0;
    const size_t units = vec ? (size_t)n / 4 : (size_t)n;
    if (vec)
        gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kInk2), tp_sum_slots_bf16_vec_k, dim3((unsigned)grid_for(units)), dim3(256), 0, gb_stream(stream), s,
                            n_srcs, static_cast<float4*>(out), units);
    else
        gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kInk2), tp_sum_slots_bf16_k, dim3((unsigned)grid_for(units)), dim3(256), 0, gb_stream(stream), s,
                            n_srcs, static_cast<float*>(out), units);
    return GB_CHECK_LAUNCH();
}

// out (bf16, n elements) = in (f32, n elements) rounded to nearest even. Null pointers refused, n >= 0.
GB_EXPORT int gb_tp_pack_bf16_rne(const void* in, void* out, long long n, void* stream) {
    if (n < 0 || (n > 0 && (!in || !out))) return (int)cudaErrorInvalidValue;
    if (n == 0) return 0;
    const bool vec = n % 4 == 0 && (((size_t)in | (size_t)out) & 15) == 0;
    const size_t units = vec ? (size_t)n / 4 : (size_t)n;
    if (vec)
        gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kInk2), tp_pack_bf16_rne_vec_k, dim3((unsigned)grid_for(units)), dim3(256), 0, gb_stream(stream),
                            static_cast<const float4*>(in), static_cast<uint2*>(out), units);
    else
        gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kInk2), tp_pack_bf16_rne_k, dim3((unsigned)grid_for(units)), dim3(256), 0, gb_stream(stream),
                            static_cast<const float*>(in), static_cast<unsigned short*>(out), units);
    return GB_CHECK_LAUNCH();
}

// out (f32, n elements) = in (bf16, n elements) read as f32 (the lossless expansion). Null pointers refused, n >= 0.
GB_EXPORT int gb_tp_expand_bf16_to_f32(const void* in, void* out, long long n, void* stream) {
    if (n < 0 || (n > 0 && (!in || !out))) return (int)cudaErrorInvalidValue;
    if (n == 0) return 0;
    const bool vec = n % 4 == 0 && ((size_t)in & 7) == 0 && ((size_t)out & 15) == 0;
    const size_t units = vec ? (size_t)n / 4 : (size_t)n;
    if (vec)
        gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kInk2), tp_expand_bf16_vec_k, dim3((unsigned)grid_for(units)), dim3(256), 0, gb_stream(stream),
                            static_cast<const uint2*>(in), static_cast<float4*>(out), units);
    else
        gbp_pdl::launch_pdl(gbp_pdl::on(gbp_pdl::kInk2), tp_expand_bf16_k, dim3((unsigned)grid_for(units)), dim3(256), 0, gb_stream(stream),
                            static_cast<const unsigned short*>(in), static_cast<float*>(out), units);
    return GB_CHECK_LAUNCH();
}
