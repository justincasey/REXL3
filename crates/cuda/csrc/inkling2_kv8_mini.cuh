// The int8 KV page of the Inkling 2 attention layers at any KV head count (REXL3-original; the quantiser and the exponent range are the
// ones of the Nemotron page, nemotron_kv8.cuh, which is shared with another family and stays hard-wired at 2 heads).
//
// Page layout (one layer's K, or its V; 256 tokens): int8 values `[256 tokens][NKV kv heads][128]`, then one signed exponent byte per
// (token, kv head) `[256][NKV]`. A value is `q * 2^e`, q in [-127, 127]; the scale is per (token, kv head) and a power of two, so a
// token's bytes depend on its own K (or V) only (decode == prefill, chunked == whole) and `q * 2^e` is exact in bf16.
//   NKV = 2 (the Small, one tensor-parallel rank): 65,536 + 512 = 66,048 bytes, equal to nemotron_kv8.cuh's page (static_assert below).
//   NKV = 8 (the Mini, one rank):                  262,144 + 2,048 = 264,192 bytes a K page and again for V: 528,384 bytes a layer page,
//   16,512 bytes a token over the 8 global visits (the memory-fit notes, crates/model/src/families/inkling2_loop/memory.rs).
// Quantiser: e is the smallest exponent with amax(row of the head) / 2^e <= 127 (127 = 1.984375 x 2^6), clamped to [-24, 8]; q =
// rint(x * 2^-e) (nearest-even; x * 2^-e is exact), saturated to +-127. A row of zeros gets e = -24 and zero bytes.
#pragma once
#include <stdint.h>

namespace kv8m {

constexpr int PAGE_TOKENS = 256, D = 128;
constexpr int I8_EMIN = -24, I8_EMAX = 8;

// The layout of one K (or V) page at NKV kv heads.
template <int NKV>
struct Page {
    static constexpr int ROW = NKV * D;                       // int8 bytes a token
    static constexpr int DATA_BYTES = PAGE_TOKENS * ROW;      // 65,536 at 2 heads, 262,144 at 8
    static constexpr int EXP_OFF = DATA_BYTES;                // the exponents follow the values
    static constexpr int PAGE_BYTES = DATA_BYTES + PAGE_TOKENS * NKV;  // 66,048 at 2 heads, 264,192 at 8
    static_assert(PAGE_BYTES % 16 == 0, "pages stay 16-byte aligned for cp.async");
};
static_assert(Page<2>::PAGE_BYTES == 66048 && Page<2>::EXP_OFF == 65536, "the Small's page is the Nemotron page");
static_assert(Page<8>::PAGE_BYTES == 264192 && Page<8>::EXP_OFF == 262144, "the Mini's page (docs/FIT.md)");

__device__ __forceinline__ float pow2(int e) { return __int_as_float((127 + e) << 23); }

__device__ __forceinline__ int exponent_i8(float amax) {
    const uint32_t b = __float_as_uint(amax);
    const int E = (int)((b >> 23) & 0xffu) - 127;
    const int e = ((b & 0x7fffffu) <= 0x7e0000u) ? E - 6 : E - 5;
    return min(max(e, I8_EMIN), I8_EMAX);
}

__device__ __forceinline__ uint8_t quant_i8(float x, int e) {
    const float q = fminf(fmaxf(rintf(x * pow2(-e)), -127.f), 127.f);
    return (uint8_t)(int8_t)(int)q;
}

}  // namespace kv8m
