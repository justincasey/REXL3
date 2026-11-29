// gb-nvcc:
// Element dtype conversions for the draft's quantised projections: the fp8 / fp4 weight kernels accumulate in fp32 and
// write fp16, while the draft's pipeline holds bf16 between layers (`glue::rmsnorm`, `dflash2::dynconv`, the attention
// prep all read bf16). One element per thread, round to nearest even, no workspace, no cross-element state: an element's
// bits depend on its own value alone (row invariance is trivial, determinism is exact).
#include "common.cuh"

namespace {

__global__ void f16_to_bf16_k(const uint16_t* __restrict__ in, uint16_t* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = __half2float(*reinterpret_cast<const __half*>(in + i));
    uint32_t b = __float_as_uint(v);
    // round to nearest even into bf16's 8 mantissa bits (the same rounding `f32_to_bf16` does on the host)
    const uint32_t lsb = (b >> 16) & 1u;
    b += 0x7FFFu + lsb;
    out[i] = static_cast<uint16_t>(b >> 16);
}

} // namespace

// out bf16 [n] <- in fp16 [n]
GB_EXPORT int gb_f16_to_bf16(const void* in, void* out, int n, void* stream) {
    if (n < 0 || !in || !out) return (int)cudaErrorInvalidValue;
    if (n == 0) return 0;
    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;
    f16_to_bf16_k<<<blocks, threads, 0, gb_stream(stream)>>>(static_cast<const uint16_t*>(in), static_cast<uint16_t*>(out), n);
    return GB_CHECK_LAUNCH();
}
