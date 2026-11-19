// Probe kernels for the programmatic-dependent-launch ordering test (tests/pdl_order.rs): a kernel launched with the PDL attribute after a
// cudaStreamWaitEvent or a memcpy must still not start before them. The engine's lane-mode prefill runs PDL kernels right after such a wait
// (the first conv of a lane half reads the all-reduce a comm stream produced).
#include "common.cuh"
#include "pdl.cuh"

namespace {

// spins `cycles` SM clocks, then stores v: a slow producer
__global__ void probe_store_kernel(volatile int* x, long long cycles, int v) {
    const long long t0 = clock64();
    while (clock64() - t0 < cycles) {
    }
    *x = v;
    __threadfence();
}

__global__ void probe_noop_kernel() {
    gbp_pdl::pdl_wait();
    gbp_pdl::pdl_trigger();
}

// copies what it finds in x to y, after the predecessor kernel (and nothing else) is known complete
__global__ void probe_read_kernel(const volatile int* x, int* y) {
    gbp_pdl::pdl_wait();
    gbp_pdl::pdl_trigger();
    *y = *x;
}

}  // namespace

GB_EXPORT int gb_pdl_probe_store(void* x, long long cycles, int v, void* stream) {
    probe_store_kernel<<<1, 1, 0, gb_stream(stream)>>>(static_cast<volatile int*>(x), cycles, v);
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_pdl_probe_noop(void* stream, int pdl) {
    gbp_pdl::launch_pdl(pdl != 0, probe_noop_kernel, dim3(1), dim3(1), 0, gb_stream(stream));
    return GB_CHECK_LAUNCH();
}

GB_EXPORT int gb_pdl_probe_read(const void* x, void* y, void* stream, int pdl) {
    gbp_pdl::launch_pdl(pdl != 0, probe_read_kernel, dim3(1), dim3(1), 0, gb_stream(stream), static_cast<const volatile int*>(x),
                        static_cast<int*>(y));
    return GB_CHECK_LAUNCH();
}
