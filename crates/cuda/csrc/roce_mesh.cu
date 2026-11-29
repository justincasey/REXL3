#include "common.cuh"
#include "roce_mesh_abi.h"

#include <stddef.h>
#include <stdint.h>

// REXL3's RoCE mesh sum (roce_mesh_abi.h): ONE kernel per collective. It stages this rank's operand into its message slot (the f32 values, or
// their bf16 high halves when every f32 is exactly a bf16: a rank's layer partial), publishes it (the last block to stage writes one descriptor;
// this rank's proxy thread RDMA-writes the slot into the same slot of every other rank's region, a flag after each piece), waits for every peer's
// flags, and writes the f32 sum of the R operands in RANK ORDER, `(((s0 + s1) + s2) + s3)`, over the operand in place. This rank's own operand
// is read from its own buffer (the same value as its slot's), the peers' from the region.
//
// Exactness: the same PTX add (add.rn.f32, no .ftz, no fma) in the same order as tp_oneshot.cu's one-shot sum, over the same f32 values (a bf16
// half is shifted back into the high half of an f32: every bit pattern round-trips), so the result is bit-identical to NCCL's one-shot of the f32
// operands. Over disjoint-support buffers (-0.0 filler) it is a copy of the owner's element in any order.
//
// Protocol and memory ordering as the pair transport (roce_dev.cuh): the producer's writes are released at system scope by the ticket store of
// the descriptor; a consumer polls the flag with ld.acquire.sys, one POLLER block (the first to arrive: it swaps the election word) polls the
// host memory the NIC writes and broadcasts the arrival through a device word, the others spin on that word; the peers' slots are read with
// plain loads after a barrier (never ld.global.nc / __ldg: the NIC writes this memory behind the non-coherent path's back). Slot reuse is safe
// because on every rank exchange t's sum precedes exchange t + 1's staging in stream order, and a peer cannot write parity p again before it has
// consumed exchange t, which needs this rank's message of t.

namespace {

typedef struct GbMeshDev {
    char* region;          // the region's device address (on a GB10 the host address itself)
    uint32_t* ctl;         // device memory: GB_MESH_C_WORDS words
    uint64_t gen_hi;       // generation << 32: the high word of every flag this rank waits for
    uint64_t timeout_ns;   // a wait gives up (records GB_MESH_E_TIMEOUT, raises abort) after this long
    uint64_t cap;          // bytes a slot
    uint32_t rails;
    uint32_t rank;
    uint32_t ranks;
    uint32_t stripe_min;   // a message of at least this many bytes is split over both rails
} GbMeshDev;

__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }

__device__ __forceinline__ uint64_t now() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ uint32_t ld_relaxed_sys(const volatile void* p) {
    uint32_t v;
    asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ uint64_t ld_acquire_sys64(const volatile void* p) {
    uint64_t v;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ float add_keep_denormals(float a, float b) {
    float r;
    asm volatile("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ char* slot(const GbMeshDev& d, uint32_t par, uint32_t rank) {
    return d.region + GB_MESH_SLOTS_OFF + ((uint64_t)par * d.ranks + rank) * d.cap;
}

__device__ __forceinline__ uint32_t flag_slot(const GbMeshDev& d, uint32_t par, uint32_t src) { return (par * d.ranks + src) * GB_MESH_PIECES; }

__device__ __forceinline__ bool aborted(const GbMeshDev& d) { return ld_relaxed_sys(d.region + GB_MESH_H_ABORT) != 0u; }

// The shape of a message of `bytes` at exchange `seq`: the same function on every rank, so a receiver knows which flags to wait for.
__device__ __forceinline__ void shape(const GbMeshDev& d, uint32_t seq, uint32_t bytes, uint32_t* pieces, uint32_t* piece_bytes, uint32_t* rail0) {
    if (d.rails > 1 && bytes >= d.stripe_min) {
        *pieces = 2;
        *piece_bytes = (((bytes + 1) / 2) + 63) & ~63u;
        *rail0 = 0;
    } else {
        *pieces = 1;
        *piece_bytes = bytes;
        *rail0 = d.rails > 1 ? seq % d.rails : 0;
    }
}

// Thread 0 of each block, after a __syncthreads: count this block in at GPU scope; true in the last block, which resets the counter.
__device__ __forceinline__ bool arrive(uint32_t* counter, uint32_t blocks) {
    if (blocks == 1) return true;
    uint32_t old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(counter) : "memory");
    if (old + 1u == blocks) {
        asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" ::"l"(counter), "r"(0u) : "memory");
        return true;
    }
    return false;
}

// One thread: put a descriptor in the ring and release its ticket at system scope (every write this thread has acquired is visible to the proxy
// and the NIC before the ticket), then the doorbell, relaxed.
__device__ __forceinline__ void post(const GbMeshDev& d, uint64_t src, uint32_t bytes, uint32_t piece_bytes, uint32_t pieces, uint32_t flag,
                                     uint32_t seq, uint32_t rail0, uint32_t peers) {
    const uint32_t t = atomicAdd(d.ctl + GB_MESH_C_TICKET, 1u) + 1u;
    uint4* e = reinterpret_cast<uint4*>(reinterpret_cast<GbMeshDesc*>(d.region + GB_MESH_RING_OFF) + (t & (GB_MESH_RING_ENTRIES - 1u)));
    e[0] = make_uint4((uint32_t)src, (uint32_t)(src >> 32), bytes, piece_bytes);
    e[1] = make_uint4(flag, seq, (pieces & 0xffffu) | ((rail0 & 0xffu) << 16), peers);
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(&reinterpret_cast<GbMeshDesc*>(e)->ticket), "r"(t) : "memory");
    asm volatile("st.relaxed.sys.global.u32 [%0], %1;" ::"l"(d.region + GB_MESH_H_BELL), "r"(t) : "memory");
}

__device__ __forceinline__ void fail(const GbMeshDev& d, uint32_t code, uint32_t seq, uint32_t detail) {
    GbMeshError* e = reinterpret_cast<GbMeshError*>(d.region + GB_MESH_H_ERROR);
    if (atomicCAS_system(&e->code, 0u, code) == 0u) {
        e->seq = seq;
        e->detail = detail;
    }
    __threadfence_system();
    atomicExch_system(reinterpret_cast<unsigned int*>(d.region + GB_MESH_H_ABORT), 1u);
}

// One thread: spin until incoming flag slot `slot` holds (generation << 32 | seq). 0 when it does, else an error code (recorded).
__device__ __forceinline__ uint32_t wait_slot(const GbMeshDev& d, uint32_t slot_index, uint32_t seq) {
    const volatile uint64_t* f = reinterpret_cast<const volatile uint64_t*>(d.region + GB_MESH_FLAGS_OFF) + slot_index;
    const uint64_t want = d.gen_hi | seq;
    if (ld_acquire_sys64(f) == want) return 0;
    const uint64_t t0 = now();
    for (uint32_t spins = 1;; ++spins) {
        if (ld_acquire_sys64(f) == want) return 0;
        if ((spins & 255u) == 0u) {
            if (aborted(d)) return GB_MESH_E_ABORTED;
            if (now() - t0 > d.timeout_ns) {
                fail(d, GB_MESH_E_TIMEOUT, seq, slot_index);
                return GB_MESH_E_TIMEOUT;
            }
        }
    }
}

__device__ __forceinline__ uint32_t wait_ready(const GbMeshDev& d, const uint32_t* w, uint32_t seq) {
    for (uint32_t spins = 1;; ++spins) {
        uint32_t v;
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(w) : "memory");
        if (v == seq) return 0;
        if ((spins & 255u) == 0u && aborted(d)) return GB_MESH_E_ABORTED;
    }
}

__device__ __forceinline__ void set_ready(uint32_t* w, uint32_t seq) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(w), "r"(seq) : "memory");
}

__device__ __forceinline__ float from_bf16(uint32_t h) { return __uint_as_float(h << 16); }

constexpr int kMaxRanks = GB_MESH_MAX_RANKS;

// WIRE 0: the operands cross as f32; WIRE 1: as the bf16 high halves of f32 values that are exactly bf16 (`check`: trap on a value that is not).
template <int WIRE>
__global__ void __launch_bounds__(512) mesh_sum_k(GbMeshDev d, float* io, uint32_t count, int check) {
    pdl_wait();
    const uint32_t seq = *(volatile uint32_t*)(d.ctl + GB_MESH_C_SEQ) + 1u;
    const uint32_t par = seq & 1u;
    const uint32_t bytes = count * (WIRE ? 2u : 4u);
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x, nth = gridDim.x * blockDim.x;
    const uint32_t blocks = gridDim.x;
    char* own = slot(d, par, d.rank);

    // ---- stage this rank's operand into its slot
    const float4* io4 = reinterpret_cast<const float4*>(io);
    if (WIRE) {
        uint4* o16 = reinterpret_cast<uint4*>(own);
        const uint32_t n8 = count / 8;
        for (uint32_t i = tid; i < n8; i += nth) {
            const float4 a = io4[2 * i], b = io4[2 * i + 1];
            const uint32_t w0 = __float_as_uint(a.x), w1 = __float_as_uint(a.y), w2 = __float_as_uint(a.z), w3 = __float_as_uint(a.w);
            const uint32_t w4 = __float_as_uint(b.x), w5 = __float_as_uint(b.y), w6 = __float_as_uint(b.z), w7 = __float_as_uint(b.w);
            if (check && ((w0 | w1 | w2 | w3 | w4 | w5 | w6 | w7) & 0xFFFFu) != 0) __trap();
            o16[i] = make_uint4((w0 >> 16) | (w1 & 0xFFFF0000u), (w2 >> 16) | (w3 & 0xFFFF0000u), (w4 >> 16) | (w5 & 0xFFFF0000u),
                                (w6 >> 16) | (w7 & 0xFFFF0000u));
        }
        unsigned short* o1 = reinterpret_cast<unsigned short*>(own);
        for (uint32_t j = n8 * 8 + tid; j < count; j += nth) {
            const uint32_t w = __float_as_uint(io[j]);
            if (check && (w & 0xFFFFu) != 0) __trap();
            o1[j] = (unsigned short)(w >> 16);
        }
    } else {
        float4* o4 = reinterpret_cast<float4*>(own);
        const uint32_t n4 = count / 4;
        for (uint32_t i = tid; i < n4; i += nth) o4[i] = io4[i];
        float* o1 = reinterpret_cast<float*>(own);
        for (uint32_t j = n4 * 4 + tid; j < count; j += nth) o1[j] = io[j];
    }
    __syncthreads();
    if (threadIdx.x == 0 && arrive(d.ctl + GB_MESH_C_ARRIVE, blocks)) {
        uint32_t pieces, piece, rail0;
        shape(d, seq, bytes, &pieces, &piece, &rail0);
        const uint32_t all = ((1u << d.ranks) - 1u) & ~(1u << d.rank);
        post(d, (uint64_t)(own - d.region), bytes, piece, pieces, flag_slot(d, par, d.rank), seq, rail0, all);
    }
    pdl_trigger();  // the next kernel of the stream may launch now (it waits in its own prologue)

    // ---- wait for every peer's message: one poller block polls the host memory, the others wait on a device word
    uint32_t pieces, piece, rail0;
    shape(d, seq, bytes, &pieces, &piece, &rail0);
    __shared__ int bad, poller;
    uint32_t* ready = d.ctl + GB_MESH_C_READY;
    if (threadIdx.x == 0) poller = blocks == 1 ? 1 : (atomicExch(d.ctl + GB_MESH_C_ELECT, seq) != seq);
    __syncthreads();
    if (poller) {
        if (threadIdx.x == 0) bad = 0;
        __syncthreads();
        const uint32_t peers = d.ranks - 1;
        for (uint32_t t = threadIdx.x; t < peers * pieces; t += blockDim.x) {
            const uint32_t i = t / pieces, k = t % pieces;
            const uint32_t src = i < d.rank ? i : i + 1;
            if (wait_slot(d, flag_slot(d, par, src) + k, seq) != 0u) bad = 1;
        }
        __syncthreads();
        if (threadIdx.x == 0 && blocks > 1 && !bad) set_ready(ready, seq);
    } else {
        if (threadIdx.x == 0) bad = wait_ready(d, ready, seq) != 0u;
        __syncthreads();
    }

    // ---- the sum in rank order over the operand in place
    if (!bad) {
        const char* peer[kMaxRanks];
#pragma unroll
        for (int r = 0; r < kMaxRanks; ++r) peer[r] = (r < (int)d.ranks) ? slot(d, par, r) : nullptr;
        if (WIRE) {
            float4* out4 = reinterpret_cast<float4*>(io);
            const uint32_t n8 = count / 8;
            for (uint32_t i = tid; i < n8; i += nth) {
                const float4 oa = io4[2 * i], ob = io4[2 * i + 1];
                uint4 v[kMaxRanks];
#pragma unroll
                for (int r = 0; r < kMaxRanks; ++r)
                    if (r < (int)d.ranks && r != (int)d.rank) v[r] = reinterpret_cast<const uint4*>(peer[r])[i];  // plain loads of NIC-written memory
                float acc[8];
#pragma unroll
                for (int r = 0; r < kMaxRanks; ++r) {
                    if (r >= (int)d.ranks) break;
                    float x[8];
                    if (r == (int)d.rank) {
                        x[0] = oa.x; x[1] = oa.y; x[2] = oa.z; x[3] = oa.w; x[4] = ob.x; x[5] = ob.y; x[6] = ob.z; x[7] = ob.w;
                    } else {
                        x[0] = from_bf16(v[r].x & 0xFFFFu); x[1] = from_bf16(v[r].x >> 16);
                        x[2] = from_bf16(v[r].y & 0xFFFFu); x[3] = from_bf16(v[r].y >> 16);
                        x[4] = from_bf16(v[r].z & 0xFFFFu); x[5] = from_bf16(v[r].z >> 16);
                        x[6] = from_bf16(v[r].w & 0xFFFFu); x[7] = from_bf16(v[r].w >> 16);
                    }
#pragma unroll
                    for (int e = 0; e < 8; ++e) acc[e] = r == 0 ? x[e] : add_keep_denormals(acc[e], x[e]);
                }
                out4[2 * i] = make_float4(acc[0], acc[1], acc[2], acc[3]);
                out4[2 * i + 1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
            }
            for (uint32_t j = n8 * 8 + tid; j < count; j += nth) {
                float acc = 0.f;
                for (int r = 0; r < (int)d.ranks; ++r) {
                    const float x = r == (int)d.rank ? io[j] : from_bf16(reinterpret_cast<const unsigned short*>(peer[r])[j]);
                    acc = r == 0 ? x : add_keep_denormals(acc, x);
                }
                io[j] = acc;
            }
        } else {
            float4* out4 = reinterpret_cast<float4*>(io);
            const uint32_t n4 = count / 4;
            for (uint32_t i = tid; i < n4; i += nth) {
                const float4 o = io4[i];
                float4 v[kMaxRanks];
#pragma unroll
                for (int r = 0; r < kMaxRanks; ++r)
                    if (r < (int)d.ranks && r != (int)d.rank) v[r] = reinterpret_cast<const float4*>(peer[r])[i];
                float4 acc = o;
#pragma unroll
                for (int r = 0; r < kMaxRanks; ++r) {
                    if (r >= (int)d.ranks) break;
                    const float4 x = r == (int)d.rank ? o : v[r];
                    if (r == 0) {
                        acc = x;
                    } else {
                        acc.x = add_keep_denormals(acc.x, x.x);
                        acc.y = add_keep_denormals(acc.y, x.y);
                        acc.z = add_keep_denormals(acc.z, x.z);
                        acc.w = add_keep_denormals(acc.w, x.w);
                    }
                }
                out4[i] = acc;
            }
            for (uint32_t j = n4 * 4 + tid; j < count; j += nth) {
                float acc = 0.f;
                for (int r = 0; r < (int)d.ranks; ++r) {
                    const float x = r == (int)d.rank ? io[j] : reinterpret_cast<const float*>(peer[r])[j];
                    acc = r == 0 ? x : add_keep_denormals(acc, x);
                }
                io[j] = acc;
            }
        }
    }
    // ---- the last block to finish advances the sequence (the next exchange uses the other parity)
    __syncthreads();
    if (threadIdx.x == 0 && arrive(d.ctl + GB_MESH_C_FINISH, blocks)) *(volatile uint32_t*)(d.ctl + GB_MESH_C_SEQ) = seq;
}

}  // namespace

// The collective on `stream`, launched with PDL: `io` (device memory, 16-byte aligned) holds `count` operands (f32; with wire_bf16 each exactly a
// bf16: `check` traps on one that is not) and receives their rank-order f32 sum in place. Every rank must issue the same sequence of collectives
// with the same counts and the same wire form. `d` is the Rust binding's GbMeshDev. Returns a cudaError_t.
extern "C" int gb_mesh_sum(const void* dev, void* io, unsigned count, int wire_bf16, int check, void* stream) {
    const GbMeshDev* d = static_cast<const GbMeshDev*>(dev);
    const uint64_t bytes = (uint64_t)count * (wire_bf16 ? 2u : 4u);
    if (count == 0 || bytes > d->cap || ((uintptr_t)io & 15u) != 0 || d->ranks < 2 || d->ranks > (uint32_t)kMaxRanks) return (int)cudaErrorInvalidValue;
    // one block per 16 KiB of wire bytes, at most 16: few enough to stay resident beside other work
    uint64_t want = (bytes + 16383) / 16384;
    want = want < 1 ? 1 : (want > 16 ? 16 : want);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)want);
    cfg.blockDim = dim3(512);
    cfg.stream = static_cast<cudaStream_t>(stream);
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    const cudaError_t e = wire_bf16 ? cudaLaunchKernelEx(&cfg, mesh_sum_k<1>, *d, static_cast<float*>(io), count, check)
                                    : cudaLaunchKernelEx(&cfg, mesh_sum_k<0>, *d, static_cast<float*>(io), count, check);
    return (int)e;
}

// sizeof of the records the Rust binding mirrors.
extern "C" int gb_mesh_abi(uint64_t* out, int n) {
    const uint64_t v[] = {sizeof(GbMeshDev), sizeof(GbMeshOpen), sizeof(GbMeshError), sizeof(GbMeshProxyStat), sizeof(GbMeshBlob), sizeof(GbMeshDesc)};
    const int k = (int)(sizeof v / sizeof v[0]);
    for (int i = 0; i < n && i < k; ++i) out[i] = v[i];
    return k;
}
