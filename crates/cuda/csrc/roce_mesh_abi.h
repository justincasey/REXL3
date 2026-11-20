// REXL3's RoCE MESH sum (docs/ROCE_GATHER.md, the group form): the layout and records shared by the host shim (roce_mesh_shim.cu), the device
// side (roce_mesh_dev.cuh, roce_mesh.cu) and the Rust binding (src/roce_mesh.rs, which mirrors every struct here with #[repr(C)] and a size test).
//
// The pair transport (roce_abi.h) generalised to R ranks (2 to 8, decode-sized messages only): every rank sends the same message to every
// other rank over RDMA writes into a registered region, a flag after each piece on the same reliable-connected QP, and every rank then sums
// the R operands in rank order. One site (one stream issues every exchange, in the same order on every rank), two parities (the exchange's
// sequence & 1), no bulk path, no zero-copy.
//
// One registered region per rank (cudaHostAlloc Mapped, registered with ibv_reg_mr on every rail, never with IBV_ACCESS_RELAXED_ORDERING).
// Every rank builds the SAME layout from (ranks, cap), so an offset names the same place on every rank:
//
//   [0, 4096)                      header: abort word, the first error, the doorbell, the proxy's progress
//   [GB_MESH_RING_OFF, +64 * 64)   descriptor ring (GbMeshDesc), written by the GPU, read by this rank's proxy thread
//   [GB_MESH_FLAGS_OFF, ...)       flags (u64): slot (parity * ranks + source rank) * GB_MESH_PIECES + piece, written by the SOURCE's NIC:
//                                  (generation << 32) | sequence
//   [GB_MESH_SLOTS_OFF, ...)       message slots: (parity * ranks + rank) * cap bytes: rank r's message of exchange parity p
#pragma once
#include <stdint.h>

#define GB_MESH_VERSION 1u
#define GB_MESH_MAX_RAILS 2
#define GB_MESH_MAX_RANKS 8
#define GB_MESH_PIECES 2u              // pieces of one message (one a rail)
#define GB_MESH_HEADER_BYTES 4096u
#define GB_MESH_DESC_BYTES 64u
#define GB_MESH_RING_ENTRIES 64u
#define GB_MESH_RING_OFF 4096u
#define GB_MESH_FLAGS_OFF 8192u        // 2 parities * 8 ranks * 2 pieces * 8 bytes = 256 bytes, in a 4 KiB page
#define GB_MESH_SLOTS_OFF 16384u
#define GB_MESH_BLOB_BYTES 1024u

// header words (byte offsets inside the header page; each on its own 64-byte line)
#define GB_MESH_H_ABORT 64u      // u32: nonzero = abort; written by the host (abort()) and by a failing kernel, read by every spinning kernel
#define GB_MESH_H_ERROR 128u     // GbMeshError: the first error
#define GB_MESH_H_BELL 256u      // u32: the doorbell, the last ticket the GPU released
#define GB_MESH_H_PROXY 1024u    // GbMeshProxyStat

#define GB_MESH_E_TIMEOUT 1u     // a GPU wait passed its deadline: seq and the missing flag slot recorded
#define GB_MESH_E_ABORTED 2u
#define GB_MESH_E_CQ 3u          // a send completed with an error status: detail = wc status
#define GB_MESH_E_POST 4u        // ibv_post_send failed: detail = its return value
#define GB_MESH_E_DESC 5u        // a descriptor the proxy refused
#define GB_MESH_E_SQ 6u          // the send queue did not drain within the proxy's bound

// device control words (u32, device memory, GbMeshDev.ctl)
#define GB_MESH_C_TICKET 0u
#define GB_MESH_C_SEQ 1u         // the sequence of the last finished exchange
#define GB_MESH_C_ARRIVE 2u      // blocks that staged their share (published by the last)
#define GB_MESH_C_ELECT 3u       // the last sequence a poller block was elected for
#define GB_MESH_C_FINISH 4u      // blocks that finished (the last advances the sequence)
#define GB_MESH_C_READY 5u       // the sequence whose flags the poller has seen
#define GB_MESH_C_WORDS 16u

#ifdef __cplusplus
extern "C" {
#endif

// One send request: `bytes` from local region offset `src` to the SAME offset of every rank in `peers` (a bitmask of ranks), as `pieces`
// pieces of `piece_bytes` (the last one shorter), piece k on rail (rail0 + k) % rails, each followed on the same QP by an inline write of the
// flag value into the peer's flag slot `flag + k`.
typedef struct GbMeshDesc {
    uint64_t src;
    uint32_t bytes;
    uint32_t piece_bytes;
    uint32_t flag;          // first flag slot (the same on every peer: slot of (parity, this rank))
    uint32_t seq;           // the flag value's low word (the high word is the generation)
    uint16_t pieces;
    uint8_t rail0;
    uint8_t spare0;
    uint32_t peers;         // bitmask of destination ranks
    uint32_t pad[7];
    uint32_t ticket;        // last word, written last
} GbMeshDesc;

typedef struct GbMeshError {
    uint32_t code;
    uint32_t seq;
    uint32_t detail;
    uint32_t spare;
} GbMeshError;

typedef struct GbMeshProxyStat {
    uint64_t descs;
    uint64_t wrs;
    uint64_t completions;
    uint64_t max_sq;
    uint32_t running;
    uint32_t cpu;
} GbMeshProxyStat;

// What one rank tells the others (the side channel carries it as GB_MESH_BLOB_BYTES opaque bytes).
typedef struct GbMeshBlob {
    uint32_t magic;         // 'RXMS'
    uint32_t version;
    uint64_t region_addr;
    uint64_t region_bytes;
    uint64_t layout_hash;
    uint32_t nonce;
    uint32_t rails;
    uint32_t tclass;
    uint32_t ranks;
    uint32_t rank;
    uint32_t spare;
    struct {
        uint32_t rkey;
        uint32_t mtu;
        uint8_t gid[16];
        uint32_t qpn[GB_MESH_MAX_RANKS];   // [destination rank]: this rank's QP that talks to that rank
        uint32_t psn[GB_MESH_MAX_RANKS];
    } rail[GB_MESH_MAX_RAILS];
    uint8_t pad[GB_MESH_BLOB_BYTES - 56 - GB_MESH_MAX_RAILS * (4 + 4 + 16 + 8 * GB_MESH_MAX_RANKS)];
} GbMeshBlob;

typedef struct GbMeshOpen {
    void* region;
    uint64_t region_bytes;
    uint64_t layout_hash;
    const char* hcas;       // comma-separated device names, at most GB_MESH_MAX_RAILS
    int32_t gid_index;      // -1: find the RoCE v2 IPv4-mapped GID of each device in sysfs
    int32_t tclass;
    int32_t sq_depth;       // send queue depth per QP
    int32_t rank;
    int32_t ranks;
} GbMeshOpen;

// The host shim (roce_mesh_shim.cu). Every call returns 0 or a negative errno-like code with a message in `err`.
typedef struct GbMeshCtx GbMeshCtx;
int gb_mesh_available(char* err, int errlen);
int gb_mesh_open(const GbMeshOpen* o, GbMeshCtx** out, char* err, int errlen);
int gb_mesh_blob(GbMeshCtx* c, void* blob, int len);
// blobs: `ranks` blobs, index = rank (this rank's own is read for its nonce only).
int gb_mesh_connect(GbMeshCtx* c, const void* blobs, int blob_len, int n, uint64_t* generation, char* err, int errlen);
int gb_mesh_start(GbMeshCtx* c, int cpu, char* err, int errlen);
int gb_mesh_isolate(GbMeshCtx* c, char* err, int errlen);
void gb_mesh_stop(GbMeshCtx* c);
void gb_mesh_close(GbMeshCtx* c);
int gb_mesh_rails(const GbMeshCtx* c);

#ifdef __cplusplus
}
#endif
