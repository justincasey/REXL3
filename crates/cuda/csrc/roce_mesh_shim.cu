// gb-nvcc: -Xcompiler -mno-outline-atomics
// The host side of REXL3's RoCE mesh sum (roce_mesh_abi.h): libibverbs opened at run time, one reliable-connected QP per (rail, peer rank),
// and the proxy thread that turns GPU-written descriptors into RDMA writes to every peer of the descriptor's mask. The pair transport's
// shim (roce_shim.cu) generalised to R ranks; the protocol around the writes (ticketed descriptor ring, doorbell the proxy spins on, flag
// after each piece on the same QP, selective signaling, fail-stop errors in the region's header) is the same.
//
// Host code only (nvcc hands it to the host compiler); a build host without <infiniband/verbs.h> compiles the stubs at the bottom.
#include "roce_mesh_abi.h"

#include <errno.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void gb_mesh_fail(char* err, int errlen, const char* fmt, ...) {
    if (!err || errlen <= 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, (size_t)errlen, fmt, ap);
    va_end(ap);
}

static_assert(sizeof(GbMeshDesc) == GB_MESH_DESC_BYTES, "a descriptor is one 64-byte line");
static_assert(offsetof(GbMeshDesc, ticket) == 60, "the ticket is the last word");
static_assert(offsetof(GbMeshDesc, bytes) == 8 && offsetof(GbMeshDesc, flag) == 16 && offsetof(GbMeshDesc, seq) == 20 &&
                  offsetof(GbMeshDesc, pieces) == 24 && offsetof(GbMeshDesc, rail0) == 26 && offsetof(GbMeshDesc, peers) == 28,
              "the descriptor layout roce_mesh_dev.cuh writes as 16-byte stores");
static_assert(sizeof(GbMeshBlob) == GB_MESH_BLOB_BYTES, "the blob is GB_MESH_BLOB_BYTES");

#if __has_include(<infiniband/verbs.h>)
#include <infiniband/verbs.h>
#include <dlfcn.h>
#include <pthread.h>
#include <dirent.h>
#include <sched.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#include <atomic>

namespace {

struct Verbs {
    void* lib = nullptr;
    ibv_device** (*get_device_list)(int*);
    void (*free_device_list)(ibv_device**);
    const char* (*get_device_name)(ibv_device*);
    ibv_context* (*open_device)(ibv_device*);
    int (*close_device)(ibv_context*);
    int (*query_port)(ibv_context*, uint8_t, ibv_port_attr*);
    int (*query_gid)(ibv_context*, uint8_t, int, ibv_gid*);
    ibv_pd* (*alloc_pd)(ibv_context*);
    int (*dealloc_pd)(ibv_pd*);
    ibv_mr* (*reg_mr)(ibv_pd*, void*, size_t, int);
    int (*dereg_mr)(ibv_mr*);
    ibv_cq* (*create_cq)(ibv_context*, int, void*, ibv_comp_channel*, int);
    int (*destroy_cq)(ibv_cq*);
    ibv_qp* (*create_qp)(ibv_pd*, ibv_qp_init_attr*);
    int (*destroy_qp)(ibv_qp*);
    int (*modify_qp)(ibv_qp*, ibv_qp_attr*, int);
};

template <class T>
bool sym(void* lib, const char* name, T* out) {
    *out = reinterpret_cast<T>(dlsym(lib, name));
    return *out != nullptr;
}

const Verbs* verbs(char* err, int errlen) {
    static Verbs v;
    static int state = 0;  // 0 not tried, 1 loaded, -1 failed
    static char why[256];
    static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_lock(&mu);
    if (state == 0) {
        v.lib = dlopen("libibverbs.so.1", RTLD_NOW | RTLD_LOCAL);
        bool ok = v.lib != nullptr;
        if (!ok) snprintf(why, sizeof why, "dlopen(libibverbs.so.1): %s", dlerror());
#define GB_SYM(f)                                                     \
    if (ok && !sym(v.lib, "ibv_" #f, &v.f)) {                          \
        snprintf(why, sizeof why, "libibverbs.so.1 lacks ibv_%s", #f); \
        ok = false;                                                   \
    }
        GB_SYM(get_device_list)
        GB_SYM(free_device_list)
        GB_SYM(get_device_name)
        GB_SYM(open_device)
        GB_SYM(close_device)
        GB_SYM(query_port)
        GB_SYM(query_gid)
        GB_SYM(alloc_pd)
        GB_SYM(dealloc_pd)
        GB_SYM(reg_mr)
        GB_SYM(dereg_mr)
        GB_SYM(create_cq)
        GB_SYM(destroy_cq)
        GB_SYM(create_qp)
        GB_SYM(destroy_qp)
        GB_SYM(modify_qp)
#undef GB_SYM
        state = ok ? 1 : -1;
    }
    pthread_mutex_unlock(&mu);
    if (state != 1) {
        gb_mesh_fail(err, errlen, "%s", why);
        return nullptr;
    }
    return &v;
}

constexpr int kSignalEvery = 32;  // one signaled work request in this many per QP (it retires the ones before it)

struct Qp {
    ibv_qp* qp = nullptr;
    uint32_t psn = 0;
    uint32_t unsignaled = 0;   // work requests since the last signaled one
    uint32_t outstanding = 0;  // work requests posted and not yet retired
};

struct Rail {
    char name[64] = {0};
    ibv_context* ctx = nullptr;
    ibv_pd* pd = nullptr;
    ibv_mr* mr = nullptr;
    ibv_cq* cq = nullptr;
    Qp q[GB_MESH_MAX_RANKS];          // [destination rank]
    uint32_t peer_rkey[GB_MESH_MAX_RANKS] = {0};
    int gid_index = -1;
    ibv_gid gid;
    ibv_mtu mtu = IBV_MTU_4096;
};

}  // namespace

struct GbMeshCtx {
    const Verbs* v = nullptr;
    GbMeshOpen o;
    char hcas[256];
    Rail rail[GB_MESH_MAX_RAILS];
    int rails = 0;
    uint32_t nonce = 0;
    uint64_t peer_addr[GB_MESH_MAX_RANKS] = {0};
    uint64_t generation = 0;  // (generation << 32)
    bool connected = false;
    pthread_t thread;
    bool thread_live = false;
    std::atomic<int> run{0};
    int cpu = -1;
    std::atomic<long> proxy_tid{0};
};

namespace {

char* base(GbMeshCtx* c) { return static_cast<char*>(c->o.region); }
volatile uint32_t* abort_word(GbMeshCtx* c) { return reinterpret_cast<volatile uint32_t*>(base(c) + GB_MESH_H_ABORT); }
GbMeshProxyStat* stat(GbMeshCtx* c) { return reinterpret_cast<GbMeshProxyStat*>(base(c) + GB_MESH_H_PROXY); }

void record_error(GbMeshCtx* c, uint32_t code, uint32_t seq, uint32_t detail) {
    GbMeshError* e = reinterpret_cast<GbMeshError*>(base(c) + GB_MESH_H_ERROR);
    uint32_t zero = 0;
    if (__atomic_compare_exchange_n(&e->code, &zero, code, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
        e->seq = seq;
        __atomic_store_n(&e->detail, detail, __ATOMIC_RELEASE);
    }
    __atomic_store_n(abort_word(c), 1u, __ATOMIC_RELEASE);
}

int find_gid_index(const char* dev) {
    for (int i = 0; i < 64; ++i) {
        char p[256], t[64] = {0}, g[64] = {0};
        snprintf(p, sizeof p, "/sys/class/infiniband/%s/ports/1/gid_attrs/types/%d", dev, i);
        FILE* f = fopen(p, "r");
        if (!f) continue;
        size_t n = fread(t, 1, sizeof t - 1, f);
        fclose(f);
        if (n == 0 || strncmp(t, "RoCE v2", 7) != 0) continue;
        snprintf(p, sizeof p, "/sys/class/infiniband/%s/ports/1/gids/%d", dev, i);
        f = fopen(p, "r");
        if (!f) continue;
        n = fread(g, 1, sizeof g - 1, f);
        fclose(f);
        if (n >= 30 && strncmp(g, "0000:0000:0000:0000:0000:ffff:", 30) == 0) return i;
    }
    return -1;
}

void close_rail(const Verbs* v, Rail& r) {
    for (Qp& q : r.q)
        if (q.qp) {
            v->destroy_qp(q.qp);
            q.qp = nullptr;
        }
    if (r.cq) v->destroy_cq(r.cq);
    if (r.mr) v->dereg_mr(r.mr);
    if (r.pd) v->dealloc_pd(r.pd);
    if (r.ctx) v->close_device(r.ctx);
    r.cq = nullptr;
    r.mr = nullptr;
    r.pd = nullptr;
    r.ctx = nullptr;
}

int open_rail(GbMeshCtx* c, Rail& r, const char* name, char* err, int errlen) {
    const Verbs* v = c->v;
    snprintf(r.name, sizeof r.name, "%s", name);
    int n = 0;
    ibv_device** list = v->get_device_list(&n);
    if (!list) {
        gb_mesh_fail(err, errlen, "ibv_get_device_list: %s", strerror(errno));
        return -ENODEV;
    }
    for (int i = 0; i < n && !r.ctx; ++i)
        if (strcmp(v->get_device_name(list[i]), name) == 0) r.ctx = v->open_device(list[i]);
    v->free_device_list(list);
    if (!r.ctx) {
        gb_mesh_fail(err, errlen, "RDMA device %s not found or not openable", name);
        return -ENODEV;
    }
    ibv_port_attr pa;
    memset(&pa, 0, sizeof pa);
    if (v->query_port(r.ctx, 1, &pa) != 0 || pa.state != IBV_PORT_ACTIVE) {
        gb_mesh_fail(err, errlen, "%s port 1 is not active", name);
        return -ENODEV;
    }
    r.mtu = pa.active_mtu;
    r.gid_index = c->o.gid_index >= 0 ? c->o.gid_index : find_gid_index(name);
    if (r.gid_index < 0 || v->query_gid(r.ctx, 1, r.gid_index, &r.gid) != 0) {
        gb_mesh_fail(err, errlen, "%s: no RoCE v2 IPv4-mapped GID (set REXL3_ROCE_GID_INDEX)", name);
        return -ENODEV;
    }
    r.pd = v->alloc_pd(r.ctx);
    if (!r.pd) {
        gb_mesh_fail(err, errlen, "%s: ibv_alloc_pd failed", name);
        return -ENOMEM;
    }
    // NEVER IBV_ACCESS_RELAXED_ORDERING: flag-after-data needs the NIC to place one QP's writes in order
    r.mr = v->reg_mr(r.pd, c->o.region, (size_t)c->o.region_bytes, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
    if (!r.mr) {
        const int e = errno;
        struct rlimit rl;
        getrlimit(RLIMIT_MEMLOCK, &rl);
        gb_mesh_fail(err, errlen, "%s: ibv_reg_mr of the %llu-byte region failed: %s (RLIMIT_MEMLOCK soft %lld, hard %lld bytes)", name,
                     (unsigned long long)c->o.region_bytes, strerror(e), (long long)rl.rlim_cur, (long long)rl.rlim_max);
        return -ENOMEM;
    }
    r.cq = v->create_cq(r.ctx, 4 * c->o.sq_depth * c->o.ranks, nullptr, nullptr, 0);
    if (!r.cq) {
        gb_mesh_fail(err, errlen, "%s: ibv_create_cq failed", name);
        return -ENOMEM;
    }
    for (int p = 0; p < c->o.ranks; ++p) {
        if (p == c->o.rank) continue;
        ibv_qp_init_attr a;
        memset(&a, 0, sizeof a);
        a.send_cq = r.cq;
        a.recv_cq = r.cq;
        a.qp_type = IBV_QPT_RC;
        a.sq_sig_all = 0;
        a.cap.max_send_wr = (uint32_t)c->o.sq_depth;
        a.cap.max_recv_wr = 1;
        a.cap.max_send_sge = 1;
        a.cap.max_recv_sge = 1;
        a.cap.max_inline_data = 32;
        r.q[p].qp = v->create_qp(r.pd, &a);
        if (!r.q[p].qp) {
            gb_mesh_fail(err, errlen, "%s: ibv_create_qp failed: %s", name, strerror(errno));
            return -ENOMEM;
        }
        ibv_qp_attr q;
        memset(&q, 0, sizeof q);
        q.qp_state = IBV_QPS_INIT;
        q.port_num = 1;
        q.pkey_index = 0;
        q.qp_access_flags = IBV_ACCESS_REMOTE_WRITE;
        if (v->modify_qp(r.q[p].qp, &q, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) {
            gb_mesh_fail(err, errlen, "%s: QP to INIT failed: %s", name, strerror(errno));
            return -EIO;
        }
        r.q[p].psn = (uint32_t)(lrand48() & 0xffffff);
    }
    return 0;
}

// Retire completions on one rail. A failed one is recorded (fail-stop) and returns nonzero.
int drain(GbMeshCtx* c, Rail& r) {
    ibv_wc wc[16];
    const int n = ibv_poll_cq(r.cq, 16, wc);
    if (n < 0) {
        record_error(c, GB_MESH_E_CQ, 0, 0xffffu);
        return -1;
    }
    for (int i = 0; i < n; ++i) {
        if (wc[i].status != IBV_WC_SUCCESS) {
            record_error(c, GB_MESH_E_CQ, (uint32_t)(wc[i].wr_id & 0xffffffffu), (uint32_t)wc[i].status);
            return -1;
        }
        Qp& q = r.q[(wc[i].wr_id >> 56) & 7];
        q.outstanding = q.outstanding > (uint32_t)kSignalEvery ? q.outstanding - kSignalEvery : 0;
        stat(c)->completions++;
    }
    return 0;
}

int make_room(GbMeshCtx* c, Rail& r, Qp& q, uint32_t need) {
    for (uint64_t spins = 0; q.outstanding + need > (uint32_t)c->o.sq_depth - 2; ++spins) {
        if (drain(c, r)) return -1;
        if (spins > 200000000ull || __atomic_load_n(abort_word(c), __ATOMIC_ACQUIRE)) {
            record_error(c, GB_MESH_E_SQ, 0, q.outstanding);
            return -1;
        }
    }
    return 0;
}

// Post one descriptor to every peer of its mask: per (rail, peer) ONE chain of [data piece, inline flag] pairs.
int post_desc(GbMeshCtx* c, const GbMeshDesc& d) {
    const uint64_t region = c->o.region_bytes;
    if (d.bytes == 0 || d.pieces == 0 || d.pieces > GB_MESH_PIECES || d.src > region - d.bytes || d.piece_bytes == 0 ||
        (uint64_t)d.pieces * d.piece_bytes < d.bytes || d.flag + d.pieces > 2u * GB_MESH_MAX_RANKS * GB_MESH_PIECES ||
        (d.peers & ~((1u << c->o.ranks) - 1u)) != 0) {
        record_error(c, GB_MESH_E_DESC, d.seq, d.ticket);
        return -1;
    }
    const uint64_t flags_off = GB_MESH_FLAGS_OFF;
    for (int r = 0; r < c->rails; ++r) {
        Rail& rail = c->rail[r];
        for (int p = 0; p < c->o.ranks; ++p) {
            if (p == c->o.rank || !(d.peers & (1u << p))) continue;
            ibv_send_wr wr[2 * GB_MESH_PIECES];
            ibv_sge sge[2 * GB_MESH_PIECES];
            uint64_t fv[GB_MESH_PIECES];
            int n = 0, nf = 0;
            uint64_t off = 0;
            for (uint32_t k = 0; k < d.pieces && off < d.bytes; ++k) {
                const uint64_t len = d.bytes - off < d.piece_bytes ? d.bytes - off : d.piece_bytes;
                if ((int)((d.rail0 + k) % (uint32_t)c->rails) == r) {
                    ibv_sge& s = sge[n];
                    s.addr = (uint64_t)(uintptr_t)c->o.region + d.src + off;
                    s.length = (uint32_t)len;
                    s.lkey = rail.mr->lkey;
                    ibv_send_wr& w = wr[n];
                    memset(&w, 0, sizeof w);
                    w.wr_id = ((uint64_t)p << 56) | ((uint64_t)(d.flag + k) << 32) | d.seq;
                    w.sg_list = &s;
                    w.num_sge = 1;
                    w.opcode = IBV_WR_RDMA_WRITE;
                    w.wr.rdma.remote_addr = c->peer_addr[p] + d.src + off;
                    w.wr.rdma.rkey = rail.peer_rkey[p];
                    n++;
                    uint64_t& f = fv[nf++];
                    f = c->generation | d.seq;
                    ibv_sge& fs = sge[n];
                    fs.addr = (uint64_t)(uintptr_t)&f;
                    fs.length = 8;
                    fs.lkey = 0;
                    ibv_send_wr& fw = wr[n];
                    memset(&fw, 0, sizeof fw);
                    fw.wr_id = w.wr_id;
                    fw.sg_list = &fs;
                    fw.num_sge = 1;
                    fw.opcode = IBV_WR_RDMA_WRITE;
                    fw.send_flags = IBV_SEND_INLINE;
                    fw.wr.rdma.remote_addr = c->peer_addr[p] + flags_off + 8ull * (d.flag + k);
                    fw.wr.rdma.rkey = rail.peer_rkey[p];
                    n++;
                }
                off += len;
            }
            if (n == 0) continue;
            Qp& q = rail.q[p];
            if (make_room(c, rail, q, (uint32_t)n)) return -1;
            for (int i = 0; i < n; ++i) {
                wr[i].next = i + 1 < n ? &wr[i + 1] : nullptr;
                if (++q.unsignaled >= (uint32_t)kSignalEvery) {
                    q.unsignaled = 0;
                    wr[i].send_flags |= IBV_SEND_SIGNALED;
                }
            }
            ibv_send_wr* bad = nullptr;
            const int rc = ibv_post_send(q.qp, &wr[0], &bad);
            if (rc != 0) {
                record_error(c, GB_MESH_E_POST, d.seq, (uint32_t)rc);
                return -1;
            }
            q.outstanding += (uint32_t)n;
            if (q.outstanding > stat(c)->max_sq) stat(c)->max_sq = q.outstanding;
            stat(c)->wrs += (uint64_t)n;
        }
    }
    stat(c)->descs++;
    return 0;
}

// The proxy: spins on the doorbell; posts entries in ticket order; retires completions while idle. It never naps.
void* proxy_main(void* arg) {
    GbMeshCtx* c = static_cast<GbMeshCtx*>(arg);
    if (c->cpu >= 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(c->cpu, &set);
        if (pthread_setaffinity_np(pthread_self(), sizeof set, &set) != 0) c->cpu = -1;
    }
    stat(c)->cpu = (uint32_t)c->cpu;
    c->proxy_tid.store((long)syscall(SYS_gettid));
    __atomic_store_n(&stat(c)->running, 1u, __ATOMIC_RELEASE);
    GbMeshDesc* ring = reinterpret_cast<GbMeshDesc*>(base(c) + GB_MESH_RING_OFF);
    const volatile uint32_t* bell = reinterpret_cast<const volatile uint32_t*>(base(c) + GB_MESH_H_BELL);
    const uint32_t mask = GB_MESH_RING_ENTRIES - 1;
    uint32_t expect = 1, newest = 0, last_bell = 0, idle = 0;
    while (c->run.load(std::memory_order_relaxed)) {
        const uint32_t b = __atomic_load_n(bell, __ATOMIC_ACQUIRE);
        if (b != last_bell) {
            last_bell = b;
            if ((int32_t)(b - newest) > 0) newest = b;
        }
        bool any = false;
        while ((int32_t)(newest - expect) >= 0 || (idle & 4095u) == 4095u) {
            GbMeshDesc* e = &ring[expect & mask];
            if (__atomic_load_n(&e->ticket, __ATOMIC_ACQUIRE) != expect) break;
            GbMeshDesc d = *e;  // after the acquire: every field the GPU wrote before its release
            if (post_desc(c, d)) {
                c->run.store(0);
                break;
            }
            if ((int32_t)(expect - newest) >= 0) newest = expect;
            ++expect;
            any = true;
            idle = 0;
        }
        if (any) continue;
        if ((++idle & 31u) == 0) {
            bool bad = false;
            for (int r = 0; r < c->rails; ++r) bad = bad || drain(c, c->rail[r]) != 0;
            if (bad || __atomic_load_n(abort_word(c), __ATOMIC_ACQUIRE)) break;
        }
    }
    __atomic_store_n(&stat(c)->running, 0u, __ATOMIC_RELEASE);
    return nullptr;
}

}  // namespace

extern "C" {

int gb_mesh_available(char* err, int errlen) { return verbs(err, errlen) ? 0 : -ENOSYS; }

int gb_mesh_rails(const GbMeshCtx* c) { return c ? c->rails : 0; }

int gb_mesh_open(const GbMeshOpen* o, GbMeshCtx** out, char* err, int errlen) {
    *out = nullptr;
    const Verbs* v = verbs(err, errlen);
    if (!v) return -ENOSYS;
    if (!o->region || o->region_bytes < GB_MESH_SLOTS_OFF || o->ranks < 2 || o->ranks > GB_MESH_MAX_RANKS || o->rank < 0 ||
        o->rank >= o->ranks || o->sq_depth < 16) {
        gb_mesh_fail(err, errlen, "gb_mesh_open: inconsistent arguments");
        return -EINVAL;
    }
    GbMeshCtx* c = new GbMeshCtx();
    c->v = v;
    c->o = *o;
    snprintf(c->hcas, sizeof c->hcas, "%s", o->hcas ? o->hcas : "");
    c->o.hcas = c->hcas;
    srand48((long)time(nullptr) ^ (long)getpid() ^ ((long)o->rank << 20));
    c->nonce = (uint32_t)lrand48() | 1u;
    char names[256];
    snprintf(names, sizeof names, "%s", c->hcas);
    for (char *save = nullptr, *tok = strtok_r(names, ",", &save); tok; tok = strtok_r(nullptr, ",", &save)) {
        while (*tok == ' ' || *tok == '=' || *tok == '^') ++tok;
        char* colon = strchr(tok, ':');
        if (colon) *colon = 0;
        if (!*tok) continue;
        if (c->rails == GB_MESH_MAX_RAILS) break;
        const int rc = open_rail(c, c->rail[c->rails], tok, err, errlen);
        c->rails++;
        if (rc != 0) {
            gb_mesh_close(c);
            return rc;
        }
    }
    if (c->rails == 0) {
        gb_mesh_fail(err, errlen, "no RDMA device named (REXL3_ROCE_HCA / NCCL_IB_HCA is empty)");
        gb_mesh_close(c);
        return -ENODEV;
    }
    *out = c;
    return 0;
}

int gb_mesh_blob(GbMeshCtx* c, void* blob, int len) {
    if (len < (int)sizeof(GbMeshBlob)) return -EINVAL;
    GbMeshBlob b;
    memset(&b, 0, sizeof b);
    b.magic = 0x534d5852u;  // "RXMS"
    b.version = GB_MESH_VERSION;
    b.region_addr = (uint64_t)(uintptr_t)c->o.region;
    b.region_bytes = c->o.region_bytes;
    b.layout_hash = c->o.layout_hash;
    b.nonce = c->nonce;
    b.rails = (uint32_t)c->rails;
    b.tclass = (uint32_t)c->o.tclass;
    b.ranks = (uint32_t)c->o.ranks;
    b.rank = (uint32_t)c->o.rank;
    for (int r = 0; r < c->rails; ++r) {
        b.rail[r].rkey = c->rail[r].mr->rkey;
        memcpy(b.rail[r].gid, c->rail[r].gid.raw, 16);
        b.rail[r].mtu = (uint32_t)c->rail[r].mtu;
        for (int p = 0; p < c->o.ranks; ++p) {
            if (p == c->o.rank) continue;
            b.rail[r].qpn[p] = c->rail[r].q[p].qp->qp_num;
            b.rail[r].psn[p] = c->rail[r].q[p].psn;
        }
    }
    memcpy(blob, &b, sizeof b);
    return (int)sizeof b;
}

int gb_mesh_connect(GbMeshCtx* c, const void* blobs, int blob_len, int n, uint64_t* generation, char* err, int errlen) {
    if (blob_len < (int)sizeof(GbMeshBlob) || n != c->o.ranks) {
        gb_mesh_fail(err, errlen, "connect: %d blobs of %d bytes, expected %d of %d", n, blob_len, c->o.ranks, (int)sizeof(GbMeshBlob));
        return -EINVAL;
    }
    uint32_t gen = 0;
    GbMeshBlob peers[GB_MESH_MAX_RANKS];
    for (int p = 0; p < n; ++p) {
        memcpy(&peers[p], static_cast<const char*>(blobs) + (size_t)p * blob_len, sizeof(GbMeshBlob));
        const GbMeshBlob& b = peers[p];
        if (b.magic != 0x534d5852u || b.version != GB_MESH_VERSION) {
            gb_mesh_fail(err, errlen, "rank %d runs another transport build (magic %08x version %u)", p, b.magic, b.version);
            return -EPROTO;
        }
        if (b.layout_hash != c->o.layout_hash || b.region_bytes != c->o.region_bytes || (int)b.ranks != c->o.ranks ||
            (int)b.rank != p) {
            gb_mesh_fail(err, errlen, "rank %d's region layout or rank count differs (hash %016llx vs %016llx, %llu vs %llu bytes)", p,
                         (unsigned long long)b.layout_hash, (unsigned long long)c->o.layout_hash, (unsigned long long)b.region_bytes,
                         (unsigned long long)c->o.region_bytes);
            return -EPROTO;
        }
        if ((int)b.rails != c->rails || (int)b.tclass != c->o.tclass) {
            gb_mesh_fail(err, errlen, "rank %d has %u rails with traffic class %u, this rank %d with %d", p, b.rails, b.tclass, c->rails,
                         c->o.tclass);
            return -EPROTO;
        }
        gen ^= b.nonce;
    }
    gen |= 1u;  // every rank folds the same nonces in the same way: a flag of an earlier communicator never equals one of this one
    c->generation = (uint64_t)gen << 32;
    *generation = gen;
    for (int p = 0; p < n; ++p) {
        if (p == c->o.rank) continue;
        c->peer_addr[p] = peers[p].region_addr;
        for (int r = 0; r < c->rails; ++r) {
            Rail& rail = c->rail[r];
            rail.peer_rkey[p] = peers[p].rail[r].rkey;
            const ibv_mtu mtu = (ibv_mtu)(peers[p].rail[r].mtu < (uint32_t)rail.mtu ? peers[p].rail[r].mtu : (uint32_t)rail.mtu);
            ibv_qp_attr q;
            memset(&q, 0, sizeof q);
            q.qp_state = IBV_QPS_RTR;
            q.path_mtu = mtu;
            q.dest_qp_num = peers[p].rail[r].qpn[c->o.rank];
            q.rq_psn = peers[p].rail[r].psn[c->o.rank];
            q.max_dest_rd_atomic = 1;
            q.min_rnr_timer = 12;
            q.ah_attr.is_global = 1;
            q.ah_attr.port_num = 1;
            memcpy(q.ah_attr.grh.dgid.raw, peers[p].rail[r].gid, 16);
            q.ah_attr.grh.sgid_index = (uint8_t)rail.gid_index;
            q.ah_attr.grh.hop_limit = 64;
            q.ah_attr.grh.traffic_class = (uint8_t)c->o.tclass;
            if (c->v->modify_qp(rail.q[p].qp, &q,
                                IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC |
                                    IBV_QP_MIN_RNR_TIMER) != 0) {
                gb_mesh_fail(err, errlen, "%s: QP to rank %d to RTR failed: %s", rail.name, p, strerror(errno));
                return -EIO;
            }
            memset(&q, 0, sizeof q);
            q.qp_state = IBV_QPS_RTS;
            q.timeout = 14;  // 4.096 us x 2^14 = 67 ms per try; 7 tries: a lost peer surfaces as a CQ error in about 0.5 s
            q.retry_cnt = 7;
            q.rnr_retry = 7;
            q.sq_psn = rail.q[p].psn;
            q.max_rd_atomic = 1;
            if (c->v->modify_qp(rail.q[p].qp, &q,
                                IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN |
                                    IBV_QP_MAX_QP_RD_ATOMIC) != 0) {
                gb_mesh_fail(err, errlen, "%s: QP to rank %d to RTS failed: %s", rail.name, p, strerror(errno));
                return -EIO;
            }
        }
    }
    c->connected = true;
    return 0;
}

int gb_mesh_start(GbMeshCtx* c, int cpu, char* err, int errlen) {
    if (!c->connected) {
        gb_mesh_fail(err, errlen, "gb_mesh_start before gb_mesh_connect");
        return -EINVAL;
    }
    if (c->thread_live) return 0;
    c->cpu = cpu;
    c->run.store(1);
    if (pthread_create(&c->thread, nullptr, proxy_main, c) != 0) {
        c->run.store(0);
        gb_mesh_fail(err, errlen, "pthread_create: %s", strerror(errno));
        return -EAGAIN;
    }
    c->thread_live = true;
    for (int i = 0; i < 2000 && !__atomic_load_n(&stat(c)->running, __ATOMIC_ACQUIRE); ++i) usleep(500);
    return 0;
}

// Keep the proxy's core to the proxy: every OTHER thread of this process gets its affinity mask without that core.
int gb_mesh_isolate(GbMeshCtx* c, char* err, int errlen) {
    if (!c || !c->thread_live || c->cpu < 0) return 0;
    const long proxy = c->proxy_tid.load();
    DIR* d = opendir("/proc/self/task");
    if (!d) {
        gb_mesh_fail(err, errlen, "gb_mesh_isolate: /proc/self/task: %s", strerror(errno));
        return -errno;
    }
    int changed = 0;
    while (dirent* e = readdir(d)) {
        const long tid = strtol(e->d_name, nullptr, 10);
        if (tid <= 0 || tid == proxy) continue;
        cpu_set_t m;
        CPU_ZERO(&m);
        if (sched_getaffinity((pid_t)tid, sizeof m, &m) != 0 || !CPU_ISSET(c->cpu, &m)) continue;
        CPU_CLR(c->cpu, &m);
        if (CPU_COUNT(&m) == 0) continue;
        if (sched_setaffinity((pid_t)tid, sizeof m, &m) == 0) ++changed;
    }
    closedir(d);
    return changed;
}

void gb_mesh_stop(GbMeshCtx* c) {
    if (!c || !c->thread_live) return;
    c->run.store(0);
    pthread_join(c->thread, nullptr);
    c->thread_live = false;
}

void gb_mesh_close(GbMeshCtx* c) {
    if (!c) return;
    gb_mesh_stop(c);
    for (int r = 0; r < c->rails; ++r) close_rail(c->v, c->rail[r]);
    delete c;
}

}  // extern "C"

#else  // no <infiniband/verbs.h> on the build host: the transport reports itself unavailable

struct GbMeshCtx {
    int unused;
};

extern "C" {
int gb_mesh_available(char* err, int errlen) {
    gb_mesh_fail(err, errlen, "built without <infiniband/verbs.h> (install libibverbs-dev on the build host)");
    return -38;  // ENOSYS
}
int gb_mesh_open(const GbMeshOpen*, GbMeshCtx** out, char* err, int errlen) {
    *out = nullptr;
    return gb_mesh_available(err, errlen);
}
int gb_mesh_blob(GbMeshCtx*, void*, int) { return -38; }
int gb_mesh_connect(GbMeshCtx*, const void*, int, int, uint64_t*, char* err, int errlen) { return gb_mesh_available(err, errlen); }
int gb_mesh_start(GbMeshCtx*, int, char* err, int errlen) { return gb_mesh_available(err, errlen); }
int gb_mesh_isolate(GbMeshCtx*, char*, int) { return 0; }
void gb_mesh_stop(GbMeshCtx*) {}
void gb_mesh_close(GbMeshCtx*) {}
int gb_mesh_rails(const GbMeshCtx*) { return 0; }
}
#endif
