//! N-rank (the four DGX Sparks) latency of the decode collectives with NO compute around them: the one-shot (`ncclSend` + `ncclRecv` per peer,
//! then a rank-ordered sum kernel) and the reduce-scatter / all-gather form of the same sum, eager (back to back, as the engine issues them) and
//! as a graph replay, at the sizes a decode round sends: the drafter's top-1 exchange (tiny), one row of the hidden state (18 KB), 8 rows (147 KB,
//! a verify round), 16 and 32 rows. What it separates: the cost of the transport alone (every rank arrives together, so there is no skew to
//! wait for) from the time a rank spends in a collective inside the engine, which also contains waiting for the slowest rank.
//!
//! One process per rank, each under that node's GPU lock; rank 0 listens on REXL3_NCCL_PEER (HOST:PORT) and is the hub of a star of TCP sockets
//! that carries the NCCL unique id and the lockstep barriers. Unset, it prints `not run:` and passes.
//!
//! ```text
//! REXL3_NCCL_RANK=0..N-1  REXL3_NCCL_RANKS=4  REXL3_NCCL_PEER=<rank 0 address>:29777
//! NCCL fabric settings: config/pins.sh NCCL_ENV and REXL3_NCCL_LIB (the serve environment)
//! optional: REXL3_NCCL_TIMEOUT_S (watchdog, default 300), REXL3_QUAD_SIZES=comma separated f32 counts
//! ```
#![allow(clippy::needless_range_loop)]

use gb_cuda::graph::Graph;
use gb_cuda::nccl::{NcclComm, NcclUniqueId};
use gb_cuda::roce::RoceConfig;
use gb_cuda::roce_mesh::{self, RoceMesh};
use gb_cuda::{device_available, CudaError, DevBuf, Stream};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::{Duration, Instant};

enum Side {
    Hub(Vec<TcpStream>),
    Spoke(TcpStream),
}

impl Side {
    /// Every rank calls it at the same point; none returns before all have arrived.
    fn barrier(&mut self) {
        match self {
            Side::Hub(spokes) => {
                for s in spokes.iter_mut() {
                    let mut b = [0u8; 1];
                    s.read_exact(&mut b).expect("barrier read");
                }
                for s in spokes.iter_mut() {
                    s.write_all(&[0x42]).expect("barrier write");
                }
            }
            Side::Spoke(s) => {
                s.write_all(&[0x41]).expect("barrier write");
                let mut b = [0u8; 1];
                s.read_exact(&mut b).expect("barrier read");
                assert_eq!(b[0], 0x42);
            }
        }
    }
}

fn rendezvous(rank: usize, ranks: usize, peer: &str, id: Option<&NcclUniqueId>) -> (Side, NcclUniqueId) {
    if rank == 0 {
        let port = peer.rsplit(':').next().expect("REXL3_NCCL_PEER is HOST:PORT");
        let l = TcpListener::bind(format!("0.0.0.0:{port}")).expect("bind the rendezvous port");
        let id = id.expect("rank 0 has the id");
        let mut spokes = Vec::new();
        for _ in 1..ranks {
            let (mut s, from) = l.accept().expect("accept a peer");
            eprintln!("nccl_oneshot_quad rank 0: peer connected from {from}");
            s.set_nodelay(true).ok();
            s.write_all(id.as_bytes()).expect("send the id");
            spokes.push(s);
        }
        (Side::Hub(spokes), id.clone())
    } else {
        let t0 = Instant::now();
        let mut s = loop {
            match TcpStream::connect(peer) {
                Ok(s) => break s,
                Err(e) if t0.elapsed() < Duration::from_secs(120) => {
                    eprintln!("nccl_oneshot_quad rank {rank}: waiting for rank 0 at {peer}: {e}");
                    std::thread::sleep(Duration::from_secs(2));
                }
                Err(e) => panic!("rank {rank} could not reach rank 0 at {peer}: {e}"),
            }
        };
        s.set_nodelay(true).ok();
        let mut b = [0u8; 128];
        s.read_exact(&mut b).expect("receive the id");
        (Side::Spoke(s), NcclUniqueId(b))
    }
}

fn ck<T>(r: Result<T, CudaError>, what: &str) -> T {
    match r {
        Ok(v) => v,
        Err(e) => panic!("{what}: {e}"),
    }
}

#[derive(Clone, Copy)]
enum Algo {
    OneShot,
    /// The one-shot of bf16-valued f32 (`oneshot_sum_bf16_valued`): half the bytes, the same sum.
    OneShotBf16,
    Rsag,
    /// The RoCE mesh: f32 on the wire / bf16 on the wire.
    MeshF32,
    MeshBf16,
}

fn run(
    comm: &NcclComm,
    mesh: Option<&RoceMesh>,
    algo: Algo,
    buf: &mut DevBuf,
    count: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    match algo {
        Algo::MeshF32 => mesh.expect("mesh").sum_f32(buf, 0, count, st),
        Algo::MeshBf16 => mesh.expect("mesh").sum_bf16_valued(buf, 0, count, false, st),
        Algo::OneShot => comm.oneshot_sum_f32(buf, 0, count, st),
        Algo::OneShotBf16 => comm.oneshot_sum_bf16_valued(buf, 0, count, false, st),
        Algo::Rsag => comm.rsag_sum_f32(buf, 0, count, st),
    }
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

#[test]
fn nccl_oneshot_quad_latency() {
    let Ok(rank) = std::env::var("REXL3_NCCL_RANK") else {
        eprintln!("not run: REXL3_NCCL_RANK is not set");
        return;
    };
    let rank: usize = rank.parse().expect("REXL3_NCCL_RANK");
    let ranks: usize = std::env::var("REXL3_NCCL_RANKS").ok().map(|v| v.parse().expect("REXL3_NCCL_RANKS")).unwrap_or(4);
    let peer = std::env::var("REXL3_NCCL_PEER").expect("REXL3_NCCL_PEER=HOST:PORT (rank 0's address)");
    assert!(rank < ranks && ranks >= 2);
    if !device_available() {
        eprintln!("not run: no CUDA device");
        return;
    }
    let timeout: u64 = std::env::var("REXL3_NCCL_TIMEOUT_S").ok().and_then(|v| v.parse().ok()).unwrap_or(300);
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_secs(timeout));
        eprintln!("nccl_oneshot_quad: watchdog expired after {timeout} s (a deadlock?), exiting with status 3");
        std::process::exit(3);
    });

    ck(gb_cuda::rt::init_context(), "init_context");
    let st = ck(Stream::new_nonblocking(), "compute stream");
    if rank == 0 {
        eprintln!("nccl_oneshot_quad: libnccl {} env {}", NcclComm::library_path(), gb_cuda::nccl::nccl_environment().join(" "));
    }
    let id = if rank == 0 { Some(ck(NcclComm::new_unique_id(), "ncclGetUniqueId")) } else { None };
    let (mut side, id) = rendezvous(rank, ranks, &peer, id.as_ref());
    let comm = ck(NcclComm::init(rank, ranks, &id), "ncclCommInitRank");
    ck(comm.reserve_oneshot_staging(32 << 20), "reserve staging");
    side.barrier();
    {
        let mut b = ck(DevBuf::zeroed(4096 * 4), "alloc");
        ck(comm.oneshot_sum_f32(&mut b, 0, 4096, &st), "connect one-shot");
        ck(comm.rsag_sum_f32(&mut b, 0, 4096, &st), "connect rsag");
        ck(st.sync(), "sync");
        side.barrier();
    }

    // ---- the RoCE mesh (REXL3_QUAD_MESH=0 skips it)
    let mesh: Option<RoceMesh> = if std::env::var("REXL3_QUAD_MESH").is_ok_and(|v| v == "0") {
        None
    } else {
        roce_mesh::available().unwrap_or_else(|e| panic!("rank {rank}: the mesh transport is not available here: {e}"));
        let cfg = RoceConfig::from_env().expect("REXL3_ROCE_* configuration");
        let mut m = RoceMesh::new(rank, ranks, &cfg, 1 << 20).unwrap_or_else(|e| panic!("RoceMesh::new: {e}"));
        let blobs = ck(roce_mesh::gather_blobs(&comm, &m.blob(), &st), "gather the blobs");
        m.connect(&blobs).unwrap_or_else(|e| panic!("connect: {e}"));
        side.barrier();
        m.start().unwrap_or_else(|e| panic!("start: {e}"));
        side.barrier();
        if rank == 0 {
            eprintln!(
                "nccl_oneshot_quad: mesh up ({} rails, region {:.1} MiB, {} threads isolated)",
                m.rails(),
                roce_mesh::region_bytes(ranks, 1 << 20) as f64 / 1048576.0,
                m.isolated_threads()
            );
        }
        Some(m)
    };
    let counts: Vec<usize> = match std::env::var("REXL3_QUAD_SIZES") {
        Ok(v) if !v.trim().is_empty() => v.split(',').map(|x| x.trim().parse().expect("REXL3_QUAD_SIZES")).collect(),
        // 64 f32 (a top-1 exchange of 8 rows over 4 ranks), 1, 4, 8, 16, 32 rows of 4,608
        _ => vec![64, 4608, 4 * 4608, 8 * 4608, 16 * 4608, 32 * 4608],
    };
    // ---- exactness: the bf16 one-shot against the f32 one-shot over bf16-valued data (every high-half pattern, specials included) ----
    {
        let mut cases = 0;
        for (ci, &count) in [1usize, 7, 1021, 4096, 4608, 36864, 73728, 4 * 4608 + 1].iter().enumerate() {
            for &off in &[0usize, 256] {
                for seed in 0..3u64 {
                    let mut x =
                        0x9E37_79B9_7F4A_7C15u64 ^ ((rank as u64 + 1) << 32) ^ (ci as u64) << 8 ^ seed << 4 ^ (off as u64);
                    let pad = off / 4;
                    let specials = [
                        0x7F80_0000u32,
                        0xFF80_0000,
                        0x8000_0000,
                        0x0000_0000,
                        0x0001_0000,
                        0x8001_0000,
                        0x7FC0_0000,
                        0x7F7F_0000,
                        0x0080_0000,
                    ];
                    let host: Vec<f32> = (0..pad + count)
                        .map(|i| {
                            x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
                            let mut z = x;
                            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                            z ^= z >> 31;
                            let bits =
                                if i % 29 == 7 { specials[(z as usize >> 8) % specials.len()] } else { (z as u32) & 0xFFFF_0000 };
                            f32::from_bits(bits)
                        })
                        .collect();
                    let mut a = ck(DevBuf::zeroed((pad + count) * 4 + 64), "alloc");
                    let mut b = ck(DevBuf::zeroed((pad + count) * 4 + 64), "alloc");
                    ck(a.upload(&host), "upload");
                    ck(b.upload(&host), "upload");
                    ck(comm.oneshot_sum_f32(&mut a, off, count - 0, &st), "f32 one-shot");
                    ck(comm.oneshot_sum_bf16_valued(&mut b, off, count, true, &st), "bf16 one-shot");
                    ck(st.sync(), "sync");
                    let (ra, rb): (Vec<f32>, Vec<f32>) = (ck(a.to_vec(), "download"), ck(b.to_vec(), "download"));
                    for i in 0..pad + count {
                        assert_eq!(
                            ra[i].to_bits(),
                            rb[i].to_bits(),
                            "rank {rank} count {count} off {off} seed {seed}: element {i}"
                        );
                    }
                    cases += 1;
                    side.barrier();
                }
            }
        }
        eprintln!("nccl_oneshot_quad rank {rank}: (exactness) {cases} cases: bf16 one-shot == f32 one-shot, bit for bit");
    }
    // ---- exactness: the reduce-scatter in bf16 (`rsag_sum_bf16_valued`) against the f32 one-shot, over bf16-valued data (specials included) ----
    {
        let mut cases = 0;
        for (ci, &count) in [64usize, 4608, 36864, 73728, 589_824].iter().enumerate() {
            assert!(comm.rsag_applies(count), "count {count} must be a multiple of 4 x ranks");
            for &off in &[0usize, 256] {
                for seed in 0..2u64 {
                    let mut x =
                        0xD1B5_4A32_D192_ED03u64 ^ ((rank as u64 + 1) << 32) ^ (ci as u64) << 8 ^ seed << 4 ^ (off as u64);
                    let pad = off / 4;
                    let specials = [
                        0x7F80_0000u32,
                        0xFF80_0000,
                        0x8000_0000,
                        0x0000_0000,
                        0x0001_0000,
                        0x7FC0_0000,
                        0x7F7F_0000,
                        0x0080_0000,
                    ];
                    let host: Vec<f32> = (0..pad + count)
                        .map(|i| {
                            x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
                            let mut z = x;
                            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                            z ^= z >> 31;
                            let bits =
                                if i % 31 == 5 { specials[(z as usize >> 8) % specials.len()] } else { (z as u32) & 0xFFFF_0000 };
                            f32::from_bits(bits)
                        })
                        .collect();
                    let mut a = ck(DevBuf::zeroed((pad + count) * 4 + 64), "alloc");
                    let mut b = ck(DevBuf::zeroed((pad + count) * 4 + 64), "alloc");
                    ck(a.upload(&host), "upload");
                    ck(b.upload(&host), "upload");
                    ck(comm.oneshot_sum_f32(&mut a, off, count, &st), "f32 one-shot");
                    ck(comm.rsag_sum_bf16_valued(&mut b, off, count, true, &st), "bf16 reduce-scatter");
                    ck(st.sync(), "sync");
                    let (ra, rb): (Vec<f32>, Vec<f32>) = (ck(a.to_vec(), "download"), ck(b.to_vec(), "download"));
                    for i in 0..pad + count {
                        assert_eq!(
                            ra[i].to_bits(),
                            rb[i].to_bits(),
                            "rank {rank} rsag count {count} off {off} seed {seed}: element {i}"
                        );
                    }
                    cases += 1;
                    side.barrier();
                }
            }
        }
        eprintln!("nccl_oneshot_quad rank {rank}: (exactness) {cases} cases: bf16 reduce-scatter + f32 all-gather == f32 one-shot, bit for bit");
    }
    // ---- exactness: the bf16 all-gather (`rsag_sum_bf16_valued_rounded`): every element is the f32 one-shot's sum rounded to nearest even bf16 and expanded
    // (what the conv kernels read of an f32 sum), over bf16-valued operands ----
    {
        let rne = |x: f32| -> f32 {
            let b = x.to_bits();
            f32::from_bits(b.wrapping_add(0x7FFF + ((b >> 16) & 1)) & 0xFFFF_0000)
        };
        let mut cases = 0;
        for (ci, &count) in [64usize, 4608, 36864, 73728, 589_824].iter().enumerate() {
            for &off in &[0usize, 256] {
                for seed in 0..2u64 {
                    let mut x =
                        0x2545_F491_4F6C_DD1Du64 ^ ((rank as u64 + 1) << 32) ^ (ci as u64) << 8 ^ seed << 4 ^ (off as u64);
                    let pad = off / 4;
                    let host: Vec<f32> = (0..pad + count)
                        .map(|_| {
                            x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
                            let mut z = x;
                            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                            z ^= z >> 31;
                            // finite bf16-valued operands (7-bit mantissa) within 8 binades of each other: their f32 sums carry low bits, the case the
                            // rounding is for
                            let (s, e, m) = (((z >> 63) as u32) & 1, 123 + ((z >> 8) as u32 % 9), ((z >> 20) as u32) & 0x7F);
                            f32::from_bits((s << 31) | (e << 23) | (m << 16))
                        })
                        .collect();
                    let mut a = ck(DevBuf::zeroed((pad + count) * 4 + 64), "alloc");
                    let mut b = ck(DevBuf::zeroed((pad + count) * 4 + 64), "alloc");
                    ck(a.upload(&host), "upload");
                    ck(b.upload(&host), "upload");
                    ck(comm.oneshot_sum_f32(&mut a, off, count, &st), "f32 one-shot");
                    ck(comm.rsag_sum_bf16_valued_rounded(&mut b, off, count, true, &st), "bf16 all-gather");
                    ck(st.sync(), "sync");
                    let (ra, rb): (Vec<f32>, Vec<f32>) = (ck(a.to_vec(), "download"), ck(b.to_vec(), "download"));
                    let mut inexact = 0usize;
                    for i in 0..pad {
                        assert_eq!(
                            ra[i].to_bits(),
                            rb[i].to_bits(),
                            "rank {rank} ag count {count} off {off} seed {seed}: padding {i}"
                        );
                    }
                    for i in pad..pad + count {
                        if ra[i].to_bits() & 0xFFFF != 0 {
                            inexact += 1;
                        }
                        assert_eq!(
                            rne(ra[i]).to_bits(),
                            rb[i].to_bits(),
                            "rank {rank} ag count {count} off {off} seed {seed}: element {i} (f32 sum {:08x})",
                            ra[i].to_bits()
                        );
                    }
                    assert!(inexact > count / 4, "the sums must exercise the rounding (only {inexact} of {count} have low bits)");
                    cases += 1;
                    side.barrier();
                }
            }
        }
        eprintln!(
            "nccl_oneshot_quad rank {rank}: (exactness) {cases} cases: bf16 all-gather == rne(f32 one-shot sum), bit for bit"
        );
    }
    if let Some(m) = mesh.as_ref() {
        let mut cases = 0;
        for (ci, &count) in [1usize, 7, 64, 1021, 4096, 4608, 36864, 73728, 4 * 4608 + 1, 131_072, 262_144].iter().enumerate() {
            for &off in &[0usize, 256] {
                for seed in 0..3u64 {
                    for wire_bf16 in [false, true] {
                        // f32 wire: arbitrary f32 (dense: every rank's operand differs everywhere, the rank-order sum is exercised); bf16 wire:
                        // bf16-valued data (every high-half pattern, specials included)
                        let mut x = 0x1234_5678_9ABC_DEF1u64
                            ^ ((rank as u64 + 1) << 32)
                            ^ (ci as u64) << 8
                            ^ seed << 4
                            ^ (off as u64)
                            ^ wire_bf16 as u64;
                        let pad = off / 4;
                        let specials = [
                            0x7F80_0000u32,
                            0xFF80_0000,
                            0x8000_0000,
                            0x0000_0000,
                            0x0001_0000,
                            0x8001_0000,
                            0x7FC0_0000,
                            0x7F7F_0000,
                            0x0080_0000,
                        ];
                        let host: Vec<f32> = (0..pad + count)
                            .map(|i| {
                                x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
                                let mut z = x;
                                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                                z ^= z >> 31;
                                let mut bits = if i % 29 == 7 { specials[(z as usize >> 8) % specials.len()] } else { z as u32 };
                                if wire_bf16 {
                                    bits &= 0xFFFF_0000;
                                }
                                f32::from_bits(bits)
                            })
                            .collect();
                        let mut a = ck(DevBuf::zeroed((pad + count) * 4 + 64), "alloc");
                        let mut b = ck(DevBuf::zeroed((pad + count) * 4 + 64), "alloc");
                        ck(a.upload(&host), "upload");
                        ck(b.upload(&host), "upload");
                        ck(comm.oneshot_sum_f32(&mut a, off, count, &st), "nccl one-shot");
                        if wire_bf16 {
                            ck(m.sum_bf16_valued(&mut b, off, count, true, &st), "mesh bf16");
                        } else {
                            ck(m.sum_f32(&mut b, off, count, &st), "mesh f32");
                        }
                        ck(st.sync(), "sync");
                        if let Some(e) = m.async_error() {
                            panic!("rank {rank}: {e}");
                        }
                        let (ra, rb): (Vec<f32>, Vec<f32>) = (ck(a.to_vec(), "download"), ck(b.to_vec(), "download"));
                        for i in 0..pad + count {
                            assert_eq!(
                                ra[i].to_bits(),
                                rb[i].to_bits(),
                                "rank {rank} count {count} off {off} seed {seed} bf16 {wire_bf16}: element {i}"
                            );
                        }
                        cases += 1;
                        side.barrier();
                    }
                }
            }
        }
        eprintln!("nccl_oneshot_quad rank {rank}: (mesh exactness) {cases} cases: the mesh sum == NCCL's one-shot, bit for bit");
    }
    let mut rows = Vec::new();
    for &count in &counts {
        let mut cell = format!("{:7.1} KB", count as f64 * 4.0 / 1024.0);
        let mut algos = vec![Algo::OneShot, Algo::OneShotBf16, Algo::Rsag];
        if mesh.is_some() {
            algos.extend([Algo::MeshF32, Algo::MeshBf16]);
        }
        for algo in algos {
            let name = match algo {
                Algo::OneShot => "oneshot",
                Algo::OneShotBf16 => "oneshot-bf16",
                Algo::Rsag => "rsag",
                Algo::MeshF32 => "mesh-f32",
                Algo::MeshBf16 => "mesh-bf16",
            };
            if matches!(algo, Algo::Rsag) && !comm.rsag_applies(count) {
                cell.push_str(&format!(" | {name}: n/a"));
                continue;
            }
            let mut buf = ck(DevBuf::zeroed(count * 4), "alloc");
            ck(gb_cuda::rt::device_sync(), "device sync");
            for _ in 0..100 {
                ck(run(&comm, mesh.as_ref(), algo, &mut buf, count, &st), "warmup");
            }
            ck(st.sync(), "sync");
            side.barrier();
            let n = 200;
            let mut rounds = Vec::new();
            for _ in 0..7 {
                let t = Instant::now();
                for _ in 0..n {
                    ck(run(&comm, mesh.as_ref(), algo, &mut buf, count, &st), "timed");
                }
                ck(st.sync(), "sync");
                rounds.push(t.elapsed().as_secs_f64() * 1e6 / n as f64);
                side.barrier();
            }
            let eager = median(&mut rounds);
            let best_eager = rounds.iter().cloned().fold(f64::MAX, f64::min);
            let (inner, reps) = (50usize, 40usize);
            let cap = ck(Graph::begin(&st), "begin capture");
            let ran = (0..inner).try_for_each(|_| run(&comm, mesh.as_ref(), algo, &mut buf, count, &st));
            let g = cap.finish(ran).unwrap_or_else(|e| panic!("capture failed: {e}"));
            for _ in 0..3 {
                ck(g.launch(&st), "warm replay");
            }
            ck(st.sync(), "sync");
            side.barrier();
            let mut rounds = Vec::new();
            for _ in 0..7 {
                let t = Instant::now();
                for _ in 0..reps {
                    ck(g.launch(&st), "replay");
                }
                ck(st.sync(), "sync");
                rounds.push(t.elapsed().as_secs_f64() * 1e6 / (reps * inner) as f64);
                side.barrier();
            }
            let graph = median(&mut rounds);
            drop(g);
            side.barrier();
            cell.push_str(&format!(" | {name}: eager {eager:6.1} (best {best_eager:6.1}) graph {graph:6.1}"));
        }
        rows.push(cell);
    }
    eprintln!("nccl_oneshot_quad rank {rank} ({ranks} ranks): latency per collective, us:\n  {}", rows.join("\n  "));
}
