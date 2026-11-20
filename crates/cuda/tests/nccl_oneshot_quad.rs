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
}

fn run(comm: &NcclComm, algo: Algo, buf: &mut DevBuf, count: usize, st: &Stream) -> Result<(), CudaError> {
    match algo {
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
    ck(comm.reserve_oneshot_staging(8 << 20), "reserve staging");
    side.barrier();
    {
        let mut b = ck(DevBuf::zeroed(4096 * 4), "alloc");
        ck(comm.oneshot_sum_f32(&mut b, 0, 4096, &st), "connect one-shot");
        ck(comm.rsag_sum_f32(&mut b, 0, 4096, &st), "connect rsag");
        ck(st.sync(), "sync");
        side.barrier();
    }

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
    let mut rows = Vec::new();
    for &count in &counts {
        let mut cell = format!("{:7.1} KB", count as f64 * 4.0 / 1024.0);
        for algo in [Algo::OneShot, Algo::OneShotBf16, Algo::Rsag] {
            let name = match algo {
                Algo::OneShot => "oneshot",
                Algo::OneShotBf16 => "oneshot-bf16",
                Algo::Rsag => "rsag",
            };
            if matches!(algo, Algo::Rsag) && !comm.rsag_applies(count) {
                cell.push_str(&format!(" | {name}: n/a"));
                continue;
            }
            let mut buf = ck(DevBuf::zeroed(count * 4), "alloc");
            ck(gb_cuda::rt::device_sync(), "device sync");
            for _ in 0..100 {
                ck(run(&comm, algo, &mut buf, count, &st), "warmup");
            }
            ck(st.sync(), "sync");
            side.barrier();
            let n = 200;
            let mut rounds = Vec::new();
            for _ in 0..7 {
                let t = Instant::now();
                for _ in 0..n {
                    ck(run(&comm, algo, &mut buf, count, &st), "timed");
                }
                ck(st.sync(), "sync");
                rounds.push(t.elapsed().as_secs_f64() * 1e6 / n as f64);
                side.barrier();
            }
            let eager = median(&mut rounds);
            let best_eager = rounds.iter().cloned().fold(f64::MAX, f64::min);
            let (inner, reps) = (50usize, 40usize);
            let cap = ck(Graph::begin(&st), "begin capture");
            let ran = (0..inner).try_for_each(|_| run(&comm, algo, &mut buf, count, &st));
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
