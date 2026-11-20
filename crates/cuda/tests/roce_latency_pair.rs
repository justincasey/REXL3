//! Two-process latency probe: REXL3's RoCE all-gather (`gb_cuda::roce`) against NCCL's send/recv moving the same bytes between the same two
//! nodes, with NO compute around either, at the shard sizes a decode collective has (the top-1 exchange, 1 and 8 rows of bf16 partials, 8 rows of
//! f32), eager (back to back) and as a graph replay. It sizes what a four-rank version of the RoCE transport could save over NCCL's one-shot.
//!
//! ```text
//! REXL3_ROCE_RANK=0|1  REXL3_ROCE_PEER=<rank 0 address>:29640   (rank 0's address: it listens, rank 1 connects)
//! the serve environment's NCCL_* and REXL3_NCCL_LIB; REXL3_ROCE_HCA (default: NCCL_IB_HCA)
//! ```
#![allow(clippy::needless_range_loop)]

use gb_cuda::graph::Graph;
use gb_cuda::nccl::{NcclComm, NcclUniqueId};
use gb_cuda::roce::{self, RoceComm, RoceConfig};
use gb_cuda::{device_available, CudaError, DevBuf, Stream};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::{Duration, Instant};

struct Side {
    sock: TcpStream,
}

impl Side {
    fn barrier(&mut self) {
        self.sock.write_all(&[0x42]).expect("lockstep write");
        let mut b = [0u8; 1];
        self.sock.read_exact(&mut b).expect("lockstep read");
        assert_eq!(b[0], 0x42);
    }
    fn swap(&mut self, mine: &[u8]) -> Vec<u8> {
        self.sock.write_all(&(mine.len() as u64).to_le_bytes()).expect("write");
        self.sock.write_all(mine).expect("write");
        let mut n = [0u8; 8];
        self.sock.read_exact(&mut n).expect("read");
        let mut v = vec![0u8; u64::from_le_bytes(n) as usize];
        self.sock.read_exact(&mut v).expect("read");
        v
    }
}

fn rendezvous(rank: usize, peer: &str) -> Side {
    if rank == 0 {
        let port = peer.rsplit(':').next().expect("REXL3_ROCE_PEER is HOST:PORT");
        let l = TcpListener::bind(format!("0.0.0.0:{port}")).expect("bind the rendezvous port");
        let (s, _) = l.accept().expect("accept the peer");
        s.set_nodelay(true).ok();
        Side { sock: s }
    } else {
        let t0 = Instant::now();
        let s = loop {
            match TcpStream::connect(peer) {
                Ok(s) => break s,
                Err(e) if t0.elapsed() < Duration::from_secs(120) => {
                    eprintln!("roce_latency_pair rank 1: waiting for rank 0 at {peer}: {e}");
                    std::thread::sleep(Duration::from_millis(500));
                }
                Err(e) => panic!("rank 1 could not reach rank 0 at {peer}: {e}"),
            }
        };
        s.set_nodelay(true).ok();
        Side { sock: s }
    }
}

fn ck<T>(r: Result<T, CudaError>, what: &str) -> T {
    match r {
        Ok(v) => v,
        Err(e) => panic!("{what}: {e}"),
    }
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

#[test]
fn roce_latency_against_nccl() {
    let Ok(rank) = std::env::var("REXL3_ROCE_RANK") else {
        eprintln!("not run: REXL3_ROCE_RANK is not set");
        return;
    };
    let rank: usize = rank.parse().expect("REXL3_ROCE_RANK is 0 or 1");
    let peer = std::env::var("REXL3_ROCE_PEER").expect("REXL3_ROCE_PEER=HOST:PORT (rank 0's address)");
    if !device_available() {
        eprintln!("not run: no CUDA device");
        return;
    }
    if let Err(e) = roce::available() {
        panic!("rank {rank}: the transport is not available here: {e}");
    }
    std::thread::spawn(|| {
        std::thread::sleep(Duration::from_secs(300));
        eprintln!("roce_latency_pair: watchdog expired");
        std::process::exit(3);
    });
    ck(gb_cuda::rt::init_context(), "init_context");
    let st = ck(Stream::new_nonblocking(), "stream");
    let mut side = rendezvous(rank, &peer);
    let id = if rank == 0 { ck(NcclComm::new_unique_id(), "ncclGetUniqueId").as_bytes().to_vec() } else { Vec::new() };
    let got = side.swap(&id);
    let id = NcclUniqueId::from_bytes(if rank == 0 { &id } else { &got }).expect("128-byte id");
    let nccl = ck(NcclComm::init(rank, 2, &id), "ncclCommInitRank");
    let cfg = RoceConfig::from_env().expect("REXL3_ROCE_* configuration");
    let mut rc = RoceComm::new(rank, &cfg, &[64 << 10, 512 << 10]).unwrap_or_else(|e| panic!("RoceComm::new: {e}"));
    let blob = side.swap(&rc.blob());
    rc.connect(&blob).unwrap_or_else(|e| panic!("connect: {e}"));
    side.barrier();
    rc.start().unwrap_or_else(|e| panic!("start: {e}"));
    side.barrier();
    eprintln!("roce_latency_pair rank {rank}: up ({} rails, {})", rc.rails(), cfg.fingerprint());

    let mut rows = Vec::new();
    for &n in &[256usize, 18432, 73728, 147456, 294912] {
        let send = ck(DevBuf::zeroed(n + 64), "alloc");
        let mut out = ck(DevBuf::zeroed(2 * n + 64), "alloc");
        let site = rc.site_for(n).expect("a site holds it");
        let mut cell = format!("{:6.1} KB a rank", n as f64 / 1024.0);
        for which in ["nccl", "roce"] {
            let run = |out: &mut DevBuf| -> Result<(), CudaError> {
                if which == "nccl" {
                    nccl.sendrecv_bytes(&send, 0, n, out, (1 - rank) * n, n, &st)
                } else {
                    rc.allgather(site, &send, 0, out, 0, n, &st)
                }
            };
            for _ in 0..200 {
                ck(run(&mut out), "warmup");
            }
            ck(st.sync(), "sync");
            side.barrier();
            let reps = 300;
            let mut rounds = Vec::new();
            for _ in 0..7 {
                let t = Instant::now();
                for _ in 0..reps {
                    ck(run(&mut out), "timed");
                }
                ck(st.sync(), "sync");
                rounds.push(t.elapsed().as_secs_f64() * 1e6 / reps as f64);
                side.barrier();
            }
            let eager = median(&mut rounds);
            let inner = 50usize;
            let cap = ck(Graph::begin(&st), "begin capture");
            let ran = (0..inner).try_for_each(|_| run(&mut out));
            let g = cap.finish(ran).unwrap_or_else(|e| panic!("capture failed: {e}"));
            for _ in 0..3 {
                ck(g.launch(&st), "warm replay");
            }
            ck(st.sync(), "sync");
            side.barrier();
            let mut rounds = Vec::new();
            for _ in 0..7 {
                let t = Instant::now();
                for _ in 0..40 {
                    ck(g.launch(&st), "replay");
                }
                ck(st.sync(), "sync");
                rounds.push(t.elapsed().as_secs_f64() * 1e6 / (40 * inner) as f64);
                side.barrier();
            }
            let graph = median(&mut rounds);
            drop(g);
            side.barrier();
            cell += &format!(" | {which}: eager {eager:6.1} graph {graph:6.1}");
        }
        rows.push(cell);
    }
    eprintln!(
        "roce_latency_pair rank {rank}: two-rank exchange latency, us (each rank sends its shard to the other):\n  {}",
        rows.join("\n  ")
    );
}
