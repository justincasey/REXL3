//! The Mini rank's prefill speed on a GPU: the time of every 4,096-row chunk along one long prompt (`families::inkling2_loop`, `prefill_chunk`).
//!
//! `prefill_curve` is the quick A/B of a prefill change and the target of `nsys profile -t cuda`. It needs `REXL3_INKLING2_LOOP_DIR` (the pack)
//! and `PF_IDS_FILE` (a JSON array of at least `PF_TOKENS` token ids; a real prompt, because the routing of a MoE layer decides its time). Unset:
//! not run. `PF_TOKENS` (default 135,168) prompt tokens are prefilled in chunks of `PF_CHUNK` rows (default 4,096) on one slot; every chunk is
//! timed by the host around `prefill_chunk` (which ends with a stream synchronisation) and a line `PF_CHUNK first=<position> rows=<n> ms=<t>`
//! is printed; `PF_REPS` (default 1) repeats the whole prompt, the first repetition after a warm-up chunk. After the prompt the `PF_DIGEST=1`
//! line is the sha256 of the candidates of the last row (the top 64 ids and values): the same prompt must give the same digest in every build.
//! `PF_EVERY=1` asks for the candidates of the last row of every chunk and chains them into the digest (an exactness mode: it adds an unembed a chunk).
//! Lines starting `PF_` are the measured values.

use gb_cuda::device_available;
use gb_engine::RowRequest;
use gb_model::families::inkling2_loop::config::Inkling2LoopConfig;
use gb_model::families::inkling2_loop::model::{load_pack, Inkling2LoopRank, ModelOptions};
use gb_model::rows::RowBatch;
use sha2::{Digest, Sha256};
use std::path::PathBuf;

fn env_usize(k: &str, d: usize) -> usize {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

#[test]
fn prefill_curve() {
    if !device_available() {
        eprintln!("no CUDA device: not run");
        return;
    }
    let (Some(dir), Some(file)) = (std::env::var_os("REXL3_INKLING2_LOOP_DIR").map(PathBuf::from), std::env::var_os("PF_IDS_FILE")) else {
        eprintln!("REXL3_INKLING2_LOOP_DIR or PF_IDS_FILE unset: not run");
        return;
    };
    let tokens: Vec<u32> = serde_json::from_str(&std::fs::read_to_string(file).unwrap()).unwrap();
    let total = env_usize("PF_TOKENS", 135_168);
    let chunk = env_usize("PF_CHUNK", 4096);
    let reps = env_usize("PF_REPS", 1);
    let every = env_usize("PF_EVERY", 0) == 1;
    assert!(tokens.len() >= total, "PF_IDS_FILE holds {} ids, PF_TOKENS is {total}", tokens.len());
    let cfg = Inkling2LoopConfig::from_json(&serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap())
        .unwrap();
    let w = load_pack(&cfg, &dir).unwrap();
    let opts = ModelOptions { slots: 1, kv_pages: total.div_ceil(256) + 4, max_context: total + 64, prefill_rows: chunk, window_rows: 8 };
    let mut rank = Inkling2LoopRank::new(cfg, w, opts).unwrap();
    let req = |t: &[u32], first: usize| RowRequest { slot: 0, tokens: t.to_vec(), first_position: first as u64 };
    // a warm-up chunk on a throwaway slot state: pages, workspaces and the first launches of every kernel
    rank.begin_slot(0).unwrap();
    rank.prefill_chunk(&RowBatch::from_requests(&[req(&tokens[..chunk.min(total)], 0)]), None).unwrap();
    rank.end_slot(0);
    for rep in 0..reps {
        rank.begin_slot(0).unwrap();
        let mut at = 0;
        let t_all = std::time::Instant::now();
        let mut chain = Sha256::new();
        let mut digest = None;
        while at < total {
            let n = chunk.min(total - at);
            let last = at + n == total;
            let b = RowBatch::from_requests(&[req(&tokens[at..at + n], at)]);
            let t = std::time::Instant::now();
            let c = rank.prefill_chunk(&b, (last || every).then_some(n - 1)).unwrap();
            let ms = t.elapsed().as_secs_f64() * 1e3;
            println!("PF_CHUNK rep={rep} first={at} rows={n} ms={ms:.2}");
            if let Some(c) = c {
                let mut h = Sha256::new();
                for i in &c.ids {
                    h.update(i.to_le_bytes());
                }
                for v in &c.vals {
                    h.update(v.to_le_bytes());
                }
                let d = h.finalize();
                chain.update(d);
                if every {
                    println!("PF_CHUNK_DIGEST first={at} {:x}", d);
                }
                digest = last.then(|| format!("{:x}", chain.clone().finalize()));
            }
            at += n;
        }
        println!(
            "PF_TOTAL rep={rep} tokens={total} chunk={chunk} s={:.3} tok_s={:.1}",
            t_all.elapsed().as_secs_f64(),
            total as f64 / t_all.elapsed().as_secs_f64()
        );
        println!("PF_DIGEST={}", digest.unwrap());
        rank.flush().unwrap();
        rank.end_slot(0);
    }
}
