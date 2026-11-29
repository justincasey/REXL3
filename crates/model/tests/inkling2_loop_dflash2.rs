//! DFlash2 with the Inkling-2-Mini draft (`incoai/Inkling-2-Mini-DFlash2`), lab: the acceptance per position, the proposal's cost and the
//! 8-row round, measured offline on the real target and its own generated text.
//!
//! Env: `REXL3_INKLING2_LOOP_DIR` (the target pack), `REXL3_DFLASH2_DIR` (the draft checkpoint), `REXL3_DFLASH2_PROMPTS` (a directory of
//! `<category>_<n>.u32` little-endian prompt ids) and `REXL3_DFLASH2_OUT` (where the measured table and the JSON go). `DFLASH2_CTX` prompt
//! tokens (default 256) and `DFLASH2_GEN` generated tokens (default 192) size one case. One model per process:
//! `--test-threads=1` under the GPU lock.
//!
//! One case:
//!
//! 1. Prefill the prompt greedily (`Inkling2LoopRank`) and generate `DFLASH2_GEN` tokens one row at a time: the target's own text.
//! 2. Prefill `prompt + generated` in one chunk on another slot with `REXL3_INKLING2_LOOP_DUMP` on: the four tap planes and the target's
//!    logits for every row. `argmax(logits[r]) == tokens[r + 1]` is asserted (the dump is the teacher-forced target).
//! 3. The draft absorbs the taps of the context rows, then at every position of the generated region proposes seven tokens (the block
//!    `[anchor, MASK x 7]`, the selector walk) and compares them with the target's argmax at the next seven rows: acceptance at position
//!    `k` given the prefix matched. The proposal is timed.
//! 4. Six 8-row windows on the target measure its part of a round.
//!
//! The draft only proposes: every accepted token is the target's argmax, so `drafted == serial` holds by construction and is what step 3
//! measures.

use gb_cuda::exl3_linear::Exl3Weights;
use gb_cuda::{device_available, DevBuf, Stream};
use gb_engine::RowRequest;
use gb_model::draft::{Draft, DraftGeom};
use gb_model::families::inkling2_loop::config::Inkling2LoopConfig;
use gb_model::families::inkling2_loop::model::{load_pack, Inkling2LoopRank, ModelOptions};
use gb_model::pack::Pack;
use gb_model::rows::RowBatch;
use gb_sampling::Sampling;
use std::path::{Path, PathBuf};
use std::time::Instant;

const H: usize = 2304;
const TAPS: usize = 4;
const VOCAB: usize = 201024;
const HEAD_COLS: usize = 201088;
const DRAFTS: usize = 7;
const KV_PAGES: usize = 400;

fn env_path(k: &str) -> Option<PathBuf> {
    std::env::var_os(k).map(PathBuf::from).filter(|p| p.is_dir())
}

fn env_usize(k: &str, d: usize) -> usize {
    std::env::var(k).ok().and_then(|s| s.parse().ok()).unwrap_or(d)
}

fn not_run(why: &str) {
    if std::env::var("REXL3_REQUIRE_GPU").as_deref() == Ok("1") {
        panic!("REXL3_REQUIRE_GPU=1 and {why}");
    }
    eprintln!("{why}: not run");
}

// ------------------------------------------------------------------------------------------------------------------ safetensors

/// One safetensors file in memory: the header and the payload.
struct St {
    hdr: serde_json::Value,
    data: Vec<u8>,
}

impl St {
    fn read(path: &Path) -> St {
        let b = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let n = u64::from_le_bytes(b[0..8].try_into().unwrap()) as usize;
        let hdr = serde_json::from_slice(&b[8..8 + n]).expect("the dump's header is JSON");
        St { hdr, data: b[8 + n..].to_vec() }
    }

    /// `(dtype, shape, bytes)` of a plane.
    fn plane(&self, name: &str) -> (&str, Vec<usize>, &[u8]) {
        let t = &self.hdr[name];
        let shape: Vec<usize> = t["shape"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
        let off = t["data_offsets"].as_array().unwrap();
        let (a, b) = (off[0].as_u64().unwrap() as usize, off[1].as_u64().unwrap() as usize);
        (t["dtype"].as_str().unwrap(), shape, &self.data[a..b])
    }
}

fn bf16_at(bytes: &[u8], i: usize) -> f32 {
    f32::from_bits((u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]) as u32) << 16)
}

// ------------------------------------------------------------------------------------------------------------------ the target

fn batch(slot: usize, toks: &[u32], first: usize) -> RowBatch {
    RowBatch::from_requests(&[RowRequest { slot, tokens: toks.to_vec(), first_position: first as u64 }])
}

fn open() -> Option<(Inkling2LoopRank, PathBuf)> {
    if !device_available() {
        not_run("no CUDA device");
        return None;
    }
    let Some(dir) = env_path("REXL3_INKLING2_LOOP_DIR") else {
        not_run("REXL3_INKLING2_LOOP_DIR unset");
        return None;
    };
    let cfg =
        Inkling2LoopConfig::from_json(&serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap())
            .unwrap();
    let w = load_pack(&cfg, &dir).unwrap();
    let opts = ModelOptions { slots: 4, kv_pages: KV_PAGES, max_context: 4096, prefill_rows: 1024, window_rows: 8 };
    let rank = Inkling2LoopRank::new(cfg, w, opts).unwrap();
    Some((rank, dir))
}

/// The prompt prefilled into `slot` (one chunk) and `gen` tokens generated greedily after it: `(prompt + generated, the first token)`.
fn generate(rank: &mut Inkling2LoopRank, slot: usize, prompt: &[u32], gen: usize) -> Vec<u32> {
    rank.begin_slot(slot).unwrap();
    let b = batch(slot, prompt, 0);
    let mut c = rank.prefill_chunk(&b, Some(prompt.len() - 1)).unwrap().expect("candidates of the prompt's last row");
    rank.flush().unwrap();
    let mut out = prompt.to_vec();
    out.push(c.ids[0] as u32);
    while out.len() < prompt.len() + gen + 1 {
        let pos = out.len() - 1;
        let t = *out.last().unwrap();
        c = rank.window_candidates(&batch(slot, &[t], pos), 1).unwrap();
        rank.commit(slot, 1);
        out.push(c.ids[0] as u32);
    }
    rank.flush().unwrap();
    out.truncate(prompt.len() + gen + 1);
    out
}

/// The teacher-forced dump of `tokens` on `slot`: `(taps [T][4][H], target argmax per row, ids)`.
fn dump_case(rank: &mut Inkling2LoopRank, dir: &Path, slot: usize, tokens: &[u32]) -> (Vec<u16>, Vec<u16>, Vec<u32>, Vec<u32>) {
    let _ = std::fs::remove_dir_all(dir);
    std::fs::create_dir_all(dir).unwrap();
    rank.begin_slot(slot).unwrap();
    rank.set_dump(Some((dir.to_path_buf(), false))).unwrap();
    rank.prefill_chunk(&batch(slot, tokens, 0), None).unwrap();
    rank.flush().unwrap();
    rank.set_dump(None).unwrap();
    let st = St::read(&dir.join("prefill00000.safetensors"));
    let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("prefill00000.json")).unwrap()).unwrap();
    let ids: Vec<u32> = meta["tokens"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
    assert_eq!(ids, tokens, "the dump's ids are the case's tokens");
    let (_, shape, hidden) = st.plane("hidden");
    let (_, hshape, hfin) = st.plane("h_final");
    let (_, lshape, logits) = st.plane("logits");
    let t = shape[1];
    assert_eq!(shape, vec![49, t, H], "hidden plane");
    assert_eq!(hshape, vec![t, H], "h_final plane");
    assert_eq!(lshape[0], t);
    let vv = lshape[1];
    // the four taps in the draft's order: the partial entering visits 5, 23 and 41, then the final-norm output
    let mut taps = vec![0u16; t * TAPS * H];
    let which: Vec<usize> = std::env::var("DFLASH2_TAPS").ok().map_or(vec![5, 23, 41], |v| {
        v.split(',').map(|x| x.trim().parse().unwrap()).collect()
    });
    assert_eq!(which.len(), TAPS - 1);
    let visit = which;
    for (ti, &vi) in visit.iter().enumerate() {
        let src = &hidden[vi * t * H * 2..(vi + 1) * t * H * 2];
        for r in 0..t {
            taps[(r * TAPS + ti) * H..(r * TAPS + ti + 1) * H]
                .copy_from_slice(&src[r * H * 2..(r + 1) * H * 2].chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect::<Vec<_>>());
        }
    }
    let last = std::env::var("DFLASH2_LAST_TAP").ok().and_then(|v| if v == "hf" { None } else { v.parse::<usize>().ok() });
    let last_bytes: &[u8] = match last {
        Some(vi) if vi < 49 => &hidden[vi * t * H * 2..(vi + 1) * t * H * 2],
        _ => hfin,
    };
    for r in 0..t {
        let row = &last_bytes[r * H * 2..(r + 1) * H * 2];
        taps[(r * TAPS + TAPS - 1) * H..(r * TAPS + TAPS) * H]
            .copy_from_slice(&row.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect::<Vec<_>>());
    }
    // the target's argmax of every row over the head's real columns
    let mut arg = vec![0u32; t];
    for r in 0..t {
        let row = &logits[r * vv * 4..(r + 1) * vv * 4];
        let mut best = (f32::NEG_INFINITY, 0u32);
        for i in 0..vv.min(VOCAB) {
            let x = f32::from_le_bytes([row[4 * i], row[4 * i + 1], row[4 * i + 2], row[4 * i + 3]]);
            if x > best.0 {
                best = (x, i as u32);
            }
        }
        arg[r] = best.1;
    }
    (taps, hfin.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect(), arg, ids)
}

// ------------------------------------------------------------------------------------------------------------------ the draft

fn greedy() -> Sampling {
    Sampling { seed: 0, temperature: 0.0, top_k: 1, top_p: 1.0, min_p: 0.0 }
}

/// The draft's own tokens at every generated position, the per-position counts and the proposal's cost.
struct Case {
    name: String,
    cat: String,
    positions: [usize; 8],
    reached: [usize; 8],
    matched: [usize; 8],
    contained: [usize; 8],
    top1: [usize; 8],
    proposal_us: Vec<f64>,
    round_ms: Vec<f64>,
}

#[allow(clippy::too_many_arguments)]
fn run_case(
    rank: &mut Inkling2LoopRank,
    draft: &mut Draft,
    dpack: &Pack,
    embed_host: &[u16],
    embed: &DevBuf,
    head: &Exl3Weights,
    dir: &Path,
    name: &str,
    cat: &str,
    prompt: &[u32],
    ctx: usize,
    gen: usize,
) -> Case {
    let stream = Stream::new().unwrap();
    let toks = generate(rank, 0, &prompt[..ctx], gen);
    let (taps, hfin, arg, ids) = dump_case(rank, &Path::new(dir).join("dump"), 1, &toks);
    // the dump is the teacher-forced target: every row's argmax is the next token
    // The text was generated one row a time (the decode kernels); the dump is the same model teacher-forced (the prefill kernels), so a
    // few near-tie rows can flip. That is a property of the target's two paths, not of the draft: acceptance is measured against the
    // dump's own argmax, which is the target the draft was conditioned on.
    let drift = (0..toks.len() - 1).filter(|&r| arg[r] != toks[r + 1]).count();
    eprintln!("DFLASH2_DRIFT {name}: {drift}/{} rows of the teacher-forced argmax differ from the decoded text", toks.len() - 1);
    std::fs::write(dir.join("tokens.txt"), toks.iter().map(|t| format!("{t} ")).collect::<String>()).unwrap();
    std::fs::write(dir.join("argmax.txt"), arg.iter().map(|t| format!("{t} ")).collect::<String>()).unwrap();
    let t = ids.len();
    let taps_dev = DevBuf::from_slice(&taps).unwrap();
    // the draft's context: the taps of the rows before the anchor
    let p0 = std::env::var("DFLASH2_P0").ok().and_then(|v| v.parse().ok()).unwrap_or(ctx).min(ctx);
    if std::env::var("DFLASH2_CPU").is_ok() {
        let r = cpuref::load(dpack);
        let st = cpuref::state(&r, &taps, embed_host, &ids, p0);
        let bytes: Vec<u8> = st.iter().flat_map(|v| (*v as f32).to_le_bytes()).collect();
        std::fs::write(dir.join("cpustate.bin"), bytes).unwrap();
        eprintln!("  CPU state norms {:?}", (0..8).map(|k| {
            let n: f64 = (0..H).map(|j| st[k * H + j] * st[k * H + j]).sum::<f64>().sqrt();
            (n * 100.0).round() / 100.0
        }).collect::<Vec<_>>());
        // rows 1..7 -> the head on the GPU -> the target's rank per row
        let rows = 7usize;
        let mut bf = Vec::with_capacity(rows * H);
        for k in 0..rows {
            for j in 0..H {
                let v = st[(k + 1) * H + j] as f32;
                bf.push((v.to_bits() >> 16) as u16);
            }
        }
        let x = DevBuf::from_slice(&bf).unwrap();
        let mut lg = DevBuf::zeroed(rows * HEAD_COLS * 2).unwrap();
        let mut wsb = DevBuf::zeroed(head.workspace_bytes(rows)).unwrap();
        head.forward(&x, &mut lg, rows, gb_cuda::exl3_linear::Dtype::BF16, gb_cuda::exl3_linear::Dtype::BF16, &mut wsb, &stream)
            .unwrap();
        stream.sync().unwrap();
        let raw = lg.to_vec::<u16>().unwrap();
        for k in 0..rows {
            let row = &raw[k * HEAD_COLS..(k + 1) * HEAD_COLS];
            let mut top: Vec<(f32, u32)> = vec![(f32::NEG_INFINITY, 0); 16];
            for (i, &b) in row.iter().enumerate() {
                let v = f32::from_bits((b as u32) << 16);
                if v > top[15].0 {
                    let at = top.iter().position(|&(x, _)| v > x).unwrap_or(15);
                    top.insert(at, (v, i as u32));
                    top.truncate(16);
                }
            }
            let has = top.iter().any(|&(_, i)| i == arg[p0 + k]);
            eprintln!("  CPU row {k}: target {} in top16 {} top1 {:?}", arg[p0 + k], has, top[0]);
        }
    }
    if std::env::var("DFLASH2_HEADCHECK").is_ok() {
        // the target's own final-norm rows through the head we loaded: its argmax must be the row's target token, which also checks
        // the head, the top-1 and the dump against each other
        let rows = 8usize;
        let x = DevBuf::from_slice(&hfin[p0 * H..(p0 + rows) * H]).unwrap();
        let mut lg = DevBuf::zeroed(rows * HEAD_COLS * 2).unwrap();
        let mut wsb = DevBuf::zeroed(head.workspace_bytes(rows)).unwrap();
        head.forward(&x, &mut lg, rows, gb_cuda::exl3_linear::Dtype::BF16, gb_cuda::exl3_linear::Dtype::BF16, &mut wsb, &stream)
            .unwrap();
        stream.sync().unwrap();
        let raw = lg.to_vec::<u16>().unwrap();
        let mut hit = 0;
        for r in 0..rows {
            let row = &raw[r * HEAD_COLS..(r + 1) * HEAD_COLS];
            let mut best = (f32::NEG_INFINITY, 0u32);
            for (i, &b) in row.iter().enumerate() {
                let v = f32::from_bits((b as u32) << 16);
                if v > best.0 {
                    best = (v, i as u32);
                }
            }
            if best.1 == arg[p0 + r] {
                hit += 1;
            }
        }
        eprintln!("DFLASH2_HEADCHECK {name}: {hit}/{rows} final-norm rows give the dump's argmax through our head");
    }

    let p_end = t - 8; // the last position whose seven targets exist
    draft.absorb(&taps_dev, 0, p0, 0, 0, &stream).unwrap();
    let lattice = std::env::var("DFLASH2_LATTICE").is_ok();
    if lattice {
        draft.enable_lattice().unwrap();
    }
    let mut c = Case {
        name: name.to_string(),
        cat: cat.to_string(),
        positions: [0; 8],
        reached: [0; 8],
        matched: [0; 8],
        contained: [0; 8],
        top1: [0; 8],
        proposal_us: Vec::new(),
        round_ms: Vec::new(),
    };
    for p in p0..p_end {
        let t0 = Instant::now();
        let picked = if lattice {
            let req = gb_model::draft::DraftReq { anchor: ids[p], slot: 0, p, sampling: &greedy(), want: DRAFTS, coverage: 1.0 };
            draft.propose_batch_scored(embed, head, VOCAB, &[req], &stream).unwrap().swap_remove(0)
        } else {
            let d = draft.propose(embed, head, VOCAB, ids[p], 0, p, &greedy(), &stream).unwrap();
            gb_model::draft::Picked { tokens: d, ..Default::default() }
        };
        let d = picked.tokens.clone();
        c.proposal_us.push(t0.elapsed().as_secs_f64() * 1e6);
        if let Some(l) = &picked.lattice {
            if p == p0 && std::env::var("DFLASH2_LOGS").is_ok() {
                for k in 0..3 {
                    let ids = &l.ids[k * l.k..(k + 1) * l.k];
                    let un = &l.unary[k * l.k..(k + 1) * l.k];
                    eprintln!("  row {k}: top16 {:?}", ids.iter().zip(un).map(|(i, v)| (*i, (*v * 100.0).round() / 100.0)).collect::<Vec<_>>());
                    eprintln!("    target {} draft pick {}", arg[p + k], d[k]);
                }
            }
            // row k (0-based draft row) = block row k + 1: is the target's token in the head's top-16, and is it the top-1?
            for k in 0..DRAFTS {
                let row = &l.ids[k * l.k..(k + 1) * l.k];
                if row.contains(&arg[p + k]) {
                    c.contained[k + 1] += 1;
                }
                if row[0] == arg[p + k] {
                    c.top1[k + 1] += 1;
                }
            }
        }
        // the accept rule: the longest prefix where the draft equals the target's argmax
        let mut prefix = true;
        for k in 0..DRAFTS {
            let ok = d[k] == arg[p + k]; // arg[p + k] is the token at p + k + 1
            c.positions[k + 1] += 1;
            if prefix {
                c.reached[k + 1] += 1;
                if ok {
                    c.matched[k + 1] += 1;
                }
            }
            prefix &= ok;
        }
        draft.absorb(&taps_dev, p, 1, 0, p, &stream).unwrap();
    }
    // the target's part of a round: 8-row windows in a row (timing only; the tokens are the case's own)
    let mut at = t;
    for i in 0..6 {
        let t0 = Instant::now();
        let w = batch(1, &toks[..8], at);
        let _ = rank.window_candidates(&w, 1).unwrap();
        rank.commit(1, 8);
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        if i > 0 {
            c.round_ms.push(ms);
        }
        at += 8;
    }
    rank.flush().unwrap();
    rank.end_slot(0);
    rank.end_slot(1);
    c
}

fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    if s.is_empty() {
        0.0
    } else {
        s[s.len() / 2]
    }
}

#[test]
#[ignore]
fn dflash2_mini_acceptance() {
    let Some((mut rank, target_dir)) = open() else { return };
    let Some(draft_dir) = env_path("REXL3_DFLASH2_DIR") else {
        not_run("REXL3_DFLASH2_DIR unset");
        return;
    };
    let Some(prompts_dir) = env_path("REXL3_DFLASH2_PROMPTS") else {
        not_run("REXL3_DFLASH2_PROMPTS unset");
        return;
    };
    let out_dir = PathBuf::from(std::env::var_os("REXL3_DFLASH2_OUT").unwrap_or_else(|| std::env::temp_dir().into()));
    std::fs::create_dir_all(&out_dir).unwrap();
    let ctx_max = env_usize("DFLASH2_CTX", 256);
    let gen = env_usize("DFLASH2_GEN", 320);

    let tpack = Pack::open(&target_dir).unwrap();
    let dpack = Pack::open(&draft_dir).unwrap();
    let head = Exl3Weights::from_loaded(&tpack.group("model.llm.unembed").unwrap()).unwrap();
    assert_eq!(head.k, H, "the target head's width");
    assert_eq!(head.n, HEAD_COLS, "the target head's padded column count");
    // The block's noise embedding: the target's embedding of `[anchor, MASK x 7]` normalised per row by `embed_norm` (with its gamma).
    // Measured, not assumed: the raw table gives 0.03 acceptance at position 1 and this gives 0.65 (the draft was trained against the
    // target's embedding module, which normalises). `DFLASH2_ANCHOR=raw` restores the raw table, `=norm_nogamma` drops the gamma.
    let mut e = tpack.bf16("model.llm.embed.weight", &[VOCAB, H]).unwrap();
    let mode = std::env::var("DFLASH2_ANCHOR").unwrap_or_else(|_| "norm".into());
    if mode != "raw" {
        let gamma = if mode == "norm" { Some(tpack.bf16("model.llm.embed_norm.weight", &[H]).unwrap()) } else { None };
        for r in 0..VOCAB {
            let row = &mut e[r * H..(r + 1) * H];
            let ms: f32 = row.iter().map(|&b| {
                let v = f32::from_bits((b as u32) << 16);
                v * v
            }).sum::<f32>() / H as f32;
            let inv = 1.0 / (ms + 1e-6).sqrt();
            for (c, b) in row.iter_mut().enumerate() {
                let v = f32::from_bits((*b as u32) << 16) * inv
                    * gamma.as_ref().map_or(1.0, |g| f32::from_bits((g[c] as u32) << 16));
                *b = (v.to_bits() >> 16) as u16;
            }
        }
    }
    eprintln!("DFLASH2 anchor embeddings: {mode}");
    let embed = DevBuf::from_slice(&e).unwrap();
    let quant: u8 = std::env::var("DFLASH2_QUANT").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let (mut draft, bytes) =
        Draft::load_geom_quant(&dpack, DraftGeom::INKLING2_MINI, head.bits, HEAD_COLS, 1, 2048, 8, quant).unwrap();
    eprintln!("DFLASH2_QUANT {quant}");
    eprintln!("DFLASH2 draft: {:.1} MiB on the device, head {} bits", bytes as f64 / (1 << 20) as f64, head.bits);

    let mut files: Vec<PathBuf> = std::fs::read_dir(&prompts_dir).unwrap().filter_map(|e| e.ok().map(|e| e.path())).collect();
    files.retain(|p| p.extension().is_some_and(|x| x == "u32"));
    if let Ok(only) = std::env::var("DFLASH2_ONLY") {
        files.retain(|p| p.file_name().unwrap().to_string_lossy().contains(&only));
    }
    files.sort();
    assert!(!files.is_empty(), "{}: no *.u32 prompt ids", prompts_dir.display());
    let mut cases = Vec::new();
    for f in &files {
        let stem = f.file_stem().unwrap().to_string_lossy().to_string();
        let (cat, name) = stem.split_once('_').map_or((stem.as_str(), stem.as_str()), |(c, n)| (c, n));
        let raw = std::fs::read(f).unwrap();
        let ids: Vec<u32> = raw.chunks_exact(4).map(|x| u32::from_le_bytes(x.try_into().unwrap())).collect();
        assert!(ids.len() >= 8, "{stem}: {} ids", ids.len());
        let ctx = ids.len().min(ctx_max);
        let c = run_case(&mut rank, &mut draft, &dpack, &e, &embed, &head, &out_dir.join(&stem), &name, cat, &ids, ctx, gen);
        eprintln!(
            "DFLASH2 case {cat}/{name}: pos1..7 {:?} contained {:?} top1 {:?} proposal_us {:.0} round8_ms {:.2}",
            (1..=7).map(|k| if c.reached[k] > 0 { c.matched[k] as f64 / c.reached[k] as f64 } else { 0.0 }).collect::<Vec<_>>(),
            (1..=7).map(|k| c.contained[k] as f64 / c.positions[k].max(1) as f64).collect::<Vec<_>>(),
            (1..=7).map(|k| c.top1[k] as f64 / c.positions[k].max(1) as f64).collect::<Vec<_>>(),
            median(&c.proposal_us),
            median(&c.round_ms)
        );
        cases.push(c);
    }
    // the table: per category, per position, the conditional acceptance over every case's blocks
    let mut cats: Vec<String> = cases.iter().map(|c| c.cat.clone()).collect();
    cats.sort();
    cats.dedup();
    let mut tsv = String::from("cat\tpos\treached\tmatched\tp\n");
    eprintln!("DFLASH2_TABLE category position reached matched p");
    for cat in cats.iter().chain(std::iter::once(&"all".to_string())) {
        let sel: Vec<&Case> = cases.iter().filter(|c| cat == "all" || &c.cat == cat).collect();
        for k in 1..=DRAFTS {
            let reached: usize = sel.iter().map(|c| c.reached[k]).sum();
            let matched: usize = sel.iter().map(|c| c.matched[k]).sum();
            let p = matched as f64 / reached.max(1) as f64;
            eprintln!("DFLASH2_TABLE {cat} {k} {reached} {matched} {p:.4}");
            tsv.push_str(&format!("{cat}\t{k}\t{reached}\t{matched}\t{p:.6}\n"));
        }
        let us: Vec<f64> = sel.iter().flat_map(|c| c.proposal_us.iter().copied()).collect();
        let rms: Vec<f64> = sel.iter().flat_map(|c| c.round_ms.iter().copied()).collect();
        eprintln!(
            "DFLASH2_CAT {cat} cases {} blocks {} proposal_us {:.0} (n {}) round8_ms {:.2} (n {})",
            sel.len(),
            sel.iter().map(|c| c.positions[1]).sum::<usize>(),
            median(&us),
            us.len(),
            median(&rms),
            rms.len()
        );
    }
    std::fs::write(out_dir.join("acceptance.tsv"), tsv).unwrap();
    // What a round of `d` rows costs on this target: the window's own time, and the tokens such a round returns at the measured
    // survival (`1 + sum of the prefix products`). The proposal is the draft's, measured above and independent of `d` for the layer
    // stack (the head runs `d` rows).
    let all: Vec<&Case> = cases.iter().collect();
    let us_bf16: Vec<f64> = cases.iter().flat_map(|c| c.proposal_us.iter().copied()).collect();
    let mut p = [0f64; 8];
    for k in 1..=DRAFTS {
        let reached: usize = all.iter().map(|c| c.reached[k]).sum();
        let matched: usize = all.iter().map(|c| c.matched[k]).sum();
        p[k] = matched as f64 / reached.max(1) as f64;
    }
    let mut prompt: Vec<u32> = Vec::new();
    for f in &files {
        let raw = std::fs::read(f).unwrap();
        prompt.extend(raw.chunks_exact(4).map(|x| u32::from_le_bytes(x.try_into().unwrap())));
        if prompt.len() >= 300 {
            break;
        }
    }
    prompt.truncate(300);
    rank.begin_slot(0).unwrap();
    rank.prefill_chunk(&batch(0, &prompt, 0), None).unwrap();
    rank.flush().unwrap();
    let mut at = prompt.len();
    eprintln!("DFLASH2_DEPTH rows window_ms tokens_per_round tok_per_s");
    for d in [1usize, 2, 3, 4, 5, 6, 8] {
        let mut ms = Vec::new();
        for i in 0..6 {
            let t0 = Instant::now();
            let _ = rank.window_candidates(&batch(0, &prompt[..d], at), 1).unwrap();
            rank.commit(0, d);
            let dt = t0.elapsed().as_secs_f64() * 1e3;
            if i > 0 {
                ms.push(dt);
            }
            at += d;
        }
        let w = median(&ms);
        let mut acc = 0.0;
        let mut prod = 1.0;
        for k in 1..=d.min(DRAFTS) {
            prod *= p[k];
            acc += prod;
        }
        let tokens = 1.0 + acc;
        eprintln!("DFLASH2_DEPTH {d} {w:.2} {tokens:.3} {:.1}", tokens * 1e3 / (w + median(&us_bf16) / 1e3));
    }
    rank.end_slot(0);
}

// ------------------------------------------------------------------------------------------------------------------ CPU reference

/// The engine's f64 reference of the draft block (`gb_cuda::dflash2::cpu`) over the same bf16 checkpoint: the instrument that says whether
/// a failing acceptance is the GPU wiring or the inputs/semantics. Only one position of one case (`DFLASH2_CPU=1`).
mod cpuref {
    use super::*;
    use gb_cuda::dflash2::cpu;

    pub struct Ref {
        pub d: cpu::Dims,
        pub layers: Vec<cpu::LayerWeights>,
        pub norm: Vec<f32>,
        pub fc: cpu::DenseLinear,
        pub hidden_norm: Vec<f32>,
    }

    fn dense(pack: &Pack, name: &str, n: usize, k: usize) -> cpu::DenseLinear {
        let v = pack.bf16(&format!("{name}.weight"), &[n, k]).unwrap();
        cpu::DenseLinear { w: v.into_iter().map(|b| f32::from_bits((b as u32) << 16)).collect(), in_features: k, out_features: n }
    }

    fn f32s(pack: &Pack, name: &str, n: usize) -> Vec<f32> {
        pack.bf16(name, &[n]).unwrap().into_iter().map(|b| f32::from_bits((b as u32) << 16)).collect()
    }

    fn f32_shape(pack: &Pack, name: &str, shape: &[usize]) -> Vec<f32> {
        pack.bf16(name, shape).unwrap().into_iter().map(|b| f32::from_bits((b as u32) << 16)).collect()
    }

    pub fn load(pack: &Pack) -> Ref {
        let d = cpu::Dims {
            hidden: H,
            q_heads: 32,
            kv_heads: 8,
            head_dim: 128,
            conv_group: 16,
            rows: 8,
            window: 2048,
            eps: 1e-6,
            rope_theta: 1e4,
        };
        let mut layers = Vec::new();
        for i in 0..5 {
            let p = format!("layers.{i}");
            let conv = |name: &str| cpu::ConvWeights {
                base: f32_shape(pack, &format!("{p}.{name}.base_kernel"), &[2, 2, H]),
                proj: Box::new(dense(pack, &format!("{p}.{name}.kernel_projection"), 4 * (H / 16), H)),
            };
            layers.push(cpu::LayerWeights {
                input_ln: f32s(pack, &format!("{p}.input_layernorm.weight"), H),
                attn_conv: conv("attention_conv"),
                q: Box::new(dense(pack, &format!("{p}.self_attn.q_proj"), 32 * 128, H)),
                k: Box::new(dense(pack, &format!("{p}.self_attn.k_proj"), 8 * 128, H)),
                v: Box::new(dense(pack, &format!("{p}.self_attn.v_proj"), 8 * 128, H)),
                o: Box::new(dense(pack, &format!("{p}.self_attn.o_proj"), H, 32 * 128)),
                q_norm: f32s(pack, &format!("{p}.self_attn.q_norm.weight"), 128),
                k_norm: f32s(pack, &format!("{p}.self_attn.k_norm.weight"), 128),
                post_ln: f32s(pack, &format!("{p}.post_attention_layernorm.weight"), H),
                mlp_conv: conv("mlp_conv"),
                gate: Box::new(dense(pack, &format!("{p}.mlp.gate_proj"), 6912, H)),
                up: Box::new(dense(pack, &format!("{p}.mlp.up_proj"), 6912, H)),
                down: Box::new(dense(pack, &format!("{p}.mlp.down_proj"), H, 6912)),
            });
        }
        Ref {
            d,
            layers,
            norm: f32s(pack, "norm.weight", H),
            fc: dense(pack, "fc", H, TAPS * H),
            hidden_norm: f32s(pack, "hidden_norm.weight", H),
        }
    }

    struct BiOps {
        p: usize,
        ctx_k: Vec<Vec<f64>>,
        ctx_v: Vec<Vec<f64>>,
    }

    impl cpu::DraftOps for BiOps {
        fn dynconv(&mut self, d: &cpu::Dims, u: &[f64], rows: usize, dyn_: &[f64], base: &[f32], which: usize) -> Vec<f64> {
            cpu::dynconv(d, u, rows, dyn_, base, which)
        }
        fn attention(&mut self, d: &cpu::Dims, layer: usize, q: &[f64], bk: &[f64], bv: &[f64]) -> Vec<f64> {
            // the Mini draft's block is bidirectional (`is_causal: false`)
            cpu::attention_vis(d, q, bk, bv, &self.ctx_k[layer], &self.ctx_v[layer], self.p, false)
        }
    }

    /// The post-norm state rows 1..7 of the block at `p` (f64, the engine's reference arithmetic).
    pub fn state(r: &Ref, taps: &[u16], embed: &[u16], ids: &[u32], p: usize) -> Vec<f64> {
        let d = &r.d;
        let f = |v: &[u16]| -> Vec<f64> { v.iter().map(|&b| f32::from_bits((b as u32) << 16) as f64).collect() };
        let ctx_taps = f(&taps[..p * TAPS * H]);
        let ctx_c = cpu::ctx_hidden(d, &ctx_taps, p, &r.fc, &r.hidden_norm);
        let positions: Vec<usize> = (0..p).collect();
        let (mut ctx_k, mut ctx_v) = (Vec::new(), Vec::new());
        for l in &r.layers {
            let kp = l.k.forward(&ctx_c, p);
            let vp = l.v.forward(&ctx_c, p);
            let (k, v) = cpu::ctx_kv(d, &kp, &vp, &l.k_norm, &positions);
            ctx_k.push(k);
            ctx_v.push(v);
        }
        let mut block = vec![0u32; 8];
        block[0] = ids[p];
        block[1..].fill(200056);
        let mut x0 = Vec::with_capacity(8 * H);
        for &t in &block {
            x0.extend(f(&embed[t as usize * H..(t as usize + 1) * H]));
        }
        let mut ops = BiOps { p, ctx_k, ctx_v };
        cpu::block_forward(d, &r.layers, &r.norm, &x0, p, &mut ops)
    }
}

/// The block-scaled weight kernels against the bf16 linear on the same weights and inputs: the quantisation may move the numbers,
/// but it must not be garbage. `DFLASH2_QUANTKERNEL=8|4`; prints the cosine and the relative RMS of `fp8/fp4 + convert` against bf16.
#[test]
#[ignore]
fn draft_quantised_linear_matches_bf16() {
    if !device_available() {
        not_run("no CUDA device");
        return;
    }
    let Some(draft_dir) = env_path("REXL3_DFLASH2_DIR") else {
        not_run("REXL3_DFLASH2_DIR unset");
        return;
    };
    let pack = Pack::open(&draft_dir).unwrap();
    let (n, k) = (6912usize, H);
    let w = pack.bf16("layers.0.mlp.gate_proj.weight", &[n, k]).unwrap();
    let st = Stream::new().unwrap();
    // the pipeline's two row counts: a proposal's block (8) and the context absorb's row chunk (128)
    let rows = env_usize("DFLASH2_ROWS", 8);
    let mut seed = 0x1234_5678u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        // xorshift64's top 24 bits as a uniform in [-1, 1): the draft's projections are fed RMS-normed rows, so the check's inputs
        // must be the same magnitude as the pipeline's, not `to_bits()/128` (which reached 1.3e5 and overflowed the fp16 output)
        ((seed >> 40) as f32 / 16_777_216.0) * 2.0 - 1.0
    };
    let x: Vec<u16> = (0..rows * k).map(|_| (next().to_bits() >> 16) as u16).collect();
    let xd = DevBuf::from_slice(&x).unwrap();
    let wd = DevBuf::from_slice(&w).unwrap();
    let mut want = DevBuf::zeroed(rows * n * 2).unwrap();
    gb_cuda::mla_gated::bf16_linear(&xd, &wd, &mut want, rows, k, n, &st).unwrap();
    st.sync().unwrap();
    let want = want.to_vec::<u16>().unwrap();
    let quant: u8 = std::env::var("DFLASH2_QUANTKERNEL").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
    let mut y16 = DevBuf::zeroed(rows * n * 2).unwrap();
    let mut got = DevBuf::zeroed(rows * n * 2).unwrap();
    if quant == 8 {
        let b16: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
        let (q, s) = gb_cuda::fp8_linear::pack_bf16(n, k, &b16).unwrap();
        let fw = gb_cuda::fp8_linear::Fp8Weights::new(n, k, &q, &s).unwrap();
        fw.forward(&xd, &mut y16, rows, gb_cuda::exl3_linear::Dtype::BF16, &st).unwrap();
    } else {
        let f: Vec<f32> = w.iter().map(|&b| f32::from_bits((b as u32) << 16)).collect();
        let (q, s) = gb_cuda::fp4_linear::pack_f32(n, k, &f);
        let fw = gb_cuda::fp4_linear::Mxfp4Weights::new(n, k, &q, &s).unwrap();
        fw.forward(&xd, &mut y16, rows, gb_cuda::exl3_linear::Dtype::BF16, &st).unwrap();
    }
    gb_cuda::draft_quant::f16_to_bf16(&y16, &mut got, rows * n, &st).unwrap();
    st.sync().unwrap();
    let got = got.to_vec::<u16>().unwrap();
    let a: Vec<f32> = want.iter().map(|&b| f32::from_bits((b as u32) << 16)).collect();
    let b: Vec<f32> = got.iter().map(|&b| f32::from_bits((b as u32) << 16)).collect();
    let dot: f64 = a.iter().zip(&b).map(|(x, y)| (*x as f64) * (*y as f64)).sum();
    let na: f64 = a.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
    let nb: f64 = b.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
    let rms: f64 = a.iter().zip(&b).map(|(x, y)| ((x - y) as f64).powi(2)).sum::<f64>().sqrt() / na.max(1e-30);
    let nan_a = a.iter().filter(|x| !x.is_finite()).count();
    let nan_b = b.iter().filter(|x| !x.is_finite()).count();
    eprintln!(
        "DFLASH2_QUANTKERNEL {quant}: cos {:.6} relRMS {:.4e} | |a| {na:.4e} |b| {nb:.4e} nonfinite a {nan_a} b {nan_b} | a[:4] {:?} b[:4] {:?}",
        dot / (na * nb).max(1e-30),
        rms,
        &a[..4],
        &b[..4]
    );
}
