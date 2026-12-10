//! Probe: dump one DFlash2 draft round's tensors and picks on a real prompt so a reference forward (outside this tree) can be
//! compared against them, tensor by tensor. Not a correctness gate (the gate is `flash_next_dflash2.rs`): this exists to find a
//! semantic misalignment that leaves the stream bit-identical and only moves acceptance.
//!
//! ```text
//! REXL3_FLASH_NEXT_DIR=~/models/<target> REXL3_FN_DRAFT_DIR=~/models/<draft> REXL3_PROBE_OUT=/tmp/probe \
//!   cargo test --release -p gb-server --test qwen4_draft_probe -- --ignored --nocapture --test-threads=1
//! ```
//!
//! Writes to `$REXL3_PROBE_OUT`:
//! * `taps.u16`: bf16 `[rows][5 * hidden]`, the target's taps of every committed position `0..rows`;
//! * `rounds.json`: per round the anchor's position and id, the target's next token, the draft's picks (id, score, margin) and the
//!   selector lattice (top-k ids, unary scores, edge terms);
//! * `trace_<r>.u16`: the round's block input, every layer's residual stream and the post-norm rows, bf16 `[8][hidden]` each;
//! * `ring_<r>_<l>.u16`: layer `l`'s context K ring of the slot, bf16 `[cap][kv_heads][128]`.
use gb_engine::RowRequest;
use gb_model::families::qwen_flash_next::dflash;
use gb_model::families::qwen_flash_next::engine::load_draft;
use gb_model::families::qwen_flash_next::model::{DflashAsk, FlashNextModel, ModelOptions};
use gb_model::families::qwen_flash_next::weights::WeightMap;
use gb_model::forward::PrefillPath;
use gb_model::rows::RowBatch;
use gb_server::tokenizer::ToksEngine;
use std::io::Write;
use std::path::{Path, PathBuf};

const SLOTS: usize = 4;
const PAGES: usize = 96;
const MAX_CONTEXT: usize = 8192;
const CHUNK: usize = 1024;
const ROUNDS: usize = 12;

fn env_path(k: &str) -> Option<PathBuf> {
    std::env::var_os(k).map(PathBuf::from)
}

fn write_u16(path: &Path, v: &[u16]) {
    let mut bytes = Vec::with_capacity(v.len() * 2);
    for &x in v {
        bytes.extend_from_slice(&x.to_le_bytes());
    }
    std::fs::write(path, bytes).unwrap();
}

fn prefill(m: &mut FlashNextModel, slot: usize, prompt: &[u32], taps: &mut Vec<u16>, out: &Path) -> u32 {
    m.begin_slot(slot).unwrap();
    m.set_dflash_from(slot, dflash::ctx_from(prompt.len(), &[], 0));
    let path = PrefillPath::for_prompt(prompt.len());
    let mut at = 0;
    let mut first = None;
    while at < prompt.len() {
        let end = (at + CHUNK).min(prompt.len());
        let b = RowBatch::from_requests(&[RowRequest { slot, first_position: at as u64, tokens: prompt[at..end].to_vec() }]);
        if let Some(c) = m.prefill_chunk(&b, path, (end == prompt.len()).then_some(1)).unwrap() {
            first = Some(c.ids[0] as u32);
        }
        taps.extend(m.dflash_tap_rows(end - at).unwrap());
        at = end;
    }
    write_u16(&out.join("taps.u16"), taps);
    first.unwrap()
}

/// The next token the target chooses after one more row (the serial step the probe compares the draft against).
fn next_token(m: &mut FlashNextModel, slot: usize, token: u32, position: usize) -> u32 {
    let b = RowBatch::from_requests(&[RowRequest { slot, tokens: vec![token], first_position: position as u64 }]);
    let c = m.window_candidates(&b, 1).unwrap();
    c.ids[0] as u32
}

#[test]
#[ignore]
fn a_draft_round_against_a_reference_forward() {
    let (Some(dir), Some(draft), Some(out)) =
        (env_path("REXL3_FLASH_NEXT_DIR"), env_path("REXL3_FN_DRAFT_DIR"), env_path("REXL3_PROBE_OUT"))
    else {
        eprintln!("not run: needs REXL3_FLASH_NEXT_DIR, REXL3_FN_DRAFT_DIR and REXL3_PROBE_OUT");
        return;
    };
    std::fs::create_dir_all(&out).unwrap();
    let text = match env_path("REXL3_PROBE_TEXT_FILE") {
        Some(f) => std::fs::read_to_string(f).unwrap(),
        None => std::env::var("REXL3_PROBE_TEXT").unwrap_or_else(|_| {
            "def parse_headers(raw):\n    \"\"\"Split an HTTP request into its start line and headers.\"\"\"\n    head, _, body = raw.partition".to_string()
        }),
    };
    let rounds_n: usize = std::env::var("REXL3_PROBE_ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(12);
    let tok = ToksEngine::from_file(&dir.join("tokenizer.json")).unwrap();
    let mut ids = tok.encode(&text).unwrap();
    if ids.len() > 200 {
        ids.truncate(200);
    }
    eprintln!("prompt: {} tokens", ids.len());

    let opts = ModelOptions { slots: SLOTS, kv_pages: PAGES, max_context: MAX_CONTEXT, prefill_rows: CHUNK, warm: false };
    let mut m = FlashNextModel::load_with(&dir, opts, false).unwrap();
    let weights = WeightMap::from_dir(&dir, &m.cfg).unwrap();
    let d = load_draft(&draft, &m.cfg, &weights, SLOTS, CHUNK, 0).unwrap();
    eprintln!("draft: {} ({}, {})", d.check.fingerprint, d.form, d.check.geometry);
    m.enable_dflash(d.draft, d.weight_bytes, d.sub_head_bytes).unwrap();
    {
        let dr = &mut m.dflash_mut().unwrap().draft;
        dr.enable_lattice().unwrap();
        dr.trace_on(dr.block).unwrap();
    }

    let mut taps: Vec<u16> = Vec::new();
    let first = prefill(&mut m, 0, &ids, &mut taps, &out);
    let mut toks = ids.clone();
    toks.push(first);
    let mut rounds = Vec::new();
    for r in 0..rounds_n {
        let (p, anchor) = (toks.len() - 1, *toks.last().unwrap());
        let picks = m.dflash_probe(&[DflashAsk { slot: 0, tokens: &toks, depth: 7, sampling: None }]).unwrap();
        let picked = &picks[0];
        let next = next_token(&mut m, 0, anchor, p);
        m.commit(0, 1);
        // the tap row of the row just fed (position p)
        let row = m.dflash_tap_rows(1).unwrap();
        assert_eq!(row.len(), 5 * m.cfg.hidden);
        taps.extend(row);
        write_u16(&out.join("taps.u16"), &taps);
        let (block_in, layers, post_norm) = m.dflash_trace().unwrap().expect("trace is on");
        let hidden = m.cfg.hidden;
        write_u16(&out.join(format!("trace_{r}_in.u16")), &block_in);
        for (l, v) in layers.iter().enumerate() {
            write_u16(&out.join(format!("trace_{r}_l{l}.u16")), v);
            let _ = hidden;
        }
        write_u16(&out.join(format!("trace_{r}_norm.u16")), &post_norm);
        {
            let dr = &m.dflash().unwrap().draft;
            for l in 0..5 {
                write_u16(&out.join(format!("ring_{r}_l{l}.u16")), &dr.debug_ring_k(0, l, &m.stream).unwrap());
            }
        }
        let lattice = picked.lattice.as_ref().expect("lattice capture is on");
        rounds.push(serde_json::json!({
            "round": r,
            "p": p,
            "anchor": anchor,
            "target_next": next,
            "picks": picked.tokens,
            "score": picked.score,
            "margin": picked.margin,
            "lat_rows": lattice.rows,
            "lat_k": lattice.k,
            "lat_ids": lattice.ids,
            "lat_unary": lattice.unary,
            "lat_edge": lattice.edge,
            "restricted_head": lattice.restricted_head,
        }));
        eprintln!(
            "round {r}: p={p} anchor={anchor} target={next} picks={:?} ok={}",
            picked.tokens,
            picked.tokens.first() == Some(&next)
        );
        toks.push(next);
    }
    // the accepted prefix of every round's picks against the target's own continuation (the serial stream)
    let nexts: Vec<u32> = rounds.iter().map(|r| r["target_next"].as_u64().unwrap() as u32).collect();
    let (mut full, mut trimmed) = (0usize, 0usize);
    for (i, r) in rounds.iter().enumerate() {
        let picks: Vec<u32> = r["picks"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
        let margins: Vec<f32> = r["margin"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
        let want: Vec<u32> = nexts[i..].to_vec();
        let acc_full = picks.iter().zip(&want).take_while(|(a, b)| a == b).count();
        // the served truncation keeps the first low-margin pick and drops the rest
        let keep = margins.iter().position(|&m| m < 2.0).map_or(picks.len(), |j| j + 1);
        let acc_trim = picks[..keep].iter().zip(&want).take_while(|(a, b)| a == b).count();
        full += acc_full;
        trimmed += acc_trim;
    }
    eprintln!(
        "over {rounds_n} rounds: full depth {:.2} tokens a round, margin-2 {:.2}",
        1.0 + full as f64 / rounds.iter().len() as f64,
        1.0 + trimmed as f64 / rounds.iter().len() as f64
    );
    let meta = serde_json::json!({
        "hidden": m.cfg.hidden,
        "rows": taps.len() / (5 * m.cfg.hidden),
        "prompt": ids,
        "rounds": rounds,
    });
    let mut f = std::fs::File::create(out.join("rounds.json")).unwrap();
    f.write_all(serde_json::to_string_pretty(&meta).unwrap().as_bytes()).unwrap();
    eprintln!("wrote {} tap rows to {}", meta["rows"], out.display());
}
