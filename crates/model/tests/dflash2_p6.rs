// SPDX-License-Identifier: Apache-2.0
//! DFlash 2 (P6.0, lab): the checkpoint's inventory and the proposal's weight-read floor.
//!
//! `incoai/Inkling-2-Mini-DFlash2` @ `4f9088ea` is a bf16 draft model of its own architecture (`DFlash2DraftModel`): 5 sliding layers of Qwen3
//! shape, a two-tap *dynamic* grouped convolution on each of the attention and MLP paths, and a candidate selector instead of DSpark's
//! Markov chain head. This file holds the two measurements P6.0 needs before a port:
//!
//! * [`dflash2_checkpoint_inventory`] parses the safetensors header the loader has to map — every tensor's name, shape and dtype, checked
//!   against the config's geometry — and prints the bytes a proposal streams. Header only: no GPU, no weights.
//! * [`dflash2_proposal_weight_bandwidth`] (`#[ignore]`, lab) streams a bf16 weight of the drafter's own size through the engine's bf16
//!   linear at one row and prints the microseconds and the GB/s: the floor a proposal cannot go below, since a proposal reads every layer
//!   weight once.

use gb_cuda::inkling2::linear::{linear, LinOut};
use gb_cuda::moe::EventTimer;
use gb_cuda::{device_available, DevBuf, Stream};

/// The DFlash 2 geometry, from the checkpoint's `config.json` (asserted below).
const H: usize = 2304;
const LAYERS: usize = 5;
const HEADS: usize = 32;
const KV_HEADS: usize = 8;
const HEAD_DIM: usize = 128;
const INTER: usize = 6912;
const TAPS: usize = 4;
const VOCAB: usize = 201024;
const CONV_GROUPS: usize = H / 16; // conv_group_size 16
const CONV_KERNEL: usize = 2;
const SELECTOR_RANK: usize = 256;
const SELECTOR_TOP_K: usize = 16;

fn draft_dir() -> Option<std::path::PathBuf> {
    let d = std::path::PathBuf::from(std::env::var_os("REXL3_DFLASH2_DIR")?);
    d.join("model.safetensors").is_file().then_some(d)
}

/// The safetensors header: (name -> (dtype, shape, bytes)), and the data's total.
fn safetensors_header(
    path: &std::path::Path,
) -> (std::collections::BTreeMap<String, (String, Vec<usize>, usize)>, usize) {
    use std::io::Read;
    let mut f = std::fs::File::open(path).expect("the checkpoint");
    let mut len = [0u8; 8];
    f.read_exact(&mut len).unwrap();
    let n = u64::from_le_bytes(len) as usize;
    let mut buf = vec![0u8; n];
    f.read_exact(&mut buf).unwrap();
    let v: serde_json::Value = serde_json::from_slice(&buf).expect("the header is JSON");
    let mut out = std::collections::BTreeMap::new();
    let mut total = 0usize;
    for (k, t) in v.as_object().unwrap() {
        if k == "__metadata__" {
            continue;
        }
        let shape: Vec<usize> = t["shape"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
        let off = t["data_offsets"].as_array().unwrap();
        let bytes = (off[1].as_u64().unwrap() - off[0].as_u64().unwrap()) as usize;
        total += bytes;
        out.insert(k.clone(), (t["dtype"].as_str().unwrap().to_string(), shape, bytes));
    }
    (out, total)
}

/// The checkpoint's inventory against the geometry a port would hard-code: 5 layers of (norm, q/k/v with q/k-norms, o, norm,
/// gate/up/down, an attention conv and an MLP conv), the 4-tap `fc`, `hidden_norm`, `norm`, and the selector's projection and two
/// codebooks. Every tensor bf16, every shape the config's.
#[test]
fn dflash2_checkpoint_inventory() {
    let Some(dir) = draft_dir() else {
        eprintln!("REXL3_DFLASH2_DIR unset (or no model.safetensors): not run");
        return;
    };
    let cfg: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
    let d = &cfg["dflash_config"];
    assert_eq!(cfg["hidden_size"].as_u64().unwrap() as usize, H);
    assert_eq!(cfg["num_hidden_layers"].as_u64().unwrap() as usize, LAYERS);
    assert_eq!(cfg["num_attention_heads"].as_u64().unwrap() as usize, HEADS);
    assert_eq!(cfg["num_key_value_heads"].as_u64().unwrap() as usize, KV_HEADS);
    assert_eq!(cfg["head_dim"].as_u64().unwrap() as usize, HEAD_DIM);
    assert_eq!(cfg["intermediate_size"].as_u64().unwrap() as usize, INTER);
    assert_eq!(cfg["vocab_size"].as_u64().unwrap() as usize, VOCAB);
    assert_eq!(d["block_size"].as_u64().unwrap() as usize, 8);
    assert_eq!(d["conv_group_size"].as_u64().unwrap() as usize, 16);
    assert_eq!(d["conv_kernel_size"].as_u64().unwrap() as usize, CONV_KERNEL);
    assert_eq!(d["selector_rank"].as_u64().unwrap() as usize, SELECTOR_RANK);
    assert_eq!(d["selector_top_k"].as_u64().unwrap() as usize, SELECTOR_TOP_K);
    assert_eq!(d["target_layer_ids"], serde_json::json!([5, 23, 41, 48]));
    assert_eq!(d["mask_token_id"].as_u64(), Some(200056));
    assert_eq!(cfg["layer_types"].as_array().unwrap().len(), LAYERS);
    assert!(cfg["layer_types"].as_array().unwrap().iter().all(|t| t == "sliding_attention"));
    assert_eq!(cfg["sliding_window"].as_u64().unwrap() as usize, 2048);

    let (h, bytes) = safetensors_header(&dir.join("model.safetensors"));
    let want = |k: &str, s: &[usize]| {
        let (dt, shape, _) = h.get(k).unwrap_or_else(|| panic!("{k} is missing"));
        assert_eq!(dt, "BF16", "{k}");
        assert_eq!(shape, s, "{k}");
    };
    want("fc.weight", &[H, TAPS * H]);
    want("hidden_norm.weight", &[H]);
    want("norm.weight", &[H]);
    want("candidate_selector.hidden_projection.weight", &[SELECTOR_RANK, H]);
    want("candidate_selector.predecessor_codebook", &[VOCAB, SELECTOR_RANK]);
    want("candidate_selector.successor_codebook", &[VOCAB, SELECTOR_RANK]);
    for l in 0..LAYERS {
        let p = |s: &str| format!("layers.{l}.{s}");
        want(&p("input_layernorm.weight"), &[H]);
        want(&p("post_attention_layernorm.weight"), &[H]);
        want(&p("self_attn.q_proj.weight"), &[HEADS * HEAD_DIM, H]);
        want(&p("self_attn.k_proj.weight"), &[KV_HEADS * HEAD_DIM, H]);
        want(&p("self_attn.v_proj.weight"), &[KV_HEADS * HEAD_DIM, H]);
        want(&p("self_attn.o_proj.weight"), &[H, HEADS * HEAD_DIM]);
        want(&p("self_attn.q_norm.weight"), &[HEAD_DIM]);
        want(&p("self_attn.k_norm.weight"), &[HEAD_DIM]);
        want(&p("mlp.gate_proj.weight"), &[INTER, H]);
        want(&p("mlp.up_proj.weight"), &[INTER, H]);
        want(&p("mlp.down_proj.weight"), &[H, INTER]);
        // the two-tap dynamic grouped convolution: a static base per half, and the dynamic kernel projection (2 halves x 2 taps x groups)
        for c in ["attention_conv", "mlp_conv"] {
            want(&p(&format!("{c}.base_kernel")), &[2, CONV_KERNEL, H]);
            want(&p(&format!("{c}.kernel_projection.weight")), &[2 * CONV_KERNEL * CONV_GROUPS, H]);
        }
    }
    assert_eq!(h.len(), 6 + LAYERS * 15, "the inventory's tensor count");
    // the weights a proposal streams: everything but the two codebooks (only the picked candidates' rows are read)
    let codebooks = 2 * VOCAB * SELECTOR_RANK * 2;
    eprintln!(
        "dflash2 inventory: {} tensors, {:.1} MB a checkpoint, {:.1} MB streamed a proposal (all but the {:.1} MB of codebooks)",
        h.len(),
        bytes as f64 / 1e6,
        (bytes - codebooks) as f64 / 1e6,
        codebooks as f64 / 1e6
    );
}

/// The floor of a proposal: a bf16 linear at one row over the drafter's streamed weight bytes, through the engine's own bf16 kernel, on the
/// node the port would run on. Prints the microseconds and the GB/s.
#[test]
#[ignore]
fn dflash2_proposal_weight_bandwidth() {
    if !device_available() {
        eprintln!("no CUDA device: not run");
        return;
    }
    let Some(dir) = draft_dir() else {
        eprintln!("REXL3_DFLASH2_DIR unset: not run");
        return;
    };
    let (_, bytes) = safetensors_header(&dir.join("model.safetensors"));
    let codebooks = 2 * VOCAB * SELECTOR_RANK * 2;
    let proposal_mb = (bytes - codebooks) as f64 / 1e6;
    let st = Stream::new().unwrap();
    let timer = EventTimer::new(2).unwrap();
    // one bf16 weight of the drafter's streamed size: n rows of the 2,304-wide hidden
    let (k, n) = (H, ((bytes - codebooks) / 2) / H);
    let w = DevBuf::zeroed(n * k * 2).unwrap();
    let x = DevBuf::zeroed(k * 2).unwrap();
    let mut y = DevBuf::zeroed(n * 2).unwrap();
    let (mut best, mut tot) = (f64::MAX, 0f64);
    for it in 0..6 {
        timer.record(0, &st).unwrap();
        linear(&x, k, &w, &mut y, n, 1, k, n, LinOut::Bf16, &st).unwrap();
        timer.record(1, &st).unwrap();
        let us = timer.ms(0, 1).unwrap() as f64 * 1e3;
        if it > 0 {
            tot += us;
            best = best.min(us);
        }
    }
    let med = tot / 5.0;
    eprintln!(
        "dflash2 proposal weight read: {:.1} MB as one bf16 linear (n {n} x k {k}) at one row: {:.0} us median of 5, {:.0} us best, \
         {:.0} GB/s median, {:.0} GB/s best",
        proposal_mb,
        med,
        best,
        proposal_mb * 1e3 / med,
        proposal_mb * 1e3 / best
    );
}
