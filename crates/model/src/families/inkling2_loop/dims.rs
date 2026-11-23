//! The dimensions of one Mini pack, from the config: what the host half of the family reads where the Small's code reads a constant.
//!
//! The Small's device code bakes its dimensions in (`HIDDEN = 4608`, `NQ = 12`, `GQA = 6`, ...). The loop family's host code never
//! does: every size below is a function of [`Inkling2LoopConfig`], so the memory model, the bind and the launch parameters follow
//! the pack. The device kernels keep their compile-time constants until their lanes parameterise them;
//! [`device_constant_gaps`] lists, with file and line, each constant of the Small's device code whose value is not the Mini's, so a
//! kernel lane starts from a checked list and a stale entry fails a test.

use super::config::Inkling2LoopConfig;

/// Every size of the target, the drafter and the vision tower that a kernel, a buffer or a bind needs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Dims {
    // ---- target
    pub hidden: usize,
    pub layers: usize,
    pub visits: usize,
    /// Routed expert width (gate and up output, down input).
    pub inter: usize,
    pub experts: usize,
    pub topk: usize,
    /// Rows of the padded embedding and unembed tables, and the rows that are real tokens.
    pub vocab: usize,
    pub vocab_valid: usize,
    pub heads: usize,
    pub kv_heads: usize,
    /// Query heads per KV head.
    pub gqa: usize,
    pub head_dim: usize,
    pub d_rel: usize,
    pub rel_extent: usize,
    pub window: usize,
    /// Positions a sliding visit's ring holds: the window plus the drafted rows a verify step appends.
    pub ring_rows: usize,
    /// Raw inputs a short convolution keeps (`kernel - 1`).
    pub conv_taps: usize,
    /// `heads x head_dim`: the query width and the attention output's input width.
    pub q_width: usize,
    /// `kv_heads x head_dim`: the key width (and the value width).
    pub kv_width: usize,
    /// One position's K and V in a ring: `2 x kv_width`.
    pub kv_row: usize,
    /// `heads x d_rel`: the relative-position query width.
    pub r_width: usize,
    /// The q-side projection's columns: `q | gate | r | sink`.
    pub q_side_cols: usize,
    /// The k- or v-side projection's columns on a global visit: `k | dynamic conv taps` (`kv_heads x conv kernel`).
    pub kv_side_cols_global: usize,
    /// Tokens of a KV page.
    pub page_tokens: usize,
    /// Bytes one token takes in one global visit's int8 pages: K and V values plus one exponent byte per KV head each.
    pub kv8_bytes_per_token_per_visit: usize,
    /// Controller input width: the pair of normalised streams (`2 x hidden`).
    pub controller_in: usize,
    pub gate_rank: usize,
    // ---- drafter
    pub draft_hidden: usize,
    pub draft_layers: usize,
    pub draft_heads: usize,
    pub draft_kv_heads: usize,
    pub draft_gqa: usize,
    pub draft_head_dim: usize,
    pub draft_inter: usize,
    /// Target features a committed row brings (`target_layer_ids`).
    pub draft_taps: usize,
    /// Elements of one row of taps.
    pub draft_tap_row: usize,
    /// Feature mixes: one a draft layer, then the Markov head's.
    pub draft_mixes: usize,
    pub draft_block: usize,
    pub draft_tokens: usize,
    pub draft_ring_rows: usize,
    pub markov_rank: usize,
    /// The Markov cell's input and output widths: `[state | previous-token | hidden | f_rnn]` and `[gate | candidate | out]`.
    pub rnn_in: usize,
    pub rnn_out: usize,
    // ---- vision
    pub vision_width: usize,
    pub vision_heads: usize,
    pub vision_head_dim: usize,
    pub vision_mlp: usize,
    pub vision_layers: usize,
    pub patch: usize,
    pub patch_k: usize,
    /// `patch_k` rounded up to the next multiple of 64 (the Small pads 1,200 to 1,216).
    pub patch_k_pad: usize,
    pub merged: usize,
    pub proj_hidden: usize,
    /// The width of the rows the projector hands the language model.
    pub out_hidden: usize,
}

impl Dims {
    pub fn from_config(c: &Inkling2LoopConfig) -> Self {
        let (m, v) = (&c.mtp, &c.vision);
        let patch_k = v.patch_features();
        Self {
            hidden: c.hidden,
            layers: c.layers,
            visits: c.visits(),
            inter: c.moe_intermediate,
            experts: c.experts,
            topk: c.experts_per_tok,
            vocab: c.vocab,
            vocab_valid: c.unpadded_vocab,
            heads: c.heads,
            kv_heads: c.kv_heads,
            gqa: c.heads / c.kv_heads,
            head_dim: c.head_dim,
            d_rel: c.d_rel,
            rel_extent: c.rel_extent,
            window: c.sliding_window,
            ring_rows: c.sliding_window + m.draft_tokens(),
            conv_taps: c.sconv_kernel - 1,
            q_width: c.heads * c.head_dim,
            kv_width: c.kv_heads * c.head_dim,
            kv_row: 2 * c.kv_heads * c.head_dim,
            r_width: c.heads * c.d_rel,
            q_side_cols: 2 * c.heads * c.head_dim + c.heads * c.d_rel + c.heads,
            kv_side_cols_global: c.kv_heads * c.head_dim + c.kv_heads * c.sconv_kernel,
            page_tokens: 256,
            kv8_bytes_per_token_per_visit: 2 * c.kv_heads * (c.head_dim + 1),
            controller_in: 2 * c.hidden,
            gate_rank: c.loop_cfg.gate_rank,
            draft_hidden: m.hidden,
            draft_layers: m.layers,
            draft_heads: m.heads,
            draft_kv_heads: m.kv_heads,
            draft_gqa: m.heads / m.kv_heads,
            draft_head_dim: m.head_dim,
            draft_inter: m.intermediate,
            draft_taps: m.target_layer_ids.len(),
            draft_tap_row: m.target_layer_ids.len() * m.hidden,
            draft_mixes: m.layers + 1,
            draft_block: m.block_size,
            draft_tokens: m.draft_tokens(),
            draft_ring_rows: m.window + m.block_size,
            markov_rank: m.markov_rank,
            rnn_in: 2 * m.markov_rank + 2 * m.hidden,
            rnn_out: 3 * m.markov_rank,
            vision_width: v.hidden,
            vision_heads: v.heads,
            vision_head_dim: v.head_dim(),
            vision_mlp: v.mlp,
            vision_layers: v.layers,
            patch: v.native_patch_size,
            patch_k,
            patch_k_pad: patch_k.div_ceil(64) * 64,
            merged: v.merged_width(),
            proj_hidden: v.projection_hidden,
            out_hidden: v.text_hidden,
        }
    }

    /// The MoE shapes in the form the generic MoE scratch sizers take.
    pub fn moe_dims(&self, route_scale: f32) -> gb_cuda::moe::MoeDims {
        gb_cuda::moe::MoeDims {
            hidden: self.hidden,
            inter: self.inter,
            experts: self.experts,
            topk: self.topk,
            scale: route_scale,
            limit: 0.0,
        }
    }
}

/// A compile-time constant of the Small's device code whose value is not the Mini's.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceGap {
    pub name: &'static str,
    /// Where the Small's constant is, relative to the engine root.
    pub at: &'static str,
    pub small: usize,
    pub mini: usize,
}

/// Every constant of the Small's device code (kernels and their Rust wrappers) that carries a Small dimension and differs from the
/// Mini's, except two that are not edits: `kMaxThreads` of the AttnRes mix (an upper bound, 576, that the Mini's `H / 8` = 288 stays
/// under) and `PER = H / NT_ROW` of the drafter's norm, which is 9 at 4,608 and not an integer at 2,304 (see the test), so no value
/// can be listed for it. The lines are those of the engine tree at the family's base (`82bbda0`); `small` is the constant's value there.
pub fn device_constant_gaps(d: &Dims) -> Vec<DeviceGap> {
    let g = |name, at, small, mini| DeviceGap { name, at, small, mini };
    vec![
        g("HIDDEN", "crates/cuda/src/inkling2/mod.rs:31", 4608, d.hidden),
        g("INTER", "crates/cuda/src/inkling2/mod.rs:33", 2304, d.inter),
        g("EXPERTS", "crates/cuda/src/inkling2/mod.rs:35", 384, d.experts),
        g("VOCAB_SHARD_TP4", "crates/cuda/src/inkling2/mod.rs:49", 50_256, d.vocab),
        g("NQ", "crates/cuda/csrc/inkling2_attn.cu:53", 12, d.heads),
        g("NKV", "crates/cuda/csrc/inkling2_attn.cu:53", 2, d.kv_heads),
        g("GRP", "crates/cuda/csrc/inkling2_attn.cu:53", 6, d.gqa),
        g("N_Q_HEADS", "crates/cuda/src/inkling2_attn.rs:49", 12, d.heads),
        g("N_KV_HEADS", "crates/cuda/src/inkling2_attn.rs:51", 2, d.kv_heads),
        g("KV_ROW", "crates/cuda/src/inkling2_attn.rs:64", 512, d.kv_row),
        g("Q_ROW", "crates/cuda/src/inkling2_attn.rs:66", 1536, d.q_width),
        g("dspark.cu H", "crates/cuda/csrc/inkling2_dspark.cu:46", 4608, d.draft_hidden),
        g("dspark.cu GQA", "crates/cuda/csrc/inkling2_dspark.cu:49", 6, d.draft_gqa),
        g("dspark.cu TAPS", "crates/cuda/csrc/inkling2_dspark.cu:51", 8, d.draft_taps),
        g("dspark.cu MIXES", "crates/cuda/csrc/inkling2_dspark.cu:52", 6, d.draft_mixes),
        g("dspark.rs LAYERS", "crates/cuda/src/inkling2/dspark.rs:111", 5, d.draft_layers),
        g("dspark.rs GLOBAL_LAYER", "crates/cuda/src/inkling2/dspark.rs:113", 2, 1),
        g("dspark.rs TAPS", "crates/cuda/src/inkling2/dspark.rs:119", 8, d.draft_taps),
        g("dspark.rs MIXES", "crates/cuda/src/inkling2/dspark.rs:123", 6, d.draft_mixes),
        g("dspark.rs HEADS", "crates/cuda/src/inkling2/dspark.rs:124", 48, d.draft_heads),
        g("dspark.rs INTER", "crates/cuda/src/inkling2/dspark.rs:127", 18_432, d.draft_inter),
        g("OUT_HIDDEN", "crates/cuda/src/inkling2/vision.rs:104", 4608, d.out_hidden),
    ]
}

#[cfg(test)]
mod tests {
    use super::super::config::tests::cfg;
    use super::*;

    /// The expected values are the shapes the pack's census and `mtp.safetensors` header record (recipe the pack's intake files,
    /// the port spec A.3-A.5, A.10, A.11), written out by hand.
    #[test]
    fn dims_come_from_the_config_and_match_the_pack_tensor_shapes() {
        let d = Dims::from_config(&cfg());
        // wq_du and gate_attn out 3072, wk_dv and wv_dv out 1024, wr_du out 384, wo_ud in 3072, attn_sink_proj [24, 2304]
        assert_eq!((d.hidden, d.q_width, d.kv_width, d.r_width, d.heads), (2304, 3072, 1024, 384, 24));
        assert_eq!((d.kv_heads, d.gqa, d.head_dim, d.d_rel, d.rel_extent), (8, 3, 128, 16, 1024));
        // the q-side projection reads q | gate | r | sink = 3072 + 3072 + 384 + 24
        assert_eq!(d.q_side_cols, 6552);
        // a global layer's `k_sconv.weight_proj` is [32, 2304]: 8 KV heads x 4 taps, after the 1,024 key columns
        assert_eq!((d.kv_side_cols_global, d.conv_taps, d.kv_row), (1024 + 32, 3, 2048));
        // experts: gate and up 2304 -> 1152, down 1152 -> 2304; 128 of them, 8 a token
        assert_eq!((d.inter, d.experts, d.topk), (1152, 128, 8));
        assert_eq!((d.vocab, d.vocab_valid), (201_024, 200_058));
        assert_eq!((d.layers, d.visits, d.window, d.ring_rows, d.page_tokens), (24, 48, 1024, 1031, 256));
        // a token of one global visit in int8: K and V values (2 x 8 x 128) and 16 exponent bytes; 8 visits make the memory-fit notes's 16,512
        assert_eq!(d.kv8_bytes_per_token_per_visit, 2064);
        assert_eq!((d.controller_in, d.gate_rank), (4608, 64));
        // the drafter: rnn_proj is [768, 5120] (suh 5120, svh 768), hidden_out [2304, 256], 4 taps, fuse_weight [4, 4]
        assert_eq!(
            (d.draft_hidden, d.draft_layers, d.draft_heads, d.draft_kv_heads, d.draft_gqa, d.draft_head_dim),
            (2304, 3, 24, 8, 3, 128)
        );
        assert_eq!((d.draft_inter, d.draft_taps, d.draft_mixes, d.draft_tap_row), (9216, 4, 4, 4 * 2304));
        assert_eq!(
            (d.draft_block, d.draft_tokens, d.draft_ring_rows, d.markov_rank, d.rnn_in, d.rnn_out),
            (8, 7, 1032, 256, 5120, 768)
        );
        // the tower: 1,024 wide, 16 x 64, MLP 4096, patch embedding [1024, 1200] padded to 1216, projector 4096 -> 4096 -> 2304
        assert_eq!((d.vision_width, d.vision_heads, d.vision_head_dim, d.vision_mlp, d.vision_layers), (1024, 16, 64, 4096, 23));
        assert_eq!(
            (d.patch, d.patch_k, d.patch_k_pad, d.merged, d.proj_hidden, d.out_hidden),
            (20, 1200, 1216, 4096, 4096, 2304)
        );
    }

    #[test]
    fn dims_follow_a_changed_config() {
        let mut v: serde_json::Value = serde_json::from_str(super::super::config::tests::MINI_CONFIG).unwrap();
        v["text_config"]["num_attention_heads"] = serde_json::json!(32);
        v["text_config"]["swa_num_attention_heads"] = serde_json::json!(32);
        v["text_config"]["n_routed_experts"] = serde_json::json!(64);
        let c = Inkling2LoopConfig::from_json(&v).unwrap();
        let d = Dims::from_config(&c);
        assert_eq!((d.heads, d.gqa, d.q_width, d.r_width, d.experts), (32, 4, 4096, 512, 64));
        assert_eq!(d.q_side_cols, 2 * 4096 + 512 + 32);
    }

    #[test]
    fn dims_list_every_small_device_constant_the_mini_changes() {
        let d = Dims::from_config(&cfg());
        let gaps = device_constant_gaps(&d);
        // each entry is a real difference, never a constant that already holds
        assert!(gaps.iter().all(|g| g.small != g.mini), "{:?}", gaps.iter().find(|g| g.small == g.mini));
        let find = |n: &str| gaps.iter().find(|g| g.name == n).map(|g| (g.small, g.mini)).unwrap();
        assert_eq!(find("HIDDEN"), (4608, 2304));
        assert_eq!((find("INTER"), find("EXPERTS")), ((2304, 1152), (384, 128)));
        assert_eq!((find("NQ"), find("NKV"), find("GRP")), ((12, 24), (2, 8), (6, 3)));
        assert_eq!((find("dspark.cu GQA"), find("dspark.cu TAPS"), find("dspark.cu MIXES")), ((6, 3), (8, 4), (6, 4)));
        assert_eq!(
            (find("dspark.rs LAYERS"), find("dspark.rs INTER"), find("OUT_HIDDEN")),
            ((5, 3), (18_432, 9216), (4608, 2304))
        );
        // 2,304 is not a multiple of the drafter's 512-thread norm row (dspark.cu:59-60): `PER` is not an integer at the Mini's width
        assert_eq!(d.hidden % 512, 256);
        // every location names a file and a line
        assert!(gaps
            .iter()
            .all(|g| g.at.starts_with("crates/cuda/") && g.at.rsplit_once(':').is_some_and(|(_, n)| n.parse::<u32>().is_ok())));
    }
}
