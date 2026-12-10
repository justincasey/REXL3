//! The tensors the recipe of a Flash-Next config needs, checked against a pack inventory: a pack whose layers do not match its
//! own `layer_types`, MoE sizes, hyper-connection rank, PLE layer or MTP layer is refused by naming the tensor, before a byte is
//! read. The committed table (`testdata/qwen_flash_next/tensor_inventory.tsv`, written by `tools/gen_flash_next_inventory.py`)
//! is the real pack's inventory; `tests/flash_next_pack.rs` checks it against the pack when `REXL3_FLASH_NEXT_DIR` is set.
//!
//! Two sidecar files sit beside the indexed shards: the n-gram table (`ngram_embedding.safetensors`: the table shards, which
//! are packed rows read by the PLE stage and not EXL3 linears, and their hash parameters) and the MTP head's input mixer.

use super::config::FlashNextConfig;
use crate::family::Mixer;
use std::collections::BTreeMap;

/// Every tensor of a pack by name: (safetensors dtype, shape).
pub type Tensors = BTreeMap<String, (String, Vec<usize>)>;

pub const NGRAM_FILE: &str = "ngram_embedding.safetensors";
pub const MTP_MIXER_FILE: &str = "mtp_hyper_connection_mixer_patch.safetensors";
/// Name of n-gram table shard `i` under the PLE layer's prefix.
pub const NGRAM_SHARD: &str = "ple.ple_embedding.ngram_embedding.shard_";

/// Width of one packed n-gram table row of the default 160-element Flash-Next table: an fp16 scale and 160 codes of `bits`
/// bits, in u16 words; [`ngram_row_words_for`] takes the row width (qwen4_moe's tables are 128 wide).
pub fn ngram_row_words(bits: usize) -> usize {
    ngram_row_words_for(160, bits)
}

/// [`ngram_row_words`] for a table of `row` elements per row.
pub fn ngram_row_words_for(row: usize, bits: usize) -> usize {
    1 + row * bits / 16
}

/// How a pack's n-gram sidecar stores its rows: the two layouts [`NgramTable`](super::ngram::NgramTable) reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NgramLayout {
    /// `exl3_ngram_trellis` (`qwen4_exp`): `shard_N.trellis` rows of `1 + row * bits / 16` I16 words, `head_offsets`,
    /// `head_vocab_sizes`, `layer_multipliers` and an F16 `head_bias`.
    Trellis { bits: usize },
    /// `qwen4_ngram_bf16` (`qwen4_moe`): `shard_N.weight` rows of `row` BF16 values, and the plural
    /// `ngram_heads_offsets` / `ngram_heads_vocab_sizes` / `layer_multipliers` under the embedding; no bias, no codebook.
    Bf16,
}

/// The names of every `shard_N<ext>` tensor of a PLE stage, from 0 until the first gap.
fn ngram_shards(t: &Tensors, p: &str, ext: &str) -> Vec<String> {
    let mut names: Vec<String> = Vec::new();
    loop {
        let name = format!("{p}.{NGRAM_SHARD}{}.{ext}", names.len());
        if !t.contains_key(&name) {
            return names;
        }
        names.push(name);
    }
}

/// Expand the compact table (`experts N`, then rows of name pattern, dtype, shape, layers; `{L}` takes each listed layer, `{E}`
/// each expert id below N, a shape of `-` is a scalar). The format is the one GLM's `PackInventory::from_table` reads.
pub fn expand_table(text: &str) -> Result<Tensors, String> {
    let mut experts = None;
    let mut out = Tensors::new();
    for (no, line) in text.lines().enumerate() {
        let line = line.trim_end();
        let at = |m: &str| format!("tensor table line {}: {m}", no + 1);
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(n) = line.strip_prefix("experts ") {
            experts = Some(n.trim().parse::<usize>().map_err(|_| at("bad expert count"))?);
            continue;
        }
        let [pattern, dtype, shape, layers] = line.split('\t').collect::<Vec<_>>()[..] else {
            return Err(at("expected 4 columns"));
        };
        let shape: Vec<usize> = if shape == "-" {
            vec![]
        } else {
            shape.split(',').map(|d| d.parse().map_err(|_| at("bad shape"))).collect::<Result<_, _>>()?
        };
        let mut ids: Vec<Option<usize>> = vec![None];
        if layers != "-" {
            ids.clear();
            for part in layers.split(',') {
                let (a, b) = part.split_once('-').unwrap_or((part, part));
                let (a, b): (usize, usize) = (a.parse().map_err(|_| at("bad layers"))?, b.parse().map_err(|_| at("bad layers"))?);
                ids.extend((a..=b).map(Some));
            }
        }
        for l in ids {
            let p = l.map_or(pattern.to_string(), |l| pattern.replace("{L}", &l.to_string()));
            let names: Vec<String> = if p.contains("{E}") {
                (0..experts.ok_or_else(|| at("`{E}` before the `experts` line"))?)
                    .map(|e| p.replace("{E}", &e.to_string()))
                    .collect()
            } else {
                vec![p]
            };
            for n in names {
                if out.insert(n.clone(), (dtype.to_string(), shape.clone())).is_some() {
                    return Err(at(&format!("{n} is listed twice")));
                }
            }
        }
    }
    Ok(out)
}

struct Check<'a> {
    t: &'a Tensors,
    errors: Vec<String>,
    claimed: std::collections::BTreeSet<String>,
}

impl Check<'_> {
    fn plain(&mut self, name: &str, shape: &[usize]) {
        self.claimed.insert(name.to_string());
        match self.t.get(name) {
            None => self.errors.push(format!("{name}: missing")),
            Some((_, s)) if s != shape => self.errors.push(format!("{name}: shape {s:?}, the recipe needs {shape:?}")),
            Some(_) => {}
        }
    }
    /// An EXL3 linear `k -> n`: a trellis of 16 x 16 tiles (`[k / 16, n / 16, 16 bits]`, 1 to 8 bits), its fp16 input and
    /// output scales and the codebook marker.
    fn group(&mut self, name: &str, k: usize, n: usize) {
        for suffix in ["trellis", "suh", "svh", "mul1"] {
            self.claimed.insert(format!("{name}.{suffix}"));
        }
        let Some((_, tr)) = self.t.get(&format!("{name}.trellis")) else {
            return self.errors.push(format!("{name}: missing EXL3 linear"));
        };
        if tr.len() != 3 || (tr[0] * 16, tr[1] * 16) != (k, n) || tr[2] % 16 != 0 || !(1..=8).contains(&(tr[2] / 16)) {
            return self.errors.push(format!(
                "{name}.trellis: shape {tr:?}, the recipe needs [{}, {}, 16 x bits]",
                k / 16,
                n / 16
            ));
        }
        self.plain(&format!("{name}.suh"), &[k]);
        self.plain(&format!("{name}.svh"), &[n]);
        if !self.t.contains_key(&format!("{name}.mul1")) {
            self.errors.push(format!("{name}.mul1: missing (the codebook marker)"));
        }
    }
    fn absent(&mut self, prefix: &str, why: &str) {
        if let Some(n) = self.t.range(prefix.to_string()..).next().map(|(n, _)| n).filter(|n| n.starts_with(prefix)) {
            self.errors.push(format!("{n}: present, but {why}"));
        }
    }

    fn hyper(&mut self, p: &str, c: &FlashNextConfig) {
        let wide = c.hc_streams * c.hidden;
        for side in ["attn", "mlp"] {
            let q = format!("{p}.{side}_hyper_connection");
            self.plain(&format!("{q}.hc_norm.weight"), &[wide]);
            self.plain(&format!("{q}.block_inject_weight.weight"), &[c.hc_streams, wide]);
            self.plain(&format!("{q}.input_mix_weight_down.weight"), &[c.hc_lowrank, wide]);
            self.plain(&format!("{q}.input_mix_weight_up.weight"), &[wide, c.hc_lowrank]);
        }
    }

    fn mixer(&mut self, p: &str, mixer: Mixer, c: &FlashNextConfig) {
        let h = c.hidden;
        match mixer {
            Mixer::Gqa => {
                let (q, kv, ix) = (c.heads * c.head_dim, c.kv_heads * c.head_dim, c.indexer_head_dim);
                self.group(&format!("{p}.self_attn.q_proj"), h, 2 * q); // queries and their output gate
                self.group(&format!("{p}.self_attn.k_proj"), h, kv);
                self.group(&format!("{p}.self_attn.v_proj"), h, kv);
                self.group(&format!("{p}.self_attn.o_proj"), q, h);
                self.plain(&format!("{p}.self_attn.q_norm.weight"), &[c.head_dim]);
                self.plain(&format!("{p}.self_attn.k_norm.weight"), &[c.head_dim]);
                self.group(&format!("{p}.self_attn.indexer.index_qk_proj"), h, (c.indexer_heads + c.indexer_kv_heads) * ix);
                self.plain(&format!("{p}.self_attn.indexer.q_layernorm.weight"), &[ix]);
                self.plain(&format!("{p}.self_attn.indexer.k_layernorm.weight"), &[ix]);
                self.absent(&format!("{p}.linear_attn."), "the layer is full attention");
            }
            Mixer::Gdn => {
                let (v, ch, vh) = (c.lin_value_heads * c.lin_value_dim, c.conv_channels(), c.lin_value_heads);
                self.group(&format!("{p}.linear_attn.in_proj_qkv"), h, ch);
                self.group(&format!("{p}.linear_attn.in_proj_z"), h, v);
                self.group(&format!("{p}.linear_attn.out_proj"), v, h);
                self.plain(&format!("{p}.linear_attn.in_proj_a.weight"), &[vh, h]);
                self.plain(&format!("{p}.linear_attn.in_proj_b.weight"), &[vh, h]);
                self.plain(&format!("{p}.linear_attn.A_log"), &[vh]);
                self.plain(&format!("{p}.linear_attn.dt_bias"), &[vh]);
                self.plain(&format!("{p}.linear_attn.conv1d.weight"), &[ch, 1, c.lin_conv_kernel]);
                self.plain(&format!("{p}.linear_attn.norm.weight"), &[c.lin_value_dim]);
                self.absent(&format!("{p}.self_attn."), "the layer is a gated delta net");
            }
            other => self.errors.push(format!("{p}: mixer {other:?} is not part of Flash-Next")),
        }
    }

    fn moe(&mut self, p: &str, c: &FlashNextConfig) {
        let (h, i, si) = (c.hidden, c.moe_intermediate, c.shared_intermediate);
        self.plain(&format!("{p}.mlp.gate.weight"), &[c.experts, h]);
        for e in 0..c.experts {
            self.group(&format!("{p}.mlp.experts.{e}.gate_proj"), h, i);
            self.group(&format!("{p}.mlp.experts.{e}.up_proj"), h, i);
            self.group(&format!("{p}.mlp.experts.{e}.down_proj"), i, h);
        }
        self.absent(&format!("{p}.mlp.experts.{}.", c.experts), "the config has fewer experts");
        self.group(&format!("{p}.mlp.shared_expert.gate_proj"), h, si);
        self.group(&format!("{p}.mlp.shared_expert.up_proj"), h, si);
        self.group(&format!("{p}.mlp.shared_expert.down_proj"), si, h);
        self.plain(&format!("{p}.mlp.shared_expert_gate.weight"), &[1, h]);
    }

    /// The PLE stage's weights and the n-gram table; returns the table's shard count and row layout. The table is
    /// either the packed EXL3 one (`shard_N.trellis`, a `head_bias` and the per-head spans under `ngram_embedding`) or the
    /// BF16 one (`shard_N.weight`, and the plural `ngram_heads_*` names under `ple_embedding`); the names of the other
    /// layout are claimed by neither.
    fn ple(&mut self, p: &str, c: &FlashNextConfig) -> Option<(usize, NgramLayout)> {
        let (h, wide, heads) = (c.hidden, c.hc_streams * c.hidden, (c.ngram_size - 1) * c.heads_per_ngram);
        let row = c.ple_embed_dim / heads.max(1); // the table row is ple_embed_dim / heads (160 or 128)
        self.plain(&format!("{p}.ple.key_proj.weight"), &[wide, c.ple_embed_dim]);
        self.plain(&format!("{p}.ple.value_proj.weight"), &[h, c.ple_embed_dim]);
        self.plain(&format!("{p}.ple.conv1d.weight"), &[wide, 1, c.ple_conv_kernel]);
        for n in ["norm_key", "norm_query", "norm_conv"] {
            self.plain(&format!("{p}.ple.{n}.weight"), &[wide]);
        }
        let t = format!("{p}.ple.ple_embedding.ngram_embedding");
        let embed = format!("{p}.ple.ple_embedding");
        let trellis = ngram_shards(self.t, p, "trellis");
        let bf16 = ngram_shards(self.t, p, "weight");
        match (trellis.is_empty(), bf16.is_empty()) {
            (true, true) => {
                self.errors.push(format!("{p}.{NGRAM_SHARD}0.{{trellis,weight}}: missing (the n-gram table, {NGRAM_FILE})"));
                None
            }
            (false, false) => {
                self.errors.push(format!("{p}.{NGRAM_SHARD}*: the table is packed (.trellis) and BF16 (.weight) at once"));
                None
            }
            (false, true) => {
                self.plain(&format!("{t}.head_bias"), &[heads, row]);
                self.plain(&format!("{t}.head_offsets"), &[heads]);
                self.plain(&format!("{t}.head_vocab_sizes"), &[heads]);
                self.plain(&format!("{t}.layer_multipliers"), &[c.ngram_size]);
                // the shards: one width for all, a whole number of bits per code
                for n in &trellis {
                    self.claimed.insert(n.clone());
                }
                let shards: Vec<&Vec<usize>> = trellis.iter().map(|n| &self.t[n].1).collect();
                let words = shards.first().map(|s| s.get(1).copied().unwrap_or(0));
                let bits = words.and_then(|w| (1..=8).find(|&b| ngram_row_words_for(row, b) == w));
                match bits {
                    None => self.errors.push(format!("{}: rows of {words:?} words are not 1 + {row} K / 16", trellis[0])),
                    Some(_) if shards.iter().any(|s| s.len() != 2 || Some(s[1]) != words) => {
                        self.errors.push(format!("{p}.{NGRAM_SHARD}*: the {} shards differ in row width", trellis.len()))
                    }
                    Some(_) => {}
                }
                bits.map(|bits| (trellis.len(), NgramLayout::Trellis { bits }))
            }
            (true, false) => {
                // the BF16 names sit one level up, beside the table they build, and are plural
                self.plain(&format!("{embed}.ngram_heads_offsets"), &[heads]);
                self.plain(&format!("{embed}.ngram_heads_vocab_sizes"), &[heads]);
                self.plain(&format!("{embed}.layer_multipliers"), &[c.ngram_size]);
                for n in &bf16 {
                    self.claimed.insert(n.clone());
                }
                match bf16.iter().find(|n| self.t[*n].1.len() != 2 || self.t[*n].1[1] != row) {
                    Some(n) => {
                        self.errors.push(format!(
                            "{n}: shape {:?}, a row is {row} BF16 values (ple_embed_dim / {heads} heads)",
                            self.t[n].1
                        ));
                        None
                    }
                    None => Some((bf16.len(), NgramLayout::Bf16)),
                }
            }
        }
    }
}

/// What a pack holding `tensors` lacks, or holds in the wrong shape, for the recipe of `cfg`. Empty when they agree.
pub fn check(cfg: &FlashNextConfig, tensors: &Tensors) -> Vec<String> {
    check_with_claims(cfg, tensors).0
}

/// Validate the recipe and return every text tensor claimed by its unique slot. Vision tensors belong to a separate component.
pub fn check_with_claims(cfg: &FlashNextConfig, tensors: &Tensors) -> (Vec<String>, std::collections::BTreeSet<String>) {
    let mut ck = Check { t: tensors, errors: Vec::new(), claimed: Default::default() };
    let (h, lm) = (cfg.hidden, "model.language_model");
    ck.plain(&format!("{lm}.embed_tokens.weight"), &[cfg.vocab, h]);
    ck.group("lm_head", h, cfg.vocab);
    let wide = cfg.hc_streams * h;
    for mix in [format!("{lm}.hyper_connection_mixer"), "mtp.hyper_connection_mixer".to_string()]
        .iter()
        .take(1 + (cfg.mtp_layers > 0) as usize)
    {
        ck.plain(&format!("{mix}.hc_norm.weight"), &[wide]);
        ck.plain(&format!("{mix}.input_mix_weight_down.weight"), &[cfg.hc_lowrank, wide]);
        ck.plain(&format!("{mix}.input_mix_weight_up.weight"), &[wide, cfg.hc_lowrank]);
    }
    let ple_layer = cfg.ple_layer_ids.first().map(|&i| i - 1);
    for (i, spec) in cfg.layer_specs().iter().enumerate() {
        let p = format!("{lm}.layers.{i}");
        ck.mixer(&p, spec.mixer, cfg);
        ck.moe(&p, cfg);
        ck.hyper(&p, cfg);
        if Some(i) == ple_layer {
            ck.ple(&p, cfg);
        } else {
            ck.absent(&format!("{p}.ple."), "the config puts the PLE stage on another layer");
        }
    }
    for (j, spec) in cfg.mtp_specs().iter().enumerate() {
        let p = format!("mtp.layers.{j}");
        ck.mixer(&p, spec.mixer, cfg);
        ck.moe(&p, cfg);
        ck.hyper(&p, cfg);
    }
    if cfg.mtp_layers > 0 {
        ck.group("mtp.fc_embedding", h, h);
        ck.group("mtp.fc_hidden", h, h);
        ck.plain("mtp.pre_fc_norm_embedding.weight", &[h]);
        ck.plain("mtp.pre_fc_norm_hidden.weight", &[wide]);
    }
    ck.absent(&format!("{lm}.layers.{}.", cfg.layers), "the config has fewer layers");
    ck.absent(&format!("mtp.layers.{}.", cfg.mtp_layers), "the config has fewer MTP layers");
    (ck.errors, ck.claimed)
}

/// The n-gram table of a pack that passed [`check`]: (shards, row layout).
pub fn ngram_table(cfg: &FlashNextConfig, tensors: &Tensors) -> Option<(usize, NgramLayout)> {
    let p = format!("model.language_model.layers.{}", cfg.ple_layer_ids.first()? - 1);
    Check { t: tensors, errors: Vec::new(), claimed: Default::default() }.ple(&p, cfg)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::families::qwen_flash_next::config::tests::{qwen4_moe, FLASH_NEXT_CONFIG};

    pub const TABLE: &str = include_str!("../../../../../testdata/qwen_flash_next/tensor_inventory.tsv");

    fn cfg() -> FlashNextConfig {
        FlashNextConfig::from_json(&serde_json::from_str(FLASH_NEXT_CONFIG).unwrap()).unwrap()
    }

    #[test]
    fn the_committed_inventory_matches_the_recipe_of_its_config() {
        let t = expand_table(TABLE).unwrap();
        assert_eq!(t.len(), 304_240);
        let errors = check(&cfg(), &t);
        assert!(errors.is_empty(), "{:#?}", &errors[..errors.len().min(10)]);
        // the table: 128 shards of 2,500,012 rows at 5 bits (320,001,536 rows of 102 B, 32.6 GB)
        assert_eq!(ngram_table(&cfg(), &t), Some((128, NgramLayout::Trellis { bits: 5 })));
        let rows: usize = (0..128).map(|i| t[&format!("model.language_model.layers.1.{NGRAM_SHARD}{i}.trellis")].1[0]).sum();
        assert_eq!(rows, 320_001_536);
        // and GLM's reader accepts the same table: every EXL3 linear parses, the only refusals are the table's shards
        let inv = crate::families::glm::PackInventory::from_table(TABLE).unwrap();
        assert_eq!(inv.refused.len(), 128);
        assert!(inv.refused.keys().all(|n| n.contains(NGRAM_SHARD)));
    }

    /// The PLE stage's tensors at the `qwen4_moe` widths, with `qwen4_ngram_bf16` table rows (two shards).
    fn qwen4_moe_ple_tensors(c: &FlashNextConfig) -> Tensors {
        let p = format!("model.language_model.layers.{}", c.ple_layer_ids[0] - 1);
        let (h, wide, heads) = (c.hidden, c.hc_streams * c.hidden, (c.ngram_size - 1) * c.heads_per_ngram);
        let row = c.ple_embed_dim / heads;
        let e = format!("{p}.ple.ple_embedding");
        let mut t = Tensors::new();
        let mut put = |name: String, dtype: &str, shape: Vec<usize>| {
            t.insert(name, (dtype.to_string(), shape));
        };
        put(format!("{p}.ple.key_proj.weight"), "F16", vec![wide, c.ple_embed_dim]);
        put(format!("{p}.ple.value_proj.weight"), "F16", vec![h, c.ple_embed_dim]);
        put(format!("{p}.ple.conv1d.weight"), "F16", vec![wide, 1, c.ple_conv_kernel]);
        for n in ["norm_key", "norm_query", "norm_conv"] {
            put(format!("{p}.ple.{n}.weight"), "F16", vec![wide]);
        }
        for i in 0..2 {
            put(format!("{p}.{NGRAM_SHARD}{i}.weight"), "BF16", vec![4, row]);
        }
        put(format!("{e}.ngram_heads_offsets"), "I64", vec![heads]);
        put(format!("{e}.ngram_heads_vocab_sizes"), "I64", vec![heads]);
        put(format!("{e}.layer_multipliers"), "I64", vec![c.ngram_size]);
        t
    }

    /// A `qwen4_ngram_bf16` table is claimed by its own keys (`shard_N.weight`, the plural `ngram_heads_*` names) and
    /// never by the packed layout's; a row of another width, or both layouts at once, is refused by name.
    #[test]
    fn the_bf16_ngram_table_is_claimed_by_its_own_names_and_refused_at_another_row_width() {
        let c = qwen4_moe();
        assert!(c.is_qwen4_moe());
        let p = format!("model.language_model.layers.{}", c.ple_layer_ids[0] - 1);
        let e = format!("{p}.ple.ple_embedding");
        let check_ple = |t: &Tensors| {
            let mut ck = Check { t, errors: Vec::new(), claimed: Default::default() };
            let table = ck.ple(&p, &c);
            (table, ck.errors, ck.claimed)
        };

        let (table, errors, claimed) = check_ple(&qwen4_moe_ple_tensors(&c));
        assert_eq!(table, Some((2, NgramLayout::Bf16)));
        assert!(errors.is_empty(), "{errors:?}");
        for name in [format!("{p}.{NGRAM_SHARD}0.weight"), format!("{e}.ngram_heads_offsets")] {
            assert!(claimed.contains(&name), "{name} is not claimed");
        }
        assert!(
            !claimed.iter().any(|n| n.ends_with(".trellis") || n.contains(".head_bias") || n.ends_with(".head_offsets")),
            "a BF16 table claims a packed-layout name: {claimed:?}"
        );

        let mut t = qwen4_moe_ple_tensors(&c);
        t.insert(format!("{p}.{NGRAM_SHARD}1.weight"), ("BF16".into(), vec![4, 64]));
        let (table, errors, _) = check_ple(&t);
        assert_eq!(table, None);
        assert!(errors.iter().any(|m| m.contains(&format!("shard_1.weight")) && m.contains("BF16 values")), "{errors:?}");

        let mut t = qwen4_moe_ple_tensors(&c);
        t.insert(format!("{p}.{NGRAM_SHARD}0.trellis"), ("I16".into(), vec![4, 161]));
        let (table, errors, _) = check_ple(&t);
        assert_eq!(table, None);
        assert!(errors.iter().any(|m| m.contains("at once")), "{errors:?}");
    }

    /// Each edit of the table is refused by naming the tensor it broke.
    #[test]
    fn a_pack_that_disagrees_with_its_config_is_refused_by_name() {
        let edit = |f: &dyn Fn(&str) -> String| -> Vec<String> {
            let text: String = TABLE.lines().map(|l| f(l) + "\n").collect();
            check(&cfg(), &expand_table(&text).unwrap())
        };
        let has = |errs: &[String], needle: &str| errs.iter().any(|e| e.contains(needle));
        // the indexer of layer 47 missing
        let e = edit(&|l| if l.contains("indexer.") { l.replace(",43,47", ",43") } else { l.to_string() });
        assert!(has(&e, "layers.47.self_attn.indexer.index_qk_proj: missing"), "{e:?}");
        // one expert fewer everywhere
        let e = edit(&|l| if l.starts_with("experts ") { "experts 511".into() } else { l.to_string() });
        assert!(has(&e, "layers.0.mlp.experts.511.gate_proj: missing"), "{e:?}");
        // the PLE stage on the wrong layer
        let e = edit(&|l| match l.strip_suffix("\t1") {
            Some(head) if l.contains(".ple.") => format!("{head}\t2"),
            _ => l.to_string(),
        });
        assert!(has(&e, "layers.1.ple.key_proj.weight: missing") && has(&e, "layers.2.ple."), "{e:?}");
        // a misshapen hyper-connection rank
        let e = edit(&|l| {
            if l.starts_with("model.language_model.layers.{L}.attn_hyper_connection.input_mix_weight_down") {
                l.replace("320,10240", "256,10240")
            } else {
                l.to_string()
            }
        });
        assert!(has(&e, "layers.0.attn_hyper_connection.input_mix_weight_down.weight: shape [256, 10240]"), "{e:?}");
        // an attention projection of the wrong width
        let e =
            edit(&|l| if l.contains("self_attn.k_proj.trellis") { l.replace("160,32,80", "160,64,80") } else { l.to_string() });
        assert!(has(&e, "layers.3.self_attn.k_proj.trellis: shape [160, 64, 80]"), "{e:?}");
    }
}
