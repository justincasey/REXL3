//! The Mini's block drafter, host side: the geometry the config implies ([`DraftGeometry`]) checked against what the drafter kernels were
//! built for, and the bound `mtp.safetensors` read into the form the device weights upload from ([`load`]).
//!
//! The kernels (`gb_cuda::inkling2::dspark::mini`) carry the Mini's drafter dimensions as compile-time sizes; [`DraftGeometry::from_config`]
//! is the one place the config meets them, so a pack whose `mtp_config` differs is refused by name before any weight is read. [`load`] walks
//! the bind's drafter ([`super::bind::Drafter`]): each BF16 tensor is read as its bits, each EXL3 group (4-bit `mul1` in this pack, each its
//! own `suh` / `svh`; the two Markov projections with a bf16 bias) as the trellis, the fp16 scales and the bias values. Nothing is
//! converted or fused here: the unembed fold (`hidden_out` into the target's EXL3 unembed, UNKNOWN-17) happens on the device at upload.
//!
//! The rank and the engine wire the result in (the target forward writes the four taps, the engine's spec loop proposes, verifies and
//! commits): this file is the host half only, the geometry check and the read of the pack's drafter.

use super::bind::{Drafter, DraftLayer, Linear, Tensor};
use super::config::Inkling2LoopConfig;
use super::inventory::{GroupInfo, PackInventory, TensorInfo};
use gb_cuda::inkling2::dspark::mini as k;
use gb_cuda::inkling2::dspark::mini::{MiniHostDrafter, MiniLayerHost, MiniMarkovHost};
use gb_exl3::checkpoint::{Group, LoadedGroup};
use gb_exl3::f16::f16_to_f64;
use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;

/// What the drafter of a pack is, from its `mtp_config`.
#[derive(Clone, Debug, PartialEq)]
pub struct DraftGeometry {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub inter: usize,
    /// Draft layers with a sliding window (the rest are global).
    pub local: Vec<usize>,
    pub global: usize,
    pub window: usize,
    /// Anchor plus masks.
    pub block: usize,
    /// Tokens a round drafts.
    pub drafts: usize,
    pub markov_rank: usize,
    /// The target visits whose input partial feeds the drafter (5, 23, 41); the fourth tap is the final-norm output.
    pub tap_visits: Vec<usize>,
    /// Columns of the target's EXL3 unembed the drafter's folded head covers (the vocabulary padded to a multiple of 128).
    pub unembed_columns: usize,
}

impl DraftGeometry {
    /// The geometry of `cfg`, or the first value the drafter kernels were not built for.
    pub fn from_config(cfg: &Inkling2LoopConfig) -> Result<Self, String> {
        let m = &cfg.mtp;
        let global = match m.global_layer_ids().as_slice() {
            [g] => *g,
            other => return Err(format!("drafter: {other:?} global layers, the kernels take exactly one")),
        };
        let (last, taps) = m.target_layer_ids.split_last().ok_or("drafter: no target_layer_ids")?;
        let g = DraftGeometry {
            hidden: m.hidden,
            layers: m.layers,
            heads: m.heads,
            kv_heads: m.kv_heads,
            head_dim: m.head_dim,
            inter: m.intermediate,
            local: m.local_layer_ids.clone(),
            global,
            window: m.window,
            block: m.block_size,
            drafts: m.draft_tokens(),
            markov_rank: m.markov_rank,
            tap_visits: taps.to_vec(),
            unembed_columns: cfg.vocab.next_multiple_of(128),
        };
        let mut errs = vec![];
        let mut want = |what: &str, got: usize, built: usize| {
            if got != built {
                errs.push(format!("{what} {got} (the drafter kernels are built for {built})"));
            }
        };
        want("hidden size", g.hidden, k::H);
        want("draft layers", g.layers, k::LAYERS);
        want("query heads", g.heads, k::HEADS);
        want("KV heads", g.kv_heads, k::KV_HEADS);
        want("head size", g.head_dim, 128);
        want("MLP width", g.inter, k::INTER);
        want("global layer", g.global, k::GLOBAL_LAYER);
        want("window", g.window, gb_cuda::inkling2::dspark::WINDOW);
        want("block size", g.block, gb_cuda::inkling2::dspark::BLOCK);
        want("Markov rank", g.markov_rank, gb_cuda::inkling2::dspark::MARKOV_RANK);
        want("taps (target_layer_ids)", g.tap_visits.len() + 1, k::TAPS);
        want("unembed columns", g.unembed_columns, k::VOCAB_COLS);
        want("embedding rows", cfg.vocab, k::EMBED_ROWS);
        if g.local != [0, 2] {
            errs.push(format!("local layers {:?} (the kernels are built for [0, 2])", g.local));
        }
        if m.rope_theta != 1e6 {
            errs.push(format!("rope theta {} (the kernels are built for 1e6)", m.rope_theta));
        }
        if m.rms_norm_eps != 1e-6 {
            errs.push(format!("rms norm eps {} (the kernels are built for 1e-6)", m.rms_norm_eps));
        }
        if m.hidden != cfg.hidden {
            errs.push(format!("hidden size {} against the target's {}", m.hidden, cfg.hidden));
        }
        // the taps index the target's visits: the engine writes the input partial of each (a visit below the count), and the final norm last
        let visits = cfg.visits();
        if *last != visits || g.tap_visits.iter().any(|&v| v >= visits) {
            errs.push(format!("taps {:?} against the target's {visits} visits (the last must be {visits}, the final norm)", m.target_layer_ids));
        }
        if errs.is_empty() {
            Ok(g)
        } else {
            Err(format!("config.json: `mtp_config`: {}", errs.join("; ")))
        }
    }

    /// Bytes of one committed row's taps: four bf16 rows of the hidden width.
    pub fn tap_row_bytes(&self) -> usize {
        (self.tap_visits.len() + 1) * self.hidden * 2
    }
}

/// Reads tensors of the pack by their inventory offsets, one open handle a shard.
struct Reader<'a> {
    dir: &'a Path,
    files: &'a [String],
    open: HashMap<u16, File>,
}

impl<'a> Reader<'a> {
    fn bytes(&mut self, what: &str, t: &TensorInfo) -> Result<Vec<u8>, String> {
        if !self.open.contains_key(&t.file) {
            let name = self.files.get(t.file as usize).ok_or_else(|| format!("{what}: shard {} is not in the inventory", t.file))?;
            let f = File::open(self.dir.join(name)).map_err(|e| format!("{}: {e}", self.dir.join(name).display()))?;
            self.open.insert(t.file, f);
        }
        let mut b = vec![0u8; t.bytes as usize];
        self.open[&t.file].read_exact_at(&mut b, t.offset).map_err(|e| format!("{what}: {e}"))?;
        Ok(b)
    }

    /// A BF16 tensor of the bound shape, as its bits.
    fn bf16(&mut self, inv: &PackInventory, t: &Tensor) -> Result<Vec<u16>, String> {
        let info = inv.plain.get(&t.path).ok_or_else(|| format!("{}: not in the inventory", t.path))?;
        if info.dtype != "BF16" || info.shape != t.shape {
            return Err(format!("{}: {} {:?}, the bind claimed BF16 {:?}", t.path, info.dtype, info.shape, t.shape));
        }
        Ok(self.bytes(&t.path, info)?.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect())
    }

    /// Floats of an F16 or BF16 tensor.
    fn floats(&mut self, what: &str, t: &TensorInfo) -> Result<Vec<f64>, String> {
        let b = self.bytes(what, t)?;
        match t.dtype.as_str() {
            "F16" => Ok(b.chunks_exact(2).map(|c| f16_to_f64(u16::from_le_bytes([c[0], c[1]]))).collect()),
            "BF16" => Ok(b.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16) as f64).collect()),
            d => Err(format!("{what}: cannot read {d} as floats")),
        }
    }

    /// One EXL3 group in the form `Exl3Weights::from_loaded` takes.
    fn group(&mut self, prefix: &str, g: &GroupInfo) -> Result<LoadedGroup, String> {
        if g.in_scales != "suh" || g.out_scales != "svh" {
            return Err(format!("{prefix}: scales {} / {}, the drafter's groups carry suh / svh", g.in_scales, g.out_scales));
        }
        let trellis: Vec<i16> =
            self.bytes(prefix, &g.trellis)?.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect();
        let bits = (g.bits.twice() as usize / 2) * 2;
        if g.k % 16 != 0 || g.n % 16 != 0 || trellis.len() != (g.k / 16) * (g.n / 16) * 16 * (bits / 2) {
            return Err(format!("{prefix}: a trellis of {} values for {} -> {} at {} bits", trellis.len(), g.k, g.n, bits / 2));
        }
        let suh = self.floats(&format!("{prefix}.suh"), &g.in_scale)?;
        let svh = self.floats(&format!("{prefix}.svh"), &g.out_scale)?;
        let bias = match &g.bias {
            Some(b) => Some(self.floats(&format!("{prefix}.bias"), b)?),
            None => None,
        };
        Ok(LoadedGroup {
            group: Group {
                prefix: prefix.to_string(),
                bits: g.bits,
                codebook: g.codebook,
                k: g.k,
                n: g.n,
                in_scales: g.in_scales,
                out_scales: g.out_scales,
                bias: g.bias.is_some(),
                files: vec![self.files.get(g.trellis.file as usize).cloned().unwrap_or_default()],
                bytes: g.trellis.bytes + g.in_scale.bytes + g.out_scale.bytes + g.bias.as_ref().map_or(0, |b| b.bytes),
            },
            trellis,
            kt: g.k / 16,
            nt: g.n / 16,
            suh,
            svh,
            bias,
        })
    }

    fn linear(&mut self, l: &Linear) -> Result<LoadedGroup, String> {
        self.group(&l.prefix, &l.info)
    }
}

/// Reads the bound drafter `d` of the pack in `dir` (`inv` is its inventory, `d` the bind of the config onto it) into the host form the
/// device weights upload from, and checks every size against the kernels' geometry.
pub fn load(dir: &Path, inv: &PackInventory, d: &Drafter) -> Result<MiniHostDrafter, String> {
    let mut r = Reader { dir, files: &inv.files, open: HashMap::new() };
    let layer = |r: &mut Reader<'_>, l: &DraftLayer| -> Result<MiniLayerHost, String> {
        Ok(MiniLayerHost {
            dflare_norm: r.bf16(inv, &l.dflare_norm)?,
            input_norm: r.bf16(inv, &l.input_norm)?,
            post_attention_norm: r.bf16(inv, &l.post_attention_norm)?,
            q_norm: r.bf16(inv, &l.q_norm)?,
            k_norm: r.bf16(inv, &l.k_norm)?,
            k_norm_ctx: r.bf16(inv, &l.k_norm_ctx)?,
            q_proj: r.linear(&l.q_proj)?,
            k_proj: r.linear(&l.k_proj)?,
            v_proj: r.linear(&l.v_proj)?,
            o_proj: r.linear(&l.o_proj)?,
            k_proj_ctx: r.linear(&l.k_proj_ctx)?,
            v_proj_ctx: r.linear(&l.v_proj_ctx)?,
            gate_proj: r.linear(&l.gate_proj)?,
            up_proj: r.linear(&l.up_proj)?,
            down_proj: r.linear(&l.down_proj)?,
        })
    };
    let layers = d.layers.iter().map(|l| layer(&mut r, l)).collect::<Result<Vec<_>, _>>()?;
    let m = &d.markov;
    let host = MiniHostDrafter {
        fuse_weight: r.bf16(inv, &d.fuse_weight)?,
        mask_embed: r.bf16(inv, &d.mask_embed)?,
        norm: r.bf16(inv, &d.norm)?,
        layers,
        markov: MiniMarkovHost {
            dflare_norm: r.bf16(inv, &m.dflare_norm)?,
            rnn_proj: r.linear(&m.rnn_proj)?,
            markov_w1: r.bf16(inv, &m.markov_w1)?,
            hidden_out: r.linear(&m.hidden_out)?,
        },
    };
    host.check().map_err(|e| e.to_string())?;
    Ok(host)
}

#[cfg(test)]
mod tests {
    use super::super::config::tests::{cfg, MINI_CONFIG};
    use super::*;
    use gb_exl3::{Bits, Codebook};
    use serde_json::Value;

    #[test]
    fn the_real_config_is_the_kernels_geometry() {
        let g = DraftGeometry::from_config(&cfg()).unwrap();
        assert_eq!((g.hidden, g.layers, g.heads, g.kv_heads, g.head_dim, g.inter), (2304, 3, 24, 8, 128, 9216));
        assert_eq!((g.local.as_slice(), g.global, g.window, g.block, g.drafts, g.markov_rank), (&[0, 2][..], 1, 1024, 8, 7, 256));
        // the taps are visits of the 48-visit schedule (the input of visits 5, 23 and 41) and the final norm after them
        assert_eq!(g.tap_visits, vec![5, 23, 41]);
        assert_eq!((g.unembed_columns, g.tap_row_bytes()), (201_088, 18_432));
        // the host's numbers are the device kernels' numbers
        assert_eq!((k::TAPS, k::TAP_ROW * 2), (4, g.tap_row_bytes()));
    }

    fn with(edit: impl FnOnce(&mut Value)) -> Result<DraftGeometry, String> {
        let mut v: Value = serde_json::from_str(MINI_CONFIG).unwrap();
        edit(&mut v);
        DraftGeometry::from_config(&Inkling2LoopConfig::from_json(&v)?)
    }

    #[test]
    fn a_config_the_kernels_were_not_built_for_is_refused_by_name() {
        let e = with(|v| v["mtp_config"]["block_size"] = Value::from(16)).unwrap_err();
        assert!(e.contains("block size 16"), "{e}");
        let e = with(|v| v["mtp_config"]["markov_rank"] = Value::from(128)).unwrap_err();
        assert!(e.contains("Markov rank 128"), "{e}");
        let e = with(|v| v["mtp_config"]["local_layer_ids"] = serde_json::json!([0, 1])).unwrap_err();
        assert!(e.contains("local layers [0, 1]") || e.contains("global layer"), "{e}");
        let e = with(|v| v["mtp_config"]["rope_theta"] = Value::from(10000.0)).unwrap_err();
        assert!(e.contains("rope theta"), "{e}");
    }

    /// A one-group safetensors file: 128 -> 128 at 4 bits, `suh` / `svh` fp16 and a bf16 bias, and one BF16 vector.
    fn file_with_group() -> (std::path::PathBuf, GroupInfo, TensorInfo) {
        let dir = std::env::temp_dir().join(format!("rexl3-draft-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut data: Vec<u8> = vec![];
        let mut span = |bytes: &[u8]| {
            let a = data.len() as u64;
            data.extend_from_slice(bytes);
            (a, data.len() as u64)
        };
        let trellis: Vec<u8> = (0..8 * 8 * 64).flat_map(|i: i32| (i as i16).wrapping_mul(7).to_le_bytes()).collect();
        let f16 = |x: f64| gb_exl3::f16::f64_to_f16(x).to_le_bytes();
        let suh: Vec<u8> = (0..128).flat_map(|i| f16(if i % 2 == 0 { 1.0 } else { -1.0 })).collect();
        let svh: Vec<u8> = (0..128).flat_map(|i| f16(0.5 + i as f64 / 256.0)).collect();
        let bias: Vec<u8> = (0..128).flat_map(|i| (((i as f32) - 64.0).to_bits() >> 16).to_le_bytes()[..2].to_vec()).collect();
        let norm: Vec<u8> = (0..4u16).flat_map(|i| (0x3f80 + i).to_le_bytes()).collect();
        let (t, su, sv, b, n) = (span(&trellis), span(&suh), span(&svh), span(&bias), span(&norm));
        let header = format!(
            r#"{{"x.trellis":{{"dtype":"I16","shape":[8,8,64],"data_offsets":[{},{}]}},"x.suh":{{"dtype":"F16","shape":[128],"data_offsets":[{},{}]}},"x.svh":{{"dtype":"F16","shape":[128],"data_offsets":[{},{}]}},"x.bias":{{"dtype":"BF16","shape":[128],"data_offsets":[{},{}]}},"v":{{"dtype":"BF16","shape":[4],"data_offsets":[{},{}]}}}}"#,
            t.0, t.1, su.0, su.1, sv.0, sv.1, b.0, b.1, n.0, n.1
        );
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        let base = bytes.len() as u64;
        bytes.extend_from_slice(&data);
        std::fs::write(dir.join("mtp.safetensors"), &bytes).unwrap();
        let ti = |s: (u64, u64), dtype: &str, shape: Vec<usize>| TensorInfo { file: 0, dtype: dtype.into(), shape, offset: base + s.0, bytes: s.1 - s.0 };
        let info = GroupInfo {
            k: 128,
            n: 128,
            bits: Bits::from_twice(8).unwrap(),
            codebook: Codebook::Mul1,
            in_scales: "suh",
            out_scales: "svh",
            trellis: ti(t, "I16", vec![8, 8, 64]),
            in_scale: ti(su, "F16", vec![128]),
            out_scale: ti(sv, "F16", vec![128]),
            bias: Some(ti(b, "BF16", vec![128])),
            marker: None,
        };
        (dir, info, ti(n, "BF16", vec![4]))
    }

    #[test]
    fn a_group_is_read_as_its_trellis_scales_and_bias_and_a_vector_as_its_bits() {
        let (dir, info, vec_info) = file_with_group();
        let mut inv = PackInventory::default();
        inv.files.push("mtp.safetensors".into());
        inv.plain.insert("v".into(), vec_info);
        let mut r = Reader { dir: &dir, files: &inv.files, open: HashMap::new() };
        let g = r.group("x", &info).unwrap();
        assert_eq!((g.group.k, g.group.n, g.kt, g.nt, g.group.bits.twice(), g.group.bias), (128, 128, 8, 8, 8, true));
        assert_eq!(g.trellis.len(), 8 * 8 * 64);
        assert!(g.trellis.iter().enumerate().all(|(i, &t)| t == (i as i16).wrapping_mul(7)));
        assert_eq!((g.suh[0], g.suh[1], g.svh[0], g.svh[128 - 1]), (1.0, -1.0, 0.5, 0.5 + 127.0 / 256.0));
        let b = g.bias.as_ref().unwrap();
        assert_eq!((b[0], b[64], b[127]), (-64.0, 0.0, 63.0));
        let t = Tensor { path: "v".into(), dtype: super::super::bind::Dtype::Bf16, shape: vec![4] };
        assert_eq!(r.bf16(&inv, &t).unwrap(), vec![0x3f80, 0x3f81, 0x3f82, 0x3f83]);
        // a shape the bind did not claim is named
        let wrong = Tensor { path: "v".into(), dtype: super::super::bind::Dtype::Bf16, shape: vec![8] };
        assert!(r.bf16(&inv, &wrong).unwrap_err().contains("the bind claimed"));
        // a trellis of the wrong length is refused
        let mut short = info.clone();
        short.n = 256;
        assert!(r.group("x", &short).unwrap_err().contains("a trellis of"));
        std::fs::remove_dir_all(dir).unwrap();
    }
}
