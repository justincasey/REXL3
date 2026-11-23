//! The Mini's weights on the device, read from the pack folder by the bind ([`super::bind`]): TP1, so every tensor is whole.
//!
//! * the BF16 embedding (all 201,024 rows) and the norms the plain RMSNorms take as f32 (`embed_norm`, layer 0's `attn_norm`);
//! * per layer the six 6-bit EXL3 attention linears (`wq_du`, `gate_attn`, `wr_du`, `wk_dv`, `wv_dv`, `wo_ud`: one launch each), the BF16
//!   sink projection and (global layers) the two dynamic-conv tap projections, the clip scales, the relative-bias projection and the
//!   K/V conv taps as stored, the two output convs, the router (BF16 gate, F32 bias) and the routed experts as bands of one
//!   `(gate/up K, down K, codebook)` triple each (`MoeExperts::from_groups` partitions a layer by what the pack's own trellises say);
//! * the AttnRes queries pre-scaled once (the numerics notes U10), the gammas the fused mixes take as bf16, the four controllers and the merged
//!   message queries of every core layer (`q, k, v, mlp`), the output query and final norm, and the EXL3 unembed (201,088 columns).
//!
//! The drafter and the vision tower are not loaded here. Every file is evicted from the page cache once read, so the boot's
//! `MemAvailable` is what the weights leave.

use super::bind::{AttnNorms, Inkling2LoopWeights, KvConv, Tensor};
use super::config::Inkling2LoopConfig;
use super::dims::Dims;
use super::inventory::PackInventory;
use crate::error::ModelError;
use gb_cuda::exl3_linear::Exl3Weights;
use gb_cuda::inkling2::conv::ShortConv;
use gb_cuda::inkling2::loop_ctl::Controller;
use gb_cuda::inkling2::mix::prescale_query;
use gb_cuda::inkling2::router::Router;
use gb_cuda::moe::MoeExperts;
use gb_cuda::DevBuf;
use gb_cuda::inkling2::moe::softcap_prefill_has;
use gb_exl3::checkpoint::{Checkpoint, LoadedGroup};
use gb_exl3::Codebook;
use std::collections::BTreeSet;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

/// A core layer's loop machinery: its four controllers (streams `attn` = q, `k`, `v`, `mlp`) and the merged message queries.
pub struct DevLoop {
    /// Pre-scaled f32 `[4, hidden]`: the message queries of the streams q, k, v, mlp.
    pub msg_queries: DevBuf,
    pub controllers: [Controller; 4],
}

/// One layer.
pub struct DevLayer {
    pub index: usize,
    pub global: bool,
    /// The bf16 gammas of the attention-input mix: `attn_norm` (sliding), `q/k/v_input_norm` (global).
    pub attn_gammas: Vec<DevBuf>,
    /// Layer 0 only: `attn_norm` as f32 for the plain RMSNorm (no mix in front of the first layer).
    pub attn_norm_f32: Option<DevBuf>,
    /// The pre-scaled f32 query of the attention-input mix (`attn_queries.{index - 1}`), `[1 or 3, hidden]`; `None` on layer 0.
    pub attn_query: Option<DevBuf>,
    pub wq: Exl3Weights,
    pub gate: Exl3Weights,
    pub wr: Exl3Weights,
    pub wk: Exl3Weights,
    pub wv: Exl3Weights,
    pub wo: Exl3Weights,
    /// `attn_sink_proj.weight` bf16 `[heads, hidden]`.
    pub sink: DevBuf,
    /// Global layers: `k_sconv.weight_proj` / `v_sconv.weight_proj` bf16 `[kv_heads x kernel, hidden]` (the dynamic taps).
    pub dyn_k: Option<DevBuf>,
    pub dyn_v: Option<DevBuf>,
    pub q_scale: DevBuf,
    pub r_scale: DevBuf,
    pub rel_proj: DevBuf,
    /// Sliding: `k/v_sconv.weight` `[C][4]`; global: `static_w` `[4][C]`.
    pub k_conv: DevBuf,
    pub v_conv: DevBuf,
    pub attn_sconv: ShortConv,
    pub mlp_query: DevBuf,
    pub mlp_norm: DevBuf,
    pub mlp_sconv: ShortConv,
    pub router: Router,
    pub experts: MoeExperts,
    /// `Some` on the looped core's layers.
    pub looped: Option<DevLoop>,
}

/// The Mini's weights.
pub struct DevWeights {
    /// The whole token embedding `[vocab, hidden]` bf16.
    pub embed: DevBuf,
    pub embed_norm_f32: DevBuf,
    pub layers: Vec<DevLayer>,
    pub output_query: DevBuf,
    pub norm: DevBuf,
    /// The EXL3 unembed, `n` = 201,088 columns.
    pub unembed: Exl3Weights,
    /// Device bytes the weights hold.
    pub bytes: u64,
}

/// The pack folder's reader: positional reads of the inventory's plain tensors.
struct Reader<'a> {
    dir: &'a Path,
    inv: &'a PackInventory,
}

impl Reader<'_> {
    fn path_of(&self, file: u16) -> PathBuf {
        self.dir.join(&self.inv.files[file as usize])
    }

    fn bytes(&self, t: &Tensor) -> Result<Vec<u8>, ModelError> {
        let info = self
            .inv
            .plain
            .get(&t.path)
            .ok_or_else(|| ModelError::Config(format!("inkling2_loop: `{}` is not in the pack", t.path)))?;
        let path = self.path_of(info.file);
        let f = std::fs::File::open(&path).map_err(|e| ModelError::Config(format!("{}: {e}", path.display())))?;
        let mut b = vec![0u8; info.bytes as usize];
        f.read_exact_at(&mut b, info.offset)
            .map_err(|e| ModelError::Config(format!("{}: reading `{}`: {e}", path.display(), t.path)))?;
        Ok(b)
    }

    fn dev(&self, t: &Tensor, total: &mut u64) -> Result<DevBuf, ModelError> {
        let b = self.bytes(t)?;
        *total += b.len() as u64;
        Ok(DevBuf::from_slice(&b)?)
    }

    fn f32s(&self, t: &Tensor) -> Result<Vec<f32>, ModelError> {
        Ok(self.bytes(t)?.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }

    /// An f32 tensor pre-scaled as a residual query.
    fn query(&self, t: &Tensor, hidden: usize, total: &mut u64) -> Result<DevBuf, ModelError> {
        let q = prescale_query(&self.f32s(t)?, hidden);
        *total += (q.len() * 4) as u64;
        Ok(DevBuf::from_slice(&q)?)
    }

    /// A bf16 tensor as f32 values (exact).
    fn f32_of_bf16(&self, t: &Tensor, total: &mut u64) -> Result<DevBuf, ModelError> {
        let v: Vec<f32> = u16s(&self.bytes(t)?).iter().map(|&b| f32::from_bits((b as u32) << 16)).collect();
        *total += (v.len() * 4) as u64;
        Ok(DevBuf::from_slice(&v)?)
    }
}

fn u16s(b: &[u8]) -> Vec<u16> {
    b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
}

/// Drops `files` from the page cache (they were read once; the boot's memory must not count them).
pub fn evict(files: impl IntoIterator<Item = PathBuf>) {
    for p in files {
        #[cfg(target_os = "linux")]
        if let Ok(f) = std::fs::File::open(&p) {
            use std::os::fd::AsRawFd;
            // SAFETY: a valid descriptor; the advice changes no data
            unsafe {
                libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
            }
        }
        #[cfg(not(target_os = "linux"))]
        let _ = p;
    }
}


/// Threads that read one layer's expert groups.
const READ_THREADS: usize = 8;

/// Reads `prefixes` (EXL3 groups) on [`READ_THREADS`] threads, in order.
fn load_groups(ck: &Checkpoint, prefixes: &[String]) -> Result<Vec<LoadedGroup>, ModelError> {
    let chunk = prefixes.len().div_ceil(READ_THREADS).max(1);
    let parts: Vec<Result<Vec<LoadedGroup>, String>> = std::thread::scope(|s| {
        let handles: Vec<_> = prefixes
            .chunks(chunk)
            .map(|c| s.spawn(move || c.iter().map(|p| ck.load_group(p).map_err(|e| format!("{p}: {e}"))).collect()))
            .collect();
        handles.into_iter().map(|h| h.join().unwrap_or_else(|_| Err("a reader thread panicked".into()))).collect()
    });
    let mut out = Vec::with_capacity(prefixes.len());
    for p in parts {
        out.extend(p.map_err(|e| ModelError::Config(format!("inkling2_loop: {e}")))?);
    }
    Ok(out)
}

/// Device bytes of one EXL3 group as `Exl3Weights::from_loaded` / `MoeExperts::from_groups` upload it: the trellis and the fp16 scales (and
/// a bias, fp16).
fn group_bytes(g: &LoadedGroup) -> u64 {
    (g.trellis.len() * 2 + (g.suh.len() + g.svh.len()) * 2 + g.bias.as_ref().map_or(0, |b| b.len() * 2)) as u64
}

/// One dense EXL3 linear of the layer, checked against the shape the bind implied (the bind has verified the group's `k` and `n`).
fn dense(ck: &Checkpoint, prefix: &str, total: &mut u64) -> Result<Exl3Weights, ModelError> {
    let g = ck.load_group(prefix).map_err(|e| ModelError::Config(format!("inkling2_loop: {prefix}: {e}")))?;
    *total += group_bytes(&g);
    Exl3Weights::from_loaded(&g).map_err(|e| ModelError::Config(format!("inkling2_loop: {prefix}: {e}")))
}

/// Loads the pack's target weights. `ck` is the scan the inventory came from ([`super::inventory::scan`]); `w` the bind of `cfg` onto it.
pub fn load(
    cfg: &Inkling2LoopConfig,
    dir: &Path,
    ck: &Checkpoint,
    inv: &PackInventory,
    w: &Inkling2LoopWeights,
) -> Result<DevWeights, ModelError> {
    let rd = Reader { dir, inv };
    let d = Dims::from_config(cfg);
    let h = cfg.hidden;
    let mut total = 0u64;
    let t0 = std::time::Instant::now();
    // the experts' trellises, scales and tables are carved from blocks instead of being one allocation each (the driver rounds each
    // allocation to 2 MiB: 6.4 GiB over the pack's 9,216 expert tensors); the views keep their blocks alive
    let arena = gb_cuda::arena::Arena::new(super::memory::EXPERT_ARENA_BLOCK);
    let embed = rd.dev(&w.embed, &mut total)?;
    super::bootmem::stage("weights_embedding");
    let embed_norm_f32 = rd.f32_of_bf16(&w.embed_norm, &mut total)?;
    let moe = d.moe_dims(cfg.route_scale);
    // `[n_core x 2, hidden]` rows are (q, mlp) per core layer and (k, v) in the second table
    let (cq, ckv) = (rd.f32s(&w.attn_res.cross_pass_queries)?, rd.f32s(&w.attn_res.cross_pass_kv_queries)?);
    let mut layers = Vec::with_capacity(cfg.layers);
    for (l, lw) in w.layers.iter().enumerate() {
        let a = &lw.attn;
        let global = cfg.is_global(l);
        let attn_gammas = match &lw.norms {
            AttnNorms::Local { attn_norm } => vec![rd.dev(attn_norm, &mut total)?],
            AttnNorms::Global { q, k, v } => vec![rd.dev(q, &mut total)?, rd.dev(k, &mut total)?, rd.dev(v, &mut total)?],
        };
        let attn_norm_f32 = match (&lw.norms, l) {
            (AttnNorms::Local { attn_norm }, 0) => Some(rd.f32_of_bf16(attn_norm, &mut total)?),
            _ => None,
        };
        let attn_query = if l == 0 { None } else { Some(rd.query(&w.attn_res.attn_queries[l - 1], h, &mut total)?) };
        let (k_conv, v_conv, dyn_k, dyn_v) = match (&a.k_conv, &a.v_conv) {
            (KvConv::Static { weight: kw }, KvConv::Static { weight: vw }) => {
                (rd.dev(kw, &mut total)?, rd.dev(vw, &mut total)?, None, None)
            }
            (KvConv::Dynamic { static_w: ks, weight_proj: kp }, KvConv::Dynamic { static_w: vs, weight_proj: vp }) => (
                rd.dev(ks, &mut total)?,
                rd.dev(vs, &mut total)?,
                Some(rd.dev(kp, &mut total)?),
                Some(rd.dev(vp, &mut total)?),
            ),
            _ => return Err(ModelError::Config(format!("inkling2_loop: layer {l}: the K and V convs are of different kinds"))),
        };
        let conv = |t: &Tensor, total: &mut u64| -> Result<ShortConv, ModelError> {
            let b = rd.bytes(t)?;
            *total += b.len() as u64;
            Ok(ShortConv::new(&u16s(&b), h)?)
        };
        let attn_sconv = conv(&lw.attn_sconv, &mut total)?;
        let mlp_sconv = conv(&lw.mlp_sconv, &mut total)?;
        let gate = rd.dev(&lw.router, &mut total)?;
        let bias = rd.dev(&lw.router_bias, &mut total)?;
        let router = Router::from_device(gate, bias, h, cfg.experts_per_tok, cfg.route_scale)?;
        let looped = match &lw.controllers {
            Some(c) => {
                let j = l - cfg.loop_cfg.core_start;
                let mut mq = Vec::with_capacity(4 * h);
                for part in [&cq[(2 * j) * h..(2 * j + 1) * h], &ckv[(2 * j) * h..(2 * j + 1) * h], &ckv[(2 * j + 1) * h..(2 * j + 2) * h], &cq[(2 * j + 1) * h..(2 * j + 2) * h]] {
                    mq.extend_from_slice(part);
                }
                let mq = prescale_query(&mq, h);
                total += (mq.len() * 4) as u64;
                let ctl = |c: &super::bind::Controller, total: &mut u64| -> Result<Controller, ModelError> {
                    let (down, gain, forget) = (rd.bytes(&c.down)?, rd.bytes(&c.gain)?, rd.bytes(&c.forget)?);
                    *total += (down.len() + gain.len() + forget.len()) as u64;
                    Ok(Controller::new(&u16s(&down), &u16s(&gain), &u16s(&forget), h)?)
                };
                Some(DevLoop {
                    msg_queries: DevBuf::from_slice(&mq)?,
                    controllers: [
                        ctl(&c.attn, &mut total)?,
                        ctl(&c.k, &mut total)?,
                        ctl(&c.v, &mut total)?,
                        ctl(&c.mlp, &mut total)?,
                    ],
                })
            }
            None => None,
        };
        let prefixes = |f: &dyn Fn(&super::bind::Expert) -> &str| -> Vec<String> { lw.experts.iter().map(|e| f(e).to_string()).collect() };
        if lw.experts.len() != cfg.experts {
            return Err(ModelError::Config(format!("inkling2_loop: layer {l}: {} experts bound, the config has {}", lw.experts.len(), cfg.experts)));
        }
        let egate = load_groups(ck, &prefixes(&|e| &e.gate.prefix))?;
        let eup = load_groups(ck, &prefixes(&|e| &e.up.prefix))?;
        let edown = load_groups(ck, &prefixes(&|e| &e.down.prefix))?;
        total += egate.iter().chain(&eup).chain(&edown).map(group_bytes).sum::<u64>();
        let experts = MoeExperts::from_groups_arena(&egate, &eup, &edown, moe, &arena)
            .map_err(|e| ModelError::Config(format!("inkling2_loop: layer {l}: the expert bands cannot be built: {e}")))?;
        drop((egate, eup, edown));
        check_prefill_bands(l, &experts.bands_desc().iter().map(|(gu, d, cb, m)| (*gu, *d, *cb, m.len())).collect::<Vec<_>>())?;
        let layer = DevLayer {
            index: l,
            global,
            attn_gammas,
            attn_norm_f32,
            attn_query,
            wq: dense(ck, &a.wq.prefix, &mut total)?,
            gate: dense(ck, &a.gate.prefix, &mut total)?,
            wr: dense(ck, &a.wr.prefix, &mut total)?,
            wk: dense(ck, &a.wk.prefix, &mut total)?,
            wv: dense(ck, &a.wv.prefix, &mut total)?,
            wo: dense(ck, &a.wo.prefix, &mut total)?,
            sink: rd.dev(&a.sink, &mut total)?,
            dyn_k,
            dyn_v,
            q_scale: rd.dev(&a.q_scale, &mut total)?,
            r_scale: rd.dev(&a.r_scale, &mut total)?,
            rel_proj: rd.dev(&a.rel_proj, &mut total)?,
            k_conv,
            v_conv,
            attn_sconv,
            mlp_query: rd.query(&w.attn_res.mlp_queries[l], h, &mut total)?,
            mlp_norm: rd.dev(&lw.mlp_norm, &mut total)?,
            mlp_sconv,
            router,
            experts,
            looped,
        };
        // this layer's expert shards are read: out of the page cache
        let files: BTreeSet<u16> = lw.experts.iter().flat_map(|e| [&e.gate, &e.up, &e.down]).map(|g| g.info.trellis.file).collect();
        evict(files.into_iter().map(|f| rd.path_of(f)));
        layers.push(layer);
        if l % 4 == 3 {
            super::bootmem::stage(&format!("weights_layer_{}", l + 1));
            eprintln!(
                "rexl3 event=inkling2_loop_load layers={} gib={:.2} s={:.1}",
                l + 1,
                total as f64 / (1u64 << 30) as f64,
                t0.elapsed().as_secs_f64()
            );
        }
    }
    let output_query = rd.query(&w.attn_res.output_query, h, &mut total)?;
    let norm = rd.dev(&w.norm, &mut total)?;
    let unembed = dense(ck, &w.unembed.prefix, &mut total)?;
    // every file of the folder: out of the page cache
    evict(inv.files.iter().map(|f| dir.join(f)));
    gb_cuda::rt::device_sync()?;
    Ok(DevWeights { embed, embed_norm_f32, layers, output_query, norm, unembed, bytes: total })
}

/// Refuses at boot a layer whose expert bands the softcapped PREFILL gate/up kernel has no instantiation for (mcg at every width, mul1 at 4 and
/// 5 bits only): such a pack would load 14 GB and boot, and its first prefill chunk would fail with a bare invalid-value error. `bands` are
/// `(gate/up bits, down bits, codebook, experts)`.
pub fn check_prefill_bands(layer: usize, bands: &[(usize, usize, Codebook, usize)]) -> Result<(), ModelError> {
    for &(gu, d, cb, n) in bands {
        if !softcap_prefill_has(cb, gu) {
            return Err(ModelError::Config(format!(
                "inkling2_loop: layer {layer}: {n} experts at gate/up {gu} bits, down {d} bits, codebook {cb:?}: the prefill kernel has no {gu}-bit {cb:?} \
                 gate/up (it has mcg at any width and mul1 at 4 and 5 bits); the pack cannot be served"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_band_the_prefill_kernel_lacks_is_refused_by_layer_and_width() {
        let ok = [(4, 4, Codebook::Mul1, 100), (5, 4, Codebook::Mul1, 20), (3, 3, Codebook::Mcg, 8)];
        assert!(check_prefill_bands(7, &ok).is_ok(), "mul1 at 4 and 5 bits and mcg at any width have a prefill kernel");
        let e = check_prefill_bands(9, &[(4, 4, Codebook::Mul1, 100), (6, 5, Codebook::Mul1, 28)]).unwrap_err().to_string();
        assert!(e.contains("layer 9") && e.contains("6 bits") && e.contains("28 experts"), "{e}");
        assert!(check_prefill_bands(0, &[(4, 4, Codebook::Inst3, 128)]).is_err(), "3inst has no prefill kernel");
    }
}
