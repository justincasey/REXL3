//! One rank's weights on the device, read from the rank's pack folder by the bind's plan ([`super::bind`]): the plain tensors at
//! the rank's slices (contiguous copies of every column cut: the `wo` columns of the rank's heads, the dynamic convs' `static_w`
//! columns), the q-side projections fused into one matrix, the residual queries pre-scaled once (NUMERICS U10), the norms the
//! fused mixes take as bf16 and the two plain RMSNorms (`embed_norm`, layer 0's `attn_norm`) as f32, and the rank's routed experts
//! (`E mod R == r`, [`gb_cuda::inkling2::moe::ownership`]) as one owned EXL3 bank a layer. When the engine drafts, the DSpark drafter
//! is read at the bind's cuts (its heads, KV heads and MLP columns; norms, `fuse_weight`, `mask_embed` and the Markov head whole) and
//! uploaded with its Markov head folded into the rank's unembed shard ([`gb_cuda::inkling2::dspark::DraftWeights`]). The vision tower is
//! not loaded here (rank 0's encoder loads it, `super::vision::load_tower`). Every file is evicted from the page cache once read, so
//! the boot's `MemAvailable` is what the weights leave.

use super::bind::{AttnNorms, Cut, Drafter as BoundDrafter, Inkling2Weights, KvConv, Tensor};
use super::config::Inkling2Config;
use super::inventory::PackInventory;
use super::memory::{KB_LD, QB_COLS, QB_LD, QKV_COLS};
use crate::error::ModelError;
use gb_cuda::inkling2::conv::ShortConv;
use gb_cuda::inkling2::dspark::{self, DraftWeights, HostDrafter, HostLayer, HostMarkov};
use gb_cuda::inkling2::mix::prescale_query;
use gb_cuda::inkling2::moe::{dims as moe_dims, ownership};
use gb_cuda::inkling2::router::Router;
use gb_cuda::moe::MoeExperts;
use gb_cuda::DevBuf;
use gb_exl3::checkpoint::{Checkpoint, LoadedGroup};
use std::collections::BTreeSet;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

/// One layer of one rank.
pub struct DevLayer {
    pub index: usize,
    pub global: bool,
    /// The bf16 gammas of the attention-input mix: `attn_norm` (local), `q/k/v_input_norm` (global).
    pub attn_gammas: Vec<DevBuf>,
    /// The pre-scaled f32 query of the attention-input mix (`attn_queries.{index - 1}`), `[1 or 3, hidden]`; `None` on layer 0.
    pub attn_query: Option<DevBuf>,
    /// Layer 0 only: `attn_norm` as f32 for the plain RMSNorm (no mix in front of the first layer).
    pub attn_norm_f32: Option<DevBuf>,
    /// `[q (1536) | gate (1536) | r (192) | sink (12)]` rows of the rank, `[QB_COLS, hidden]` bf16. On a local layer with `REXL3_INKLING2_FUSE_KV`
    /// on (the default) the K and V projections follow, so one launch makes all three (`[QKV_COLS, hidden]`: the q-side rows, 4 zero rows that
    /// keep K 16-byte aligned, `wk` (256), `wv` (256)); every output column is the same dot product in the same order as in its own launch.
    pub w_q: DevBuf,
    /// `[k (256) | dyn taps (8, global only)]` rows, `[256 or 264, hidden]` bf16; the same for v. `None` on a local layer whose K and V ride in `w_q`.
    pub w_k: Option<DevBuf>,
    pub w_v: Option<DevBuf>,
    pub kv_cols: usize,
    /// The rank's `wo` columns, contiguous: `[hidden, 1536]` bf16.
    pub w_o: DevBuf,
    pub q_scale: DevBuf,
    pub r_scale: DevBuf,
    pub rel_proj: DevBuf,
    /// Local: `k/v_sconv.weight` `[256][4]`; global: `static_w` `[4][256]`.
    pub k_conv: DevBuf,
    pub v_conv: DevBuf,
    pub attn_sconv: ShortConv,
    pub mlp_query: DevBuf,
    pub mlp_norm: DevBuf,
    pub mlp_sconv: ShortConv,
    pub router: Router,
    pub experts: MoeExperts,
}

/// One rank's weights.
pub struct DevWeights {
    pub rank: usize,
    pub ranks: usize,
    /// The whole token embedding `[vocab, hidden]` bf16 (every rank looks every token up itself).
    pub embed: DevBuf,
    pub embed_norm_f32: DevBuf,
    pub layers: Vec<DevLayer>,
    pub output_query: DevBuf,
    pub norm: DevBuf,
    /// The rank's unembedding rows `[vocab / R, hidden]` bf16.
    pub unembed: DevBuf,
    /// The DSpark drafter and `embed_norm` as bf16 (the anchor's normalised embedding), when the engine drafts.
    pub drafter: Option<(DraftWeights, DevBuf)>,
    /// Device bytes the weights hold.
    pub bytes: u64,
}

/// The pack folder's reader: positional reads of the inventory's tensors.
struct Reader<'a> {
    dir: &'a Path,
    inv: &'a PackInventory,
}

impl Reader<'_> {
    fn path_of(&self, file: u16) -> PathBuf {
        self.dir.join(&self.inv.files[file as usize])
    }

    /// The rank's slice of `t` as stored bytes, contiguous (a column cut is gathered row by row).
    fn bytes(&self, t: &Tensor) -> Result<Vec<u8>, ModelError> {
        let info = self
            .inv
            .plain
            .get(&t.path)
            .ok_or_else(|| ModelError::Config(format!("inkling2: `{}` is not in the pack", t.path)))?;
        let path = self.path_of(info.file);
        let f = std::fs::File::open(&path).map_err(|e| ModelError::Config(format!("{}: {e}", path.display())))?;
        let el = t.dtype.bytes() as usize;
        let row: usize = t.shape[1..].iter().product::<usize>().max(1);
        let io = |e: std::io::Error| ModelError::Config(format!("{}: reading `{}`: {e}", path.display(), t.path));
        match &t.cut {
            Cut::Whole => {
                let mut b = vec![0u8; info.bytes as usize];
                f.read_exact_at(&mut b, info.offset).map_err(io)?;
                Ok(b)
            }
            Cut::Rows(r) => {
                let mut b = vec![0u8; r.len() * row * el];
                f.read_exact_at(&mut b, info.offset + (r.start * row * el) as u64).map_err(io)?;
                Ok(b)
            }
            Cut::Cols(c) => {
                let last = *t.shape.last().expect("a column cut of a scalar");
                let rows: usize = t.shape[..t.shape.len() - 1].iter().product::<usize>().max(1);
                let mut b = vec![0u8; rows * c.len() * el];
                for i in 0..rows {
                    let at = info.offset + ((i * last + c.start) * el) as u64;
                    f.read_exact_at(&mut b[i * c.len() * el..(i + 1) * c.len() * el], at).map_err(io)?;
                }
                Ok(b)
            }
        }
    }

    fn dev(&self, t: &Tensor, total: &mut u64) -> Result<DevBuf, ModelError> {
        let b = self.bytes(t)?;
        *total += b.len() as u64;
        Ok(DevBuf::from_slice(&b)?)
    }

    /// [`Reader::bytes`] of a bf16 weight `[rows, k]` (K is the tensor's last local dimension), rounded through MXFP8 when the probe asks for
    /// `part` (see [`fake_mxfp8`]).
    fn qbytes(&self, t: &Tensor, part: &str) -> Result<Vec<u8>, ModelError> {
        let mut b = self.bytes(t)?;
        if fake_mxfp8(part) {
            mxfp8_roundtrip(&mut b, *t.local_shape().last().expect("a weight with a shape"));
        }
        Ok(b)
    }

    fn qdev(&self, t: &Tensor, part: &str, total: &mut u64) -> Result<DevBuf, ModelError> {
        let b = self.qbytes(t, part)?;
        *total += b.len() as u64;
        Ok(DevBuf::from_slice(&b)?)
    }

    /// An f32 tensor pre-scaled as a residual query.
    fn query(&self, t: &Tensor, hidden: usize, total: &mut u64) -> Result<DevBuf, ModelError> {
        let b = self.bytes(t)?;
        let q: Vec<f32> = b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let q = prescale_query(&q, hidden);
        *total += (q.len() * 4) as u64;
        Ok(DevBuf::from_slice(&q)?)
    }

    /// A bf16 tensor as f32 values (exact).
    fn f32_of_bf16(&self, t: &Tensor, total: &mut u64) -> Result<DevBuf, ModelError> {
        let b = self.bytes(t)?;
        let v: Vec<f32> = b.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect();
        *total += (v.len() * 4) as u64;
        Ok(DevBuf::from_slice(&v)?)
    }

    /// Several row slices stacked into one matrix; a slice with a part name goes through the MXFP8 probe ([`fake_mxfp8`]).
    fn stacked(&self, parts: &[(&Tensor, Option<&str>)], total: &mut u64) -> Result<DevBuf, ModelError> {
        let mut b = Vec::new();
        for (t, part) in parts {
            b.extend(match part {
                Some(p) => self.qbytes(t, p)?,
                None => self.bytes(t)?,
            });
        }
        *total += b.len() as u64;
        Ok(DevBuf::from_slice(&b)?)
    }
}

/// Whether a local layer's K and V projections ride in its `w_q` launch (`REXL3_INKLING2_FUSE_KV=0` keeps the three launches). Read at load, so
/// every rank must run with the same value (the step buffers' layout does not depend on it).
pub fn fuse_kv() -> bool {
    std::env::var("REXL3_INKLING2_FUSE_KV").map_or(true, |v| v != "0")
}

/// Lab probe, never a serving setting: `REXL3_INKLING2_FAKE_MXFP8=core,unembed` rounds those bf16 weights through MXFP8 (e4m3 values, one power-of-two
/// scale for every 32 along K, nearest even, saturating at 448) and back to bf16 at load, so the unchanged bf16 kernels run on exactly the values an
/// FP8 kernel would read: the fidelity cost of the format, measured before any FP8 kernel exists. `core`: the q, gate, k and v projections and the output
/// projection of every layer (the r and sink rows, the router and the dynamic-conv taps stay bf16); `unembed`: the rank's vocabulary shard.
fn fake_mxfp8(part: &str) -> bool {
    std::env::var("REXL3_INKLING2_FAKE_MXFP8").is_ok_and(|v| v.split(',').any(|p| p.trim() == part))
}

/// `x` rounded to e4m3 (4 significant bits, exponent down to the subnormal step 2^-9), nearest even, saturating at +-448.
fn e4m3_rtn(x: f32) -> f32 {
    let a = x.abs();
    if a == 0.0 || !a.is_finite() {
        return x;
    }
    let e = (((a.to_bits() >> 23) & 0xFF) as i32 - 127).max(-6);
    let step = f32::from_bits(((e - 3 + 127) as u32) << 23);
    ((a / step).round_ties_even() * step).min(448.0).copysign(x)
}

/// Rounds bf16 weights `[rows, k]` (little-endian bytes, `k % 32 == 0`) through MXFP8 and back, in place: per row, per 32 consecutive k, one power-of-two
/// scale and `e4m3_rtn(x / scale) * scale` for every element. The scale is the OCP MX rule `2^(floor(log2(amax)) - 8)` or twice that, whichever leaves the
/// smaller squared error (the rule alone clips a block whose amax lands in 448..512 of its scale: up to 12.5% on that element; any scale is a valid MXFP8
/// scale). The result is exactly representable in bf16.
pub fn mxfp8_roundtrip(bytes: &mut [u8], k: usize) {
    assert!(k % 32 == 0 && bytes.len() % (2 * k) == 0, "mxfp8_roundtrip: {} bytes of rows of {k}", bytes.len());
    let rows = bytes.len() / (2 * k);
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(16);
    let per = rows.div_ceil(threads).max(1);
    std::thread::scope(|s| {
        for chunk in bytes.chunks_mut(per * 2 * k) {
            s.spawn(move || {
                for blk in chunk.chunks_exact_mut(64) {
                    let mut v = [0f32; 32];
                    for (i, x) in v.iter_mut().enumerate() {
                        *x = f32::from_bits((u16::from_le_bytes([blk[2 * i], blk[2 * i + 1]]) as u32) << 16);
                    }
                    let amax = v.iter().fold(0f32, |m, x| m.max(x.abs()));
                    if amax == 0.0 || !amax.is_finite() {
                        continue;
                    }
                    let se = ((amax.to_bits() >> 23) & 0xFF) as i32 - 127 - 8;
                    let round = |scale: f32| {
                        let q = v.map(|x| e4m3_rtn(x / scale) * scale);
                        let err: f32 = v.iter().zip(&q).map(|(x, q)| (x - q) * (x - q)).sum();
                        (err, q)
                    };
                    let (e0, q0) = round(f32::from_bits(((se + 127).clamp(1, 254) as u32) << 23));
                    let (e1, q1) = round(f32::from_bits(((se + 128).clamp(1, 254) as u32) << 23));
                    for (i, q) in (if e1 < e0 { q1 } else { q0 }).iter().enumerate() {
                        blk[2 * i..2 * i + 2].copy_from_slice(&((q.to_bits() >> 16) as u16).to_le_bytes());
                    }
                }
            });
        }
    });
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
        out.extend(p.map_err(|e| ModelError::Config(format!("inkling2: {e}")))?);
    }
    Ok(out)
}

/// Device bytes of an owned expert bank as `MoeExperts::from_groups` uploads it: the trellises and the fp16 scales.
fn group_bytes(g: &LoadedGroup) -> u64 {
    (g.trellis.len() * 2 + (g.suh.len() + g.svh.len()) * 2) as u64
}

/// Loads rank `w.rank`'s weights from `dir` (the drafter too when `drafter`). `ck` is the scan the inventory came from.
pub fn load(
    cfg: &Inkling2Config,
    dir: &Path,
    ck: &Checkpoint,
    inv: &PackInventory,
    w: &Inkling2Weights,
    drafter: bool,
) -> Result<DevWeights, ModelError> {
    let rd = Reader { dir, inv };
    let mut total = 0u64;
    let h = cfg.hidden;
    let t0 = std::time::Instant::now();
    let embed = rd.dev(&w.embed, &mut total)?;
    let embed_norm_f32 = rd.f32_of_bf16(&w.embed_norm, &mut total)?;
    let own =
        ownership(cfg.experts, w.rank, w.ranks).map_err(|e| ModelError::Config(format!("inkling2: expert ownership: {e}")))?;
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
        let mut qside = Vec::new();
        for (i, t) in [&a.wq, &a.gate, &a.wr, &a.sink].into_iter().enumerate() {
            // the probe rounds q and gate; r (192 rows) and sink (12) stay bf16: tiny, and what the relative bias and the sink logit rest on
            qside.extend(if i < 2 { rd.qbytes(t, "core")? } else { rd.bytes(t)? });
        }
        if qside.len() != QB_COLS * h * 2 {
            return Err(ModelError::Config(format!(
                "inkling2: layer {l}: the fused q-side projection is {} bytes, the step buffers expect {QB_COLS} rows",
                qside.len()
            )));
        }
        total += qside.len() as u64;
        let (w_q, w_k, w_v, k_conv, v_conv, kv_cols) = match (&a.k_conv, &a.v_conv) {
            (KvConv::Static { weight: kw }, KvConv::Static { weight: vw }) if fuse_kv() => {
                // the K and V rows follow the q-side rows after the zero rows that put K on a 16-byte boundary
                let (kb, vb) = (rd.qbytes(&a.wk, "core")?, rd.qbytes(&a.wv, "core")?);
                total += (kb.len() + vb.len()) as u64;
                qside.resize(QB_LD * h * 2, 0);
                qside.extend(kb);
                qside.extend(vb);
                if qside.len() != QKV_COLS * h * 2 {
                    return Err(ModelError::Config(format!(
                        "inkling2: layer {l}: the fused q/k/v projection is {} bytes, the step buffers expect {QKV_COLS} rows",
                        qside.len()
                    )));
                }
                (DevBuf::from_slice(&qside)?, None, None, rd.dev(kw, &mut total)?, rd.dev(vw, &mut total)?, 256)
            }
            (KvConv::Static { weight: kw }, KvConv::Static { weight: vw }) => (
                DevBuf::from_slice(&qside)?,
                Some(rd.qdev(&a.wk, "core", &mut total)?),
                Some(rd.qdev(&a.wv, "core", &mut total)?),
                rd.dev(kw, &mut total)?,
                rd.dev(vw, &mut total)?,
                256,
            ),
            (KvConv::Dynamic { static_w: ks, weight_proj: kp }, KvConv::Dynamic { static_w: vs, weight_proj: vp }) => (
                DevBuf::from_slice(&qside)?,
                Some(rd.stacked(&[(&a.wk, Some("core")), (kp, None)], &mut total)?),
                Some(rd.stacked(&[(&a.wv, Some("core")), (vp, None)], &mut total)?),
                rd.dev(ks, &mut total)?,
                rd.dev(vs, &mut total)?,
                KB_LD,
            ),
            _ => return Err(ModelError::Config(format!("inkling2: layer {l}: the K and V convs are of different kinds"))),
        };
        let w_o = rd.qdev(&a.wo, "core", &mut total)?;
        let q_scale = rd.dev(&a.q_scale, &mut total)?;
        let r_scale = rd.dev(&a.r_scale, &mut total)?;
        let rel_proj = rd.dev(&a.rel_proj, &mut total)?;
        let conv = |t: &Tensor, total: &mut u64| -> Result<ShortConv, ModelError> {
            let b = rd.bytes(t)?;
            *total += b.len() as u64;
            Ok(ShortConv::new(&u16s(&b), h)?)
        };
        let attn_sconv = conv(&lw.attn_sconv, &mut total)?;
        let mlp_sconv = conv(&lw.mlp_sconv, &mut total)?;
        let mlp_query = rd.query(&w.attn_res.mlp_queries[l], h, &mut total)?;
        let mlp_norm = rd.dev(&lw.mlp_norm, &mut total)?;
        let gate = rd.dev(&lw.router, &mut total)?;
        let bias = rd.dev(&lw.router_bias, &mut total)?;
        let router = Router::from_device(gate, bias, h, cfg.experts_per_tok, cfg.route_scale)?;
        // the rank's experts, ascending by global id (the ownership's local order)
        let ids: Vec<u32> = lw.experts.iter().map(|e| e.id).collect();
        if ids.iter().map(|&e| e as usize).ne(own.owned().iter().map(|&e| e as usize)) {
            return Err(ModelError::Config(format!("inkling2: layer {l}: the bound experts are not the rank's owned set")));
        }
        let prefixes =
            |f: &dyn Fn(&super::bind::Expert) -> &str| -> Vec<String> { lw.experts.iter().map(|e| f(e).to_string()).collect() };
        let gate = load_groups(ck, &prefixes(&|e| &e.gate.prefix))?;
        let up = load_groups(ck, &prefixes(&|e| &e.up.prefix))?;
        let down = load_groups(ck, &prefixes(&|e| &e.down.prefix))?;
        total += gate.iter().chain(&up).chain(&down).map(group_bytes).sum::<u64>();
        let experts = MoeExperts::from_groups_owned(&gate, &up, &down, moe_dims(), own.clone())
            .map_err(|e| ModelError::Config(format!("inkling2: layer {l}: the owned expert bank cannot be built: {e}")))?;
        drop((gate, up, down));
        // this layer's expert shards are read: out of the page cache
        let files: BTreeSet<u16> =
            lw.experts.iter().flat_map(|e| [&e.gate, &e.up, &e.down]).map(|g| g.info.trellis.file).collect();
        evict(files.into_iter().map(|f| rd.path_of(f)));
        layers.push(DevLayer {
            index: l,
            global,
            attn_gammas,
            attn_query,
            attn_norm_f32,
            w_q,
            w_k,
            w_v,
            kv_cols,
            w_o,
            q_scale,
            r_scale,
            rel_proj,
            k_conv,
            v_conv,
            attn_sconv,
            mlp_query,
            mlp_norm,
            mlp_sconv,
            router,
            experts,
        });
        if l % 8 == 7 {
            eprintln!(
                "rexl3 event=inkling2_load rank={} layers={} gib={:.2} s={:.1}",
                w.rank,
                l + 1,
                total as f64 / (1u64 << 30) as f64,
                t0.elapsed().as_secs_f64()
            );
        }
    }
    let output_query = rd.query(&w.attn_res.output_query, h, &mut total)?;
    let norm = rd.dev(&w.norm, &mut total)?;
    let unembed = rd.qdev(&w.unembed, "unembed", &mut total)?;
    let drafter = if drafter {
        let geo = dspark::Geometry::new(w.rank, w.ranks).map_err(|e| ModelError::Config(format!("inkling2 drafter: {e}")))?;
        let host = host_drafter(&rd, &w.drafter, geo)?;
        let st = gb_cuda::Stream::new()?;
        let dw = DraftWeights::upload(&host, &unembed, &st)
            .map_err(|e| ModelError::Config(format!("inkling2 drafter upload: {e}")))?;
        drop(host);
        let embed_norm = rd.dev(&w.embed_norm, &mut total)?;
        total += dw.bytes();
        let planned = drafter_weight_bytes(cfg, w);
        if dw.bytes() + embed_norm.bytes() as u64 != planned {
            return Err(ModelError::Config(format!(
                "inkling2: the drafter's weights hold {} bytes, the plan priced {planned}",
                dw.bytes() + embed_norm.bytes() as u64
            )));
        }
        Some((dw, embed_norm))
    } else {
        None
    };
    // every file of the folder this rank read from: out of the page cache
    evict(inv.files.iter().map(|f| dir.join(f)));
    gb_cuda::rt::device_sync()?;
    Ok(DevWeights {
        rank: w.rank,
        ranks: w.ranks,
        embed,
        embed_norm_f32,
        layers,
        output_query,
        norm,
        unembed,
        drafter,
        bytes: total,
    })
}

/// The drafter's host weights at the rank's cuts, read as the bind sliced them (nothing whole is read and cut here).
fn host_drafter(rd: &Reader<'_>, d: &BoundDrafter, geo: dspark::Geometry) -> Result<HostDrafter, ModelError> {
    let g = |t: &Tensor| -> Result<Vec<u16>, ModelError> { Ok(u16s(&rd.bytes(t)?)) };
    let gq = |t: &Tensor, part: &str| -> Result<Vec<u16>, ModelError> { Ok(u16s(&rd.qbytes(t, part)?)) };
    let mut layers = Vec::with_capacity(d.layers.len());
    for l in &d.layers {
        layers.push(HostLayer {
            dflare_norm: g(&l.dflare_norm)?,
            input_norm: g(&l.input_norm)?,
            post_attention_norm: g(&l.post_attention_norm)?,
            q_proj: gq(&l.q_proj, "drafter_attn")?,
            k_proj: gq(&l.k_proj, "drafter_attn")?,
            v_proj: gq(&l.v_proj, "drafter_attn")?,
            o_proj: gq(&l.o_proj, "drafter_attn")?,
            q_norm: g(&l.q_norm)?,
            k_norm: g(&l.k_norm)?,
            k_proj_ctx: gq(&l.k_proj_ctx, "drafter_attn")?,
            v_proj_ctx: gq(&l.v_proj_ctx, "drafter_attn")?,
            k_norm_ctx: g(&l.k_norm_ctx)?,
            gate_proj: gq(&l.gate_proj, "drafter_mlp")?,
            up_proj: gq(&l.up_proj, "drafter_mlp")?,
            down_proj: gq(&l.down_proj, "drafter_mlp")?,
        });
    }
    let m = &d.markov;
    let host = HostDrafter {
        geo,
        fuse_weight: g(&d.fuse_weight)?,
        mask_embed: g(&d.mask_embed)?,
        norm: g(&d.norm)?,
        layers,
        markov: HostMarkov {
            dflare_norm: g(&m.dflare_norm)?,
            rnn_proj: g(&m.rnn_proj)?,
            rnn_bias: g(&m.rnn_bias)?,
            markov_w1: g(&m.markov_w1)?,
            hidden_out: g(&m.hidden_out)?,
            hidden_out_bias: g(&m.hidden_out_bias)?,
        },
    };
    host.check().map_err(|e| ModelError::Config(format!("inkling2 drafter at the bind's cuts: {e}")))?;
    Ok(host)
}

/// Device bytes the drafter's weights take on rank `w.rank` (when the engine drafts), from the bind alone: every tensor at its cut
/// (q|k|v and gate|up fused, `rnn_proj` split by columns: the same bytes) but the Markov head's `hidden_out` and its bias, which are
/// folded into the rank's unembed shard (`fold_w` `[shard][256]`, `fold_b` `[shard]`, bf16) and freed; the softmaxed `fuse_weight`
/// as f32; `embed_norm` once more as bf16. Equal to `DraftWeights::bytes` plus the bf16 norm (the boot checks it).
pub fn drafter_weight_bytes(cfg: &Inkling2Config, w: &Inkling2Weights) -> u64 {
    let d = &w.drafter;
    let mut t = 0u64;
    for l in &d.layers {
        for x in [
            &l.dflare_norm,
            &l.input_norm,
            &l.post_attention_norm,
            &l.q_proj,
            &l.k_proj,
            &l.v_proj,
            &l.o_proj,
            &l.q_norm,
            &l.k_norm,
            &l.k_proj_ctx,
            &l.v_proj_ctx,
            &l.k_norm_ctx,
            &l.gate_proj,
            &l.up_proj,
            &l.down_proj,
        ] {
            t += x.local_bytes();
        }
    }
    let m = &d.markov;
    t += d.mask_embed.local_bytes() + d.norm.local_bytes();
    t += m.dflare_norm.local_bytes() + m.rnn_proj.local_bytes() + m.rnn_bias.local_bytes() + m.markov_w1.local_bytes();
    // the softmaxed mixing weights, f32 `[6][8]`
    t += (d.fuse_weight.shape.iter().product::<usize>() * 4) as u64;
    let shard = (w.unembed.local_shape()[0]) as u64;
    t += shard * cfg.mtp.markov_rank as u64 * 2 + shard * 2;
    t + w.embed_norm.local_bytes()
}

/// Device bytes rank `rank`'s weights take, from the bind alone (no read): what the memory plan takes out before it prices the
/// KV pool. The fused and pre-scaled copies are the same size as the slices they replace; the f32 norms and the expert scales
/// (fp16 on the device) are counted as loaded.
pub fn weight_bytes(cfg: &Inkling2Config, w: &Inkling2Weights) -> u64 {
    let mut t = 0u64;
    let plain = |t: &Tensor| t.local_bytes();
    t += plain(&w.embed) + 2 * plain(&w.embed_norm) + plain(&w.norm) + plain(&w.unembed) + plain(&w.attn_res.output_query);
    for (l, lw) in w.layers.iter().enumerate() {
        let a = &lw.attn;
        t += match &lw.norms {
            AttnNorms::Local { attn_norm } => plain(attn_norm) * if l == 0 { 3 } else { 1 },
            AttnNorms::Global { q, k, v } => plain(q) + plain(k) + plain(v),
        };
        if l > 0 {
            t += plain(&w.attn_res.attn_queries[l - 1]);
        }
        t += plain(&w.attn_res.mlp_queries[l]);
        for x in [&a.wq, &a.wr, &a.gate, &a.sink, &a.wk, &a.wv, &a.wo, &a.q_scale, &a.r_scale, &a.rel_proj] {
            t += plain(x);
        }
        for c in [&a.k_conv, &a.v_conv] {
            t += match c {
                KvConv::Static { weight } => plain(weight),
                KvConv::Dynamic { static_w, weight_proj } => plain(static_w) + plain(weight_proj),
            };
        }
        t += plain(&lw.attn_sconv) + plain(&lw.mlp_sconv) + plain(&lw.mlp_norm) + plain(&lw.router) + plain(&lw.router_bias);
        for e in &lw.experts {
            for g in [&e.gate, &e.up, &e.down] {
                t += g.info.trellis.bytes + (g.info.k + g.info.n) as u64 * 2;
            }
        }
    }
    let _ = cfg;
    t
}

#[cfg(test)]
mod mxfp8_tests {
    use super::*;

    fn bf16_bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes()).collect()
    }

    fn values(b: &[u8]) -> Vec<f32> {
        b.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect()
    }

    fn lcg(seed: &mut u64) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        // a sum of uniforms: roughly normal, weight-like
        (0..4).map(|i| (((*seed >> (8 + 12 * i)) & 0xFFF) as f32 / 4096.0) - 0.5).sum::<f32>() * 0.05
    }

    #[test]
    fn e4m3_values_are_the_format_s() {
        assert_eq!(e4m3_rtn(1.0), 1.0);
        assert_eq!(e4m3_rtn(448.0), 448.0);
        assert_eq!(e4m3_rtn(1000.0), 448.0, "saturates");
        assert_eq!(e4m3_rtn(-1000.0), -448.0);
        assert_eq!(e4m3_rtn(1.0625), 1.0, "a tie rounds to even (1.0625 is halfway between 1.0 and 1.125)");
        assert_eq!(e4m3_rtn(1.1875), 1.25, "a tie rounds to even (1.1875 is halfway between 1.125 and 1.25)");
        assert_eq!(e4m3_rtn(2f32.powi(-9)), 2f32.powi(-9), "the smallest subnormal");
        assert_eq!(e4m3_rtn(2f32.powi(-11)), 0.0, "below half the smallest subnormal");
        assert!(e4m3_rtn(-0.0).is_sign_negative());
    }

    #[test]
    fn roundtrip_is_idempotent_bounded_and_exact_in_bf16() {
        let (rows, k) = (6, 128);
        let mut seed = 7u64;
        let mut v: Vec<f32> = (0..rows * k).map(|_| lcg(&mut seed)).collect();
        v[5] = 0.0; // a zero among normals
        v[k + 3] = -3.0 * v[k + 3]; // an outlier in a block
        let orig = bf16_bytes(&v);
        let mut q = orig.clone();
        mxfp8_roundtrip(&mut q, k);
        let (a, b) = (values(&orig), values(&q));
        // a block's error is at most 1/8 of its largest element: half an e4m3 step is 16 scales in the top binade (2^-4 of amax at the least), twice that
        // when the top element is clipped (448..512 of the scale) or the doubled scale is chosen; and the whole matrix's relative RMS error is bounded by
        // the relative step 2^-3 (half of it, over sqrt(3) for a uniform error, in the best case)
        let (mut se, mut sx) = (0f64, 0f64);
        for blk in 0..rows * k / 32 {
            let s = &a[blk * 32..blk * 32 + 32];
            let amax = s.iter().fold(0f32, |m, x| m.max(x.abs()));
            for i in 0..32 {
                let err = (a[blk * 32 + i] - b[blk * 32 + i]).abs();
                assert!(
                    err <= amax / 8.0 * 1.0001,
                    "block {blk} element {i}: {} -> {} (error {err}, amax {amax})",
                    s[i],
                    b[blk * 32 + i]
                );
                se += (err as f64) * (err as f64);
                sx += (s[i] as f64) * (s[i] as f64);
            }
        }
        assert!((se / sx).sqrt() < 0.04, "relative RMS error {}", (se / sx).sqrt());
        let mut again = q.clone();
        mxfp8_roundtrip(&mut again, k);
        assert_eq!(again, q, "rounding twice changes nothing");
        assert_eq!(b[5], 0.0);
        // the values of a block are e4m3 values times one power of two: at most 4 significant bits
        for x in &b {
            assert_eq!(x.to_bits() & 0x0000_FFFF, 0, "representable in bf16");
            let m = (x.to_bits() & 0x007F_FFFF) >> 16; // the 7 bf16 mantissa bits: an e4m3 value has only the top 3 set
            assert_eq!(m & 0b1111, 0, "{x}: more than 3 mantissa bits");
        }
    }

    #[test]
    fn a_zero_block_and_a_saturating_block_survive() {
        let mut v = vec![0f32; 64];
        v[32] = 1.0e30; // a block whose amax scales to 2^8..: the outlier maps onto 448 after scaling and stays within a step
        let mut q = bf16_bytes(&v);
        mxfp8_roundtrip(&mut q, 64);
        let b = values(&q);
        assert!(b[..32].iter().all(|x| *x == 0.0));
        assert!(((b[32] / 1.0e30) - 1.0).abs() < 0.07);
    }
}
