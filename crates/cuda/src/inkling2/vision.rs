//! `vision_inkling2` (`csrc/inkling2_vision.cu` + the bf16 linears of [`super::linear`]): Inkling 2's PE-style vision tower and its 2x2
//! merge projector (the port spec §5), on one device, for one or more images at once.
//!
//! An image of `rows x cols` language-model tokens (40-pixel cells, `gb_vision::inkling2`) is `2 rows x 2 cols` native 20-pixel patches.
//! Its token rows in the tower are a CLS row, then its native patches in **merge order**: LM token `t` (raster over the cells), then the
//! cell's patches `(my, mx)` in raster order — the order the preprocessor writes them and HF transformers' `Inkling2VisionEmbeddings`
//! reads `pixel_values` in, so the merge is a reshape (four consecutive rows are one token's 4,096-wide projector input) and no gather.
//! Attention is non-causal within an image, so the row order changes nothing but the summation order.
//!
//! Numerics (vLLM PR #67325 `ops/vision.py` rounding points, our own fixed orders):
//!
//! * every projection is [`super::linear::linear`] (bf16 x bf16, fp32 accumulate in the K order fixed by `k`, row-invariant); a bias is
//!   added to the fp32 sum before the one rounding to bf16 (`nn.Linear`); the patch embedding's K = 1,200 is zero-padded to 1,216 (exact);
//!   the Mini's tower ([`Inkling2VisionTower::load_exl3`]) runs the same stages with its 6-bit EXL3 groups in place of the bf16 matrices
//!   (one [`super::linear::exl3_project`] launch per tensor, fp32 out, so q, k and v are three launches into three fp32 matrices that
//!   `qkv_post3` rotates and packs) and its biases per [`BiasMode`];
//! * position embedding: the 32 x 32 grid bilinearly resized (align_corners=False, clamped, V's `_lerp` FMA order) to the native grid;
//!   `hidden = bf16(patch + bf16(lerp))`, CLS `bf16(class + cls_position)`, then `ln_pre` (the residual, bf16);
//! * LayerNorm eps 1e-5 with bias, fp32 statistics, `fma(w, (x - mean) * rstd, b)`, bf16 out;
//! * 2D axial interleaved RoPE on q and k: pair `p < 16` of a head turns by `(x + 1) * inv_freq[p]`, pair `p >= 16` by
//!   `(y + 1) * inv_freq[p - 16]`, `inv_freq[i] = f32(10000^(-4i/64))` from f64, CLS by 0; `(e, o) -> (fma(e, c, -o s), fma(o, c, e s))`;
//! * attention scale 1/8, fp32 online softmax over the image's rows in row order, bf16 out;
//! * residual `h = bf16(h + bf16(u * gamma))` with `u` the bf16 projection; MLP `c_proj(bf16(gelu_erf(c_fc)))`;
//! * projector `proj_out(bf16(gelu_erf(proj_in(four rows))))`, no bias, bf16 `[tokens, out_hidden]` out (4,608 for the Small, the Mini's 2,304).
//!
//! A row's bits are a function of its image alone: an image encodes to the same bits alone or in any batch (tested).
#![allow(clippy::too_many_arguments)]

use super::check;
use super::linear::{exl3_project, exl3_workspace_bytes, linear, Exl3Out, LinOut};
use crate::exl3_linear::{Exl3Weights, MAX_DECODE_ROWS};
use crate::rt::{CudaError, DevBuf, HostStage, Stream};
use gb_exl3::checkpoint::LoadedGroup;

mod ffi {
    use core::ffi::c_void;
    crate::launchers! {
        pub fn gb_inkling2_vis_embed(
            pe: *const c_void,
            meta: *const c_void,
            prow: *const c_void,
            grid: *const c_void,
            cls: *const c_void,
            cls_pos: *const c_void,
            pre_w: *const c_void,
            pre_b: *const c_void,
            ln_w: *const c_void,
            ln_b: *const c_void,
            hidden: *mut c_void,
            normed: *mut c_void,
            rows: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_inkling2_vis_qkv_post(
            acc: *const c_void,
            bias: *const c_void,
            meta: *const c_void,
            inv_freq: *const c_void,
            qkv: *mut c_void,
            row0: i32,
            rows: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_inkling2_vis_qkv_post3(
            accq: *const c_void,
            acck: *const c_void,
            accv: *const c_void,
            lda: i32,
            bias: *const c_void,
            meta: *const c_void,
            inv_freq: *const c_void,
            qkv: *mut c_void,
            row0: i32,
            rows: i32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_inkling2_vis_attention(
            qkv: *const c_void,
            cu: *const c_void,
            out: *mut c_void,
            images: i32,
            max_len: i32,
            scale: f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_inkling2_vis_resid(
            acc: *const c_void,
            bias: *const c_void,
            gamma: *const c_void,
            hidden: *mut c_void,
            ln_w: *const c_void,
            ln_b: *const c_void,
            normed: *mut c_void,
            row0: i32,
            rows: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;
        pub fn gb_inkling2_vis_bias_gelu(acc: *const c_void, bias: *const c_void, out: *mut c_void, rows: i32, n: i32, stream: *mut c_void) -> i32;
    }
}

/// Tower width.
pub const WIDTH: usize = 1024;
pub const HEADS: usize = 16;
pub const HEAD_DIM: usize = 64;
/// MLP width (`mlp_ratio` 4).
pub const MLP: usize = 4096;
/// Encoder layers of the pack.
pub const LAYERS: usize = 23;
/// Native patch side in pixels, and native patches per side of one LM token.
pub const PATCH: usize = 20;
pub const MERGE: usize = 2;
/// A native patch's features `(py, px, c)`, and the same zero-padded to the linear's 32-multiple.
pub const PATCH_K: usize = 3 * PATCH * PATCH;
pub const PATCH_K_PAD: usize = 1216;
/// The projector's input (four native rows) and hidden width.
pub const MERGED: usize = MERGE * MERGE * WIDTH;
pub const PROJ_HIDDEN: usize = 4096;
/// The language model's width: one feature row per image token.
pub const OUT_HIDDEN: usize = 4608;
/// Side of the learned position grid.
pub const POS_GRID: usize = 32;
pub const LN_EPS: f32 = 1e-5;
pub const ROPE_THETA: f64 = 10_000.0;
/// Checkpoint prefix of every tower tensor.
pub const PREFIX: &str = "model.visual.";

/// `inv_freq[i] = 10000^(-4i / 64)` for `i < 16`, computed in f64 and rounded to f32 (V's `_rope_inv_freq`).
pub fn inv_freq() -> [f32; HEAD_DIM / 4] {
    std::array::from_fn(|i| ROPE_THETA.powf(-((4 * i) as f64) / HEAD_DIM as f64) as f32)
}

/// One image to encode: its native patches (bf16 bits `[4 * rows * cols, PATCH_K]`, merge order) and its LM grid.
#[derive(Clone, Copy, Debug)]
pub struct TowerImage<'a> {
    pub patches: &'a [u16],
    pub rows: usize,
    pub cols: usize,
}

impl TowerImage<'_> {
    pub fn tokens(&self) -> usize {
        self.rows * self.cols
    }
    /// Tower rows: the CLS row and the native patches.
    pub fn tower_rows(&self) -> usize {
        MERGE * MERGE * self.tokens() + 1
    }
}

/// The per-row tables of a batch: `meta` (native y, x, grid h, grid w; CLS y = x = -1), the patch row of every tower row, and the
/// image row offsets.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BatchPlan {
    pub meta: Vec<[i32; 4]>,
    pub prow: Vec<i32>,
    pub cu: Vec<i32>,
    pub max_len: usize,
}

impl BatchPlan {
    pub fn new(grids: &[(usize, usize)]) -> Self {
        let (mut meta, mut prow, mut cu) = (Vec::new(), Vec::new(), vec![0i32]);
        let (mut patch0, mut max_len) = (0usize, 0usize);
        for &(rows, cols) in grids {
            let (h, w) = ((MERGE * rows) as i32, (MERGE * cols) as i32);
            meta.push([-1, -1, h, w]);
            prow.push(0);
            for t in 0..rows * cols {
                let (ty, tx) = (t / cols, t % cols);
                for s in 0..MERGE * MERGE {
                    let (y, x) = (ty * MERGE + s / MERGE, tx * MERGE + s % MERGE);
                    meta.push([y as i32, x as i32, h, w]);
                    prow.push((patch0 + t * MERGE * MERGE + s) as i32);
                }
            }
            patch0 += MERGE * MERGE * rows * cols;
            max_len = max_len.max(MERGE * MERGE * rows * cols + 1);
            cu.push(meta.len() as i32);
        }
        Self { meta, prow, cu, max_len }
    }
}

/// One projection's weight: bf16 `[n, k]` (the Small's tower) or a dense EXL3 group (the Mini's 6-bit linears).
enum Lin {
    Bf16(DevBuf),
    Exl3(Exl3Weights),
}

/// A block's attention input projection: the Small's fused bf16 `[3 * WIDTH, WIDTH]` matrix, or the Mini's three EXL3 groups (q, k, v: each
/// has its own scales, so each is one launch).
enum Qkv {
    Fused(DevBuf),
    Split(Box<[Exl3Weights; 3]>),
}

/// A block's weights. A `b*` bias is the bf16 vector the post kernels add in fp32 before their one rounding; `None` when the EXL3
/// projection's epilogue adds it ([`BiasMode::Epilogue`]).
struct Layer {
    ln1: (DevBuf, DevBuf),
    ln2: (DevBuf, DevBuf),
    qkv: Qkv,
    bqkv: Option<DevBuf>,
    wo: Lin,
    bo: Option<DevBuf>,
    ls1: DevBuf,
    ls2: DevBuf,
    wfc: Lin,
    bfc: Option<DevBuf>,
    wproj: Lin,
    bproj: Option<DevBuf>,
}

/// The tower's weights on the device and the scratch of its largest batch.
pub struct Inkling2VisionTower {
    patch_w: DevBuf,
    pos_grid: DevBuf,
    cls: DevBuf,
    cls_pos: DevBuf,
    ln_pre: (DevBuf, DevBuf),
    layers: Vec<Layer>,
    proj_in: Lin,
    proj_out: Lin,
    inv_freq: DevBuf,
    /// Width of a feature row (the language model's hidden size).
    out_hidden: usize,
    /// Tower rows the scratch holds (CLS rows included).
    max_rows: usize,
    /// fp32 values the projection scratch `acc` holds: a projection of width `n` runs over `acc_floats / n` rows at a time.
    acc_floats: usize,
    s: Scratch,
    /// The host copies of a batch's inputs, queued on the caller's stream and kept until its next [`Inkling2VisionTower::stage`].
    hs: HostStage,
}

struct Scratch {
    patches: DevBuf,
    meta: DevBuf,
    prow: DevBuf,
    cu: DevBuf,
    hidden: DevBuf,
    normed: DevBuf,
    qkv: DevBuf,
    attn: DevBuf,
    mlp: DevBuf,
    acc: DevBuf,
    feats: DevBuf,
    /// The EXL3 projections' workspace (a 16-byte view for the bf16 tower).
    ws: DevBuf,
}

/// A weight reader: the checkpoint tensor `name` of `shape` as bf16 bits (`Pack::bf16`, or a test's synthetic table).
pub type Load<'a> = dyn FnMut(&str, &[usize]) -> Result<Vec<u16>, String> + 'a;

/// An EXL3 group reader: the group of prefix `name` (without `.trellis`) as `Pack::group` reads it, or a test's.
pub type LoadGroup<'a> = dyn FnMut(&str) -> Result<LoadedGroup, String> + 'a;

/// How the Mini tower's biases reach the activations (the port spec 5: BF16 biases stored inside the EXL3 groups).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BiasMode {
    /// The bf16 biases are uploaded exactly as stored and the post kernels add them in fp32 to the unrounded fp32 projection: every
    /// bias value is exact. The EXL3 projections run without an epilogue bias.
    Exact,
    /// The EXL3 epilogue adds the bias as `Exl3Weights::from_loaded` uploads it, fp16 (3 of the pack's 211,968 values are not exact there:
    /// worst absolute error 2.98e-8). The post kernels add nothing.
    Epilogue,
}

/// Where [`Inkling2VisionTower::load_from`] gets its projections.
enum Source<'a, 'b> {
    Bf16,
    Exl3 { group: &'a mut LoadGroup<'b>, bias: BiasMode },
}

/// A batch whose inputs are on the device ([`Inkling2VisionTower::stage`]): what [`Inkling2VisionTower::run`] needs.
#[derive(Clone, Debug)]
pub struct Staged {
    rows: usize,
    tokens: usize,
    image_tokens: Vec<usize>,
    cu: Vec<i32>,
    max_len: usize,
}

impl Staged {
    /// Tokens of the whole batch (the rows of [`Inkling2VisionTower::features`] that are valid).
    pub fn tokens(&self) -> usize {
        self.tokens
    }
}

/// `qkv[row0 .. row0 + rows] = rope(bf16(acc + bias))` from the fused fp32 projection `acc` `[rows, 3072]` (q, k, v side by side): the
/// Small's tower. `bias` bf16 `[3072]`, or `None` when `acc` already holds it. `meta` and `qkv` cover every row of the batch.
pub fn qkv_post(
    acc: &DevBuf,
    bias: Option<&DevBuf>,
    meta: &DevBuf,
    inv_freq: &DevBuf,
    qkv: &mut DevBuf,
    row0: usize,
    rows: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    if acc.bytes() < rows * 3 * WIDTH * 4 || qkv.bytes() < (row0 + rows) * 3 * WIDTH * 2 || meta.bytes() < (row0 + rows) * 16 {
        return Err(super::INVALID);
    }
    unsafe {
        check(ffi::gb_inkling2_vis_qkv_post(
            acc.ptr(),
            bias.map_or(core::ptr::null(), |b| b.ptr() as *const _),
            meta.ptr(),
            inv_freq.ptr(),
            qkv.ptr(),
            row0 as i32,
            rows as i32,
            st.raw(),
        ))
    }
}

/// [`qkv_post`] from three fp32 projections `q`, `k`, `v` of `[rows, 1024]` (row stride `lda` >= 1,024): the Mini's three EXL3 outputs.
pub fn qkv_post3(
    q: &DevBuf,
    k: &DevBuf,
    v: &DevBuf,
    lda: usize,
    bias: Option<&DevBuf>,
    meta: &DevBuf,
    inv_freq: &DevBuf,
    qkv: &mut DevBuf,
    row0: usize,
    rows: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    let need = rows.saturating_sub(1) * lda * 4 + WIDTH * 4;
    if lda < WIDTH
        || [q, k, v].iter().any(|b| b.bytes() < need)
        || qkv.bytes() < (row0 + rows) * 3 * WIDTH * 2
        || meta.bytes() < (row0 + rows) * 16
    {
        return Err(super::INVALID);
    }
    unsafe {
        check(ffi::gb_inkling2_vis_qkv_post3(
            q.ptr(),
            k.ptr(),
            v.ptr(),
            lda as i32,
            bias.map_or(core::ptr::null(), |b| b.ptr() as *const _),
            meta.ptr(),
            inv_freq.ptr(),
            qkv.ptr(),
            row0 as i32,
            rows as i32,
            st.raw(),
        ))
    }
}

fn up(v: &[u16]) -> Result<DevBuf, String> {
    DevBuf::from_slice(v).map_err(|e| format!("vision weight upload: {e:?}"))
}

fn up_opt(v: Option<Vec<u16>>) -> Result<Option<DevBuf>, String> {
    v.map(|v| up(&v)).transpose()
}

fn view(bytes: usize) -> Result<DevBuf, String> {
    DevBuf::zeroed_view(bytes.max(16)).map_err(|e| format!("vision scratch of {bytes} B: {e:?}"))
}

/// The projection `name` `[n, k]` with its bias (when `bias`): the bf16 matrix of the Small's pack, or an EXL3 group of the Mini's. The
/// bias comes back as bf16 bits when the post kernels are to add it (always for the bf16 tower, [`BiasMode::Exact`] for EXL3).
fn lin_from(
    get: &mut Load<'_>,
    src: &mut Source<'_, '_>,
    name: &str,
    n: usize,
    k: usize,
    bias: bool,
) -> Result<(Lin, Option<Vec<u16>>), String> {
    match src {
        Source::Bf16 => {
            let w = get(&format!("{name}.weight"), &[n, k])?;
            let b = if bias { Some(get(&format!("{name}.bias"), &[n])?) } else { None };
            Ok((Lin::Bf16(up(&w)?), b))
        }
        Source::Exl3 { group, bias: mode } => {
            let mut lg = group(name)?;
            if (lg.group.k, lg.group.n) != (k, n) {
                return Err(format!("`{name}`: an EXL3 group of {} x {}, the tower wants {k} x {n}", lg.group.k, lg.group.n));
            }
            if lg.bias.is_some() != bias {
                return Err(format!(
                    "`{name}`: the group {} a bias, the tower expects it {}",
                    if lg.bias.is_some() { "has" } else { "has no" },
                    if bias { "to" } else { "not to" }
                ));
            }
            let bits = match (*mode, lg.bias.take()) {
                (BiasMode::Exact, Some(b)) => {
                    let mut bits = Vec::with_capacity(b.len());
                    for v in &b {
                        let f = *v as f32;
                        if f64::from(f) != *v || f.to_bits() & 0xffff != 0 {
                            return Err(format!("`{name}.bias` holds {v}, which is not a bf16 value"));
                        }
                        bits.push((f.to_bits() >> 16) as u16);
                    }
                    Some(bits)
                }
                (BiasMode::Epilogue, b) => {
                    lg.bias = b;
                    None
                }
                (BiasMode::Exact, None) => None,
            };
            Ok((Lin::Exl3(Exl3Weights::from_loaded(&lg).map_err(|e| format!("`{name}`: {e:?}"))?), bits))
        }
    }
}

/// The EXL3 workspace the largest call over `rows` rows of any of `ws` needs.
fn workspace_for<'a>(ws: impl Iterator<Item = &'a Exl3Weights>, rows: usize) -> usize {
    ws.map(|w| exl3_workspace_bytes(w, rows).max(exl3_workspace_bytes(w, rows.min(MAX_DECODE_ROWS)))).max().unwrap_or(0)
}

/// `y = x @ w^T` of whichever kind `w` is; `out` is [`LinOut::F32`] or [`LinOut::Bf16`] (an EXL3 projection takes contiguous `x` and `y`:
/// `ldx == k`, `ldy == n`).
fn project(
    w: &Lin,
    x: &DevBuf,
    ldx: usize,
    y: &mut DevBuf,
    ldy: usize,
    m: usize,
    k: usize,
    n: usize,
    out: LinOut,
    ws: &mut DevBuf,
    st: &Stream,
) -> Result<(), CudaError> {
    match w {
        Lin::Bf16(w) => linear(x, ldx, w, y, ldy, m, k, n, out, st),
        Lin::Exl3(w) => {
            let out = match out {
                LinOut::F32 => Exl3Out::F32,
                LinOut::Bf16 => Exl3Out::Bf16,
                _ => return Err(super::INVALID),
            };
            if (w.k, w.n) != (k, n) || ldx != k || ldy != n {
                return Err(super::INVALID);
            }
            exl3_project(w, x, y, m, out, ws, st)
        }
    }
}

impl Inkling2VisionTower {
    /// Tower rows a batch of `tokens` LM tokens over `images` images takes.
    pub fn rows_for(tokens: usize, images: usize) -> usize {
        MERGE * MERGE * tokens + images
    }

    /// Scratch bytes of the Small's bf16 tower for `max_rows` tower rows: patches (padded), the residual, the norm, q/k/v, attention, the
    /// MLP, one fp32 projection chunk of `max_rows x 1024` and the feature rows. [`Self::scratch_allocated`] is the figure of a loaded
    /// tower of either kind.
    pub fn scratch_bytes(max_rows: usize) -> usize {
        let tokens = max_rows / (MERGE * MERGE);
        max_rows * (PATCH_K_PAD * 2 + 16 + 4 + 4 + (WIDTH * 3 + 3 * WIDTH + MLP) * 2 + WIDTH * 4) + 4 + tokens * OUT_HIDDEN * 2
    }

    /// Load the Small's tower (bf16 projections) through `load` (checkpoint names under [`PREFIX`]), `layers` layers, with the scratch of a
    /// batch of up to `max_rows` tower rows ([`Self::rows_for`]); its feature rows are [`OUT_HIDDEN`] wide.
    pub fn load(load: &mut Load<'_>, layers: usize, max_rows: usize) -> Result<Self, String> {
        Self::load_from(load, &mut Source::Bf16, layers, max_rows, OUT_HIDDEN)
    }

    /// Load the Mini's tower: plain tensors (the patch embedding, positions, norms, layer scales) through `load`, every projection (the
    /// block's q, k, v, out, c_fc, c_proj with their biases, and the projector's two without) as the dense EXL3 group `group` reads, the
    /// biases per `bias`. The feature rows are `out_hidden` wide (the text width, 2,304). The scratch holds `max_rows` tower rows and the
    /// largest EXL3 workspace of a call over that many.
    pub fn load_exl3(
        load: &mut Load<'_>,
        group: &mut LoadGroup<'_>,
        layers: usize,
        max_rows: usize,
        out_hidden: usize,
        bias: BiasMode,
    ) -> Result<Self, String> {
        Self::load_from(load, &mut Source::Exl3 { group, bias }, layers, max_rows, out_hidden)
    }

    fn load_from(
        load: &mut Load<'_>,
        src: &mut Source<'_, '_>,
        layers: usize,
        max_rows: usize,
        out_hidden: usize,
    ) -> Result<Self, String> {
        let p = format!("{PREFIX}backbone.");
        let w = WIDTH;
        let mut get = |name: &str, shape: &[usize]| -> Result<Vec<u16>, String> {
            let v = load(name, shape)?;
            let n: usize = shape.iter().product();
            if v.len() != n {
                return Err(format!("`{name}`: {} values for shape {shape:?}", v.len()));
            }
            Ok(v)
        };
        // the patch embedding [1024, 1200], each row zero-padded to 1216 columns
        let pw = get(&format!("{p}embeddings.patch_embedding.weight"), &[w, PATCH_K])?;
        let mut padded = vec![0u16; w * PATCH_K_PAD];
        for (dst, src) in padded.chunks_exact_mut(PATCH_K_PAD).zip(pw.chunks_exact(PATCH_K)) {
            dst[..PATCH_K].copy_from_slice(src);
        }
        let patch_w = up(&padded)?;
        let pos_grid = up(&get(&format!("{p}embeddings.position_embedding"), &[POS_GRID * POS_GRID, w])?)?;
        let cls = up(&get(&format!("{p}embeddings.class_embedding"), &[w])?)?;
        let cls_pos = up(&get(&format!("{p}embeddings.cls_position_embedding"), &[w])?)?;
        let pair = |get: &mut Load<'_>, name: &str| -> Result<(DevBuf, DevBuf), String> {
            Ok((up(&get(&format!("{name}.weight"), &[w])?)?, up(&get(&format!("{name}.bias"), &[w])?)?))
        };
        let ln_pre = pair(&mut get, &format!("{p}ln_pre"))?;
        let mut ls = Vec::with_capacity(layers);
        for l in 0..layers {
            let q = format!("{p}layers.{l}.");
            let ln1 = pair(&mut get, &format!("{q}ln_1"))?;
            let ln2 = pair(&mut get, &format!("{q}ln_2"))?;
            let (qkv, bqkv) = match src {
                Source::Bf16 => {
                    let (mut wqkv, mut bqkv) = (Vec::with_capacity(3 * w * w), Vec::with_capacity(3 * w));
                    for proj in ["q_proj", "k_proj", "v_proj"] {
                        wqkv.extend(get(&format!("{q}self_attn.{proj}.weight"), &[w, w])?);
                        bqkv.extend(get(&format!("{q}self_attn.{proj}.bias"), &[w])?);
                    }
                    (Qkv::Fused(up(&wqkv)?), Some(up(&bqkv)?))
                }
                Source::Exl3 { .. } => {
                    let mut parts = Vec::with_capacity(3);
                    let mut bias = Some(Vec::with_capacity(3 * w));
                    for proj in ["q_proj", "k_proj", "v_proj"] {
                        let (lin, b) = lin_from(&mut get, src, &format!("{q}self_attn.{proj}"), w, w, true)?;
                        let Lin::Exl3(lin) = lin else { unreachable!("an EXL3 source gives EXL3 weights") };
                        parts.push(lin);
                        match (&mut bias, b) {
                            (Some(all), Some(b)) => all.extend(b),
                            _ => bias = None,
                        }
                    }
                    let Ok(parts) = <[Exl3Weights; 3]>::try_from(parts) else { unreachable!("three projections") };
                    (Qkv::Split(Box::new(parts)), up_opt(bias)?)
                }
            };
            let (wo, bo) = lin_from(&mut get, src, &format!("{q}self_attn.out_proj"), w, w, true)?;
            let (wfc, bfc) = lin_from(&mut get, src, &format!("{q}mlp.c_fc"), MLP, w, true)?;
            let (wproj, bproj) = lin_from(&mut get, src, &format!("{q}mlp.c_proj"), w, MLP, true)?;
            ls.push(Layer {
                ln1,
                ln2,
                qkv,
                bqkv,
                wo,
                bo: up_opt(bo)?,
                ls1: up(&get(&format!("{q}ls_1.gamma"), &[w])?)?,
                ls2: up(&get(&format!("{q}ls_2.gamma"), &[w])?)?,
                wfc,
                bfc: up_opt(bfc)?,
                wproj,
                bproj: up_opt(bproj)?,
            });
        }
        let (proj_in, _) = lin_from(&mut get, src, &format!("{PREFIX}proj_in"), PROJ_HIDDEN, MERGED, false)?;
        let (proj_out, _) = lin_from(&mut get, src, &format!("{PREFIX}proj_out"), out_hidden, PROJ_HIDDEN, false)?;
        let inv_freq = DevBuf::from_slice(&inv_freq()).map_err(|e| format!("{e:?}"))?;
        let r = max_rows.max(MERGE * MERGE + 1);
        // one fp32 projection chunk of `r x 1024` as the Small's tower holds: a projection of width n runs over `acc_floats / n` rows
        let exl3 = matches!(src, Source::Exl3 { .. });
        let acc_floats = r * w;
        let ws_bytes = if exl3 {
            let mut all: Vec<&Exl3Weights> = Vec::new();
            for l in &ls {
                if let Qkv::Split(t) = &l.qkv {
                    all.extend(t.iter());
                }
                all.extend(
                    [&l.wo, &l.wfc, &l.wproj].into_iter().filter_map(|x| if let Lin::Exl3(e) = x { Some(e) } else { None }),
                );
            }
            all.extend([&proj_in, &proj_out].into_iter().filter_map(|x| if let Lin::Exl3(e) = x { Some(e) } else { None }));
            workspace_for(all.into_iter(), r)
        } else {
            0
        };
        let s = Scratch {
            patches: view(r * PATCH_K_PAD * 2)?,
            meta: view(r * 16)?,
            prow: view(r * 4)?,
            cu: view((r + 1) * 4)?,
            hidden: view(r * w * 2)?,
            normed: view(r * w * 2)?,
            qkv: view(r * 3 * w * 2)?,
            attn: view(r * w * 2)?,
            mlp: view(r * MLP * 2)?,
            acc: view(acc_floats * 4)?,
            feats: view(r / (MERGE * MERGE) * out_hidden * 2)?,
            ws: view(ws_bytes)?,
        };
        Ok(Self {
            patch_w,
            pos_grid,
            cls,
            cls_pos,
            ln_pre,
            layers: ls,
            proj_in,
            proj_out,
            inv_freq,
            out_hidden,
            max_rows: r,
            acc_floats,
            s,
            hs: HostStage::new(),
        })
    }

    /// Tower rows the scratch holds.
    pub fn max_rows(&self) -> usize {
        self.max_rows
    }

    /// Width of a feature row.
    pub fn out_hidden(&self) -> usize {
        self.out_hidden
    }

    /// Bytes of scratch this tower allocated (its buffers' sizes, the EXL3 workspace included).
    pub fn scratch_allocated(&self) -> usize {
        let s = &self.s;
        [&s.patches, &s.meta, &s.prow, &s.cu, &s.hidden, &s.normed, &s.qkv, &s.attn, &s.mlp, &s.acc, &s.feats, &s.ws]
            .iter()
            .map(|b| b.bytes())
            .sum()
    }

    /// The feature rows of the last [`Self::encode`]: bf16 `[tokens, out_hidden]`, the images' tokens in order.
    pub fn features(&self) -> &DevBuf {
        &self.s.feats
    }

    /// Validate a batch and upload its inputs (the patches, the per-row tables, the image offsets); synchronises `st` first, because the
    /// uploads are synchronous and must not overtake work still queued on the scratch. Refused (`CudaError(1)`, nothing uploaded) when the
    /// batch exceeds the scratch or an image's patches do not match its grid. [`Self::run`] then queues the tower's launches.
    pub fn stage(&mut self, images: &[TowerImage<'_>], st: &Stream) -> Result<Staged, CudaError> {
        let rows: usize = images.iter().map(TowerImage::tower_rows).sum();
        let tokens: usize = images.iter().map(TowerImage::tokens).sum();
        if images.is_empty()
            || rows > self.max_rows
            || images.iter().any(|im| im.tokens() == 0 || im.patches.len() != MERGE * MERGE * im.tokens() * PATCH_K)
        {
            return Err(super::INVALID);
        }
        let plan = BatchPlan::new(&images.iter().map(|im| (im.rows, im.cols)).collect::<Vec<_>>());
        let patches = MERGE * MERGE * tokens;
        let mut padded = vec![0u16; patches * PATCH_K_PAD];
        let mut at = 0;
        for im in images {
            for src in im.patches.chunks_exact(PATCH_K) {
                padded[at * PATCH_K_PAD..at * PATCH_K_PAD + PATCH_K].copy_from_slice(src);
                at += 1;
            }
        }
        // the copies are stream-ordered (never the legacy default stream, whose synchronisation with every blocking stream would stall a
        // decode window running beside an encode): the stage waits for the previous batch's work, then queues this batch's inputs on `st`
        self.hs.sync(st)?;
        let s = &mut self.s;
        self.hs.upload(&mut s.patches, &padded, st)?;
        self.hs.upload(&mut s.meta, &plan.meta, st)?;
        self.hs.upload(&mut s.prow, &plan.prow, st)?;
        self.hs.upload(&mut s.cu, &plan.cu, st)?;
        Ok(Staged {
            rows,
            tokens,
            image_tokens: images.iter().map(TowerImage::tokens).collect(),
            cu: plan.cu,
            max_len: plan.max_len,
        })
    }

    /// Encode `images` (asynchronous on `st`); returns the total tokens, whose rows are [`Self::features`]. [`Self::stage`] then
    /// [`Self::run`].
    pub fn encode(&mut self, images: &[TowerImage<'_>], st: &Stream) -> Result<usize, CudaError> {
        let staged = self.stage(images, st)?;
        self.run(&staged, st)?;
        Ok(staged.tokens)
    }

    /// The tower's launches over a staged batch: only kernel launches on `st`, no host synchronisation and no allocation, so a graph can
    /// capture them and replay them over the same staged inputs (the replay gives the eager launches' bits).
    pub fn run(&mut self, staged: &Staged, st: &Stream) -> Result<(), CudaError> {
        let (rows, patches) = (staged.rows, MERGE * MERGE * staged.tokens);
        if rows > self.max_rows {
            return Err(super::INVALID);
        }
        let s = &mut self.s;
        let w = WIDTH;
        let out_hidden = self.out_hidden;
        let rv = |b: &DevBuf, row: usize, width: usize, elem: usize, n: usize| b.subview(row * width * elem, n * width * elem);
        // patch embeddings (into `attn`, free until the first attention; always a bf16 matrix: K = 1,200 is not an EXL3 width), then the
        // embedding, ln_pre and layer 0's ln_1
        linear(&s.patches, PATCH_K_PAD, &self.patch_w, &mut s.attn, w, patches, PATCH_K_PAD, w, LinOut::Bf16, st)?;
        let ln0 = self.layers.first().map(|l| &l.ln1).unwrap_or(&self.ln_pre);
        unsafe {
            check(ffi::gb_inkling2_vis_embed(
                s.attn.ptr(),
                s.meta.ptr(),
                s.prow.ptr(),
                self.pos_grid.ptr(),
                self.cls.ptr(),
                self.cls_pos.ptr(),
                self.ln_pre.0.ptr(),
                self.ln_pre.1.ptr(),
                ln0.0.ptr(),
                ln0.1.ptr(),
                s.hidden.ptr(),
                s.normed.ptr(),
                rows as i32,
                LN_EPS,
                st.raw(),
            ))?;
        }
        // the fp32 scratch holds `acc_floats` values: a projection of width n runs over `acc_floats / n` rows at a time
        let acc_floats = self.acc_floats;
        let chunk = |n: usize| (acc_floats / n).max(1);
        for (i, l) in self.layers.iter().enumerate() {
            let c = chunk(3 * w);
            for r0 in (0..rows).step_by(c) {
                let n = c.min(rows - r0);
                let x = rv(&s.normed, r0, w, 2, n);
                match &l.qkv {
                    Qkv::Fused(wqkv) => {
                        linear(&x, w, wqkv, &mut s.acc, 3 * w, n, w, 3 * w, LinOut::F32, st)?;
                        qkv_post(&s.acc, l.bqkv.as_ref(), &s.meta, &self.inv_freq, &mut s.qkv, r0, n, st)?;
                    }
                    Qkv::Split(parts) => {
                        // three [n, 1024] fp32 projections one after another in `acc`
                        let bytes = n * w * 4;
                        for (j, part) in parts.iter().enumerate() {
                            let mut y = s.acc.subview(j * bytes, bytes);
                            exl3_project(part, &x, &mut y, n, Exl3Out::F32, &mut s.ws, st)?;
                        }
                        let (q, k, v) = (s.acc.subview(0, bytes), s.acc.subview(bytes, bytes), s.acc.subview(2 * bytes, bytes));
                        qkv_post3(&q, &k, &v, w, l.bqkv.as_ref(), &s.meta, &self.inv_freq, &mut s.qkv, r0, n, st)?;
                    }
                }
            }
            unsafe {
                check(ffi::gb_inkling2_vis_attention(
                    s.qkv.ptr(),
                    s.cu.ptr(),
                    s.attn.ptr(),
                    staged.image_tokens.len() as i32,
                    staged.max_len as i32,
                    0.125,
                    st.raw(),
                ))?;
            }
            let c = chunk(w);
            for r0 in (0..rows).step_by(c) {
                let n = c.min(rows - r0);
                project(&l.wo, &rv(&s.attn, r0, w, 2, n), w, &mut s.acc, w, n, w, w, LinOut::F32, &mut s.ws, st)?;
                resid(s, l.bo.as_ref(), &l.ls1, Some(&l.ln2), r0, n, st)?;
            }
            let c = chunk(MLP);
            for r0 in (0..rows).step_by(c) {
                let n = c.min(rows - r0);
                project(&l.wfc, &rv(&s.normed, r0, w, 2, n), w, &mut s.acc, MLP, n, w, MLP, LinOut::F32, &mut s.ws, st)?;
                bias_gelu(&s.acc, l.bfc.as_ref(), &s.mlp, r0, n, MLP, st)?;
            }
            let next = self.layers.get(i + 1).map(|n| &n.ln1);
            let c = chunk(w);
            for r0 in (0..rows).step_by(c) {
                let n = c.min(rows - r0);
                project(&l.wproj, &rv(&s.mlp, r0, MLP, 2, n), MLP, &mut s.acc, w, n, MLP, w, LinOut::F32, &mut s.ws, st)?;
                resid(s, l.bproj.as_ref(), &l.ls2, next, r0, n, st)?;
            }
        }
        // the projector, image by image: its patch rows (after the CLS row) are [tokens, 4096] as they lie
        let c = chunk(PROJ_HIDDEN);
        let mut tok0 = 0;
        for (&tokens, &row0) in staged.image_tokens.iter().zip(&staged.cu) {
            let x = rv(&s.hidden, row0 as usize + 1, w, 2, MERGE * MERGE * tokens);
            for t0 in (0..tokens).step_by(c) {
                let n = c.min(tokens - t0);
                let xin = rv(&x, t0 * MERGE * MERGE, w, 2, n * MERGE * MERGE);
                project(
                    &self.proj_in,
                    &xin,
                    MERGED,
                    &mut s.acc,
                    PROJ_HIDDEN,
                    n,
                    MERGED,
                    PROJ_HIDDEN,
                    LinOut::F32,
                    &mut s.ws,
                    st,
                )?;
                bias_gelu(&s.acc, None, &s.mlp, t0, n, PROJ_HIDDEN, st)?;
            }
            let mut out = rv(&s.feats, tok0, out_hidden, 2, tokens);
            project(
                &self.proj_out,
                &s.mlp,
                PROJ_HIDDEN,
                &mut out,
                out_hidden,
                tokens,
                PROJ_HIDDEN,
                out_hidden,
                LinOut::Bf16,
                &mut s.ws,
                st,
            )?;
            tok0 += tokens;
        }
        Ok(())
    }

    /// [`Self::encode`] and the feature rows on the host (bf16 bits `[tokens, out_hidden]`); synchronises `st`.
    pub fn encode_host(&mut self, images: &[TowerImage<'_>], st: &Stream) -> Result<Vec<u16>, CudaError> {
        let tokens = self.encode(images, st)?;
        // the device finishes first: a pageable `cudaMemcpyAsync` returns only when its copy has completed, and a thread parked inside the
        // call for the whole tower run holds up the other threads' calls (a decode window stalled for the encode's length)
        st.sync()?;
        let mut out = vec![0u16; tokens * self.out_hidden];
        // stream-ordered like the uploads: a legacy `cudaMemcpy` would wait for every blocking stream (the engine's) and hold them
        let bytes = out.len() * 2;
        assert!(bytes <= self.s.feats.bytes(), "the feature rows fit the scratch");
        // SAFETY: `out` is `bytes` writable bytes (pageable: the call returns once the copy has completed) and `feats` holds them on the device
        unsafe { st.memcpy_d2h_async(out.as_mut_ptr() as *mut u8, self.s.feats.ptr(), bytes)? };
        st.sync()?;
        Ok(out)
    }
}

/// `hidden[r0 .. r0 + n] = bf16(hidden + bf16(bf16(acc + bias) * gamma))`, then `normed = LN(hidden)` when `ln` is given (`bias` `None`:
/// the projection's epilogue added it).
fn resid(
    s: &Scratch,
    bias: Option<&DevBuf>,
    gamma: &DevBuf,
    ln: Option<&(DevBuf, DevBuf)>,
    r0: usize,
    n: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    let null = core::ptr::null();
    unsafe {
        check(ffi::gb_inkling2_vis_resid(
            s.acc.ptr(),
            bias.map_or(null, |b| b.ptr() as *const _),
            gamma.ptr(),
            s.hidden.ptr(),
            ln.map_or(null, |l| l.0.ptr() as *const _),
            ln.map_or(null, |l| l.1.ptr() as *const _),
            s.normed.ptr(),
            r0 as i32,
            n as i32,
            LN_EPS,
            st.raw(),
        ))
    }
}

/// `out[r0 .. r0 + n] = bf16(gelu_erf(bf16(acc + bias)))`, rows of `width`.
fn bias_gelu(
    acc: &DevBuf,
    bias: Option<&DevBuf>,
    out: &DevBuf,
    r0: usize,
    n: usize,
    width: usize,
    st: &Stream,
) -> Result<(), CudaError> {
    unsafe {
        check(ffi::gb_inkling2_vis_bias_gelu(
            acc.ptr(),
            bias.map_or(core::ptr::null(), |b| b.ptr() as *const _),
            out.ptr_at(r0 * width * 2),
            n as i32,
            width as i32,
            st.raw(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_rope_frequencies_are_v_s_constants() {
        let f = inv_freq();
        assert_eq!(f[0], 1.0);
        assert_eq!(f[1], 10_000f64.powf(-4.0 / 64.0) as f32);
        assert!((f[15] as f64 - 10_000f64.powf(-60.0 / 64.0)).abs() < 1e-9);
    }

    #[test]
    fn a_batch_plan_is_cls_then_patches_in_merge_order() {
        let p = BatchPlan::new(&[(1, 2), (2, 1)]);
        assert_eq!(p.cu, vec![0, 9, 18]);
        assert_eq!(p.max_len, 9);
        // image 0: 1 x 2 tokens = 2 x 4 native patches; token 1's patches are (0, 2), (0, 3), (1, 2), (1, 3)
        assert_eq!(p.meta[0], [-1, -1, 2, 4]);
        assert_eq!(&p.meta[5..9], &[[0, 2, 2, 4], [0, 3, 2, 4], [1, 2, 2, 4], [1, 3, 2, 4]]);
        assert_eq!(&p.prow[..9], &[0, 0, 1, 2, 3, 4, 5, 6, 7]);
        // image 1 continues the patch rows after image 0's eight
        assert_eq!(p.meta[9], [-1, -1, 4, 2]);
        assert_eq!(&p.meta[14..18], &[[2, 0, 4, 2], [2, 1, 4, 2], [3, 0, 4, 2], [3, 1, 4, 2]]);
        assert_eq!(p.prow[10], 8);
    }
}
