//! CPU reference of [`crate::inkling2_attn`] (one attention layer of the Small's tensor-parallel rank, or of the Mini: the [`Shape`] of
//! [`RefWeights`] says which).
//!
//! * The prologue in fp32 with the kernel's exact operation order ([`prologue_row`], [`bias_table`]): the short convolution (fused
//!   multiply-adds in tap order), the l2 clips and the value norm over a warp's butterfly sum, the log scaling, the relative-bias table
//!   and the int8 page bytes. The device's prologue equals it bit for bit (`tests/inkling2_attn.rs`). The order of every sum is a
//!   function of the element alone, so it is the same at 12 / 2 and at 24 / 8 heads.
//! * The attention in f64 ([`attend_f64`]): the exact softmax over the visible keys with the stored bf16 bias, the value sum, the
//!   sink and the gate, unrounded: the limit the kernel's fixed-split online softmax (bf16 P, fp32 sums) approximates, as the lab's
//!   oracle does (the numerics notes U5). The kernel is checked against it by tolerance.
//! * [`RefSlot`]: one sequence through these, position by position (raw conv inputs and stored K/V by absolute position).
//!
//! `int8 = false` keeps global layers' K/V as bf16 (the oracle's cache) instead of the int8 pages, for comparing with the oracle.

use crate::inkling2_attn::{LayerKind, Shape, D_REL, HEAD_DIM, N_KV_HEADS, N_Q_HEADS, REL_EXTENT, WINDOW};
use crate::nemotron_attn::kv8;
use crate::num::{bf16_to_f32, f32_to_bf16};

pub const QK_CLIP: f32 = 22.627_417;
pub const REL_CLIP: f32 = 8.0;
pub const EPS: f32 = 1e-6;
pub const CONV5: f32 = 0.447_213_6; // fp32(5^-1/2)
pub const CONV9: f32 = 1.0 / 3.0; // fp32(9^-1/2)
/// The Small's log-scaling floor and `alpha` (the Mini's are in [`Shape::MINI`]; the config's `log_scaling_n_floor` 8,192).
pub const LOG_FLOOR: f64 = 128_000.0;
pub const LOG_ALPHA: f64 = 0.1;

fn bf(b: u16) -> f32 {
    bf16_to_f32(b)
}

fn rbf(x: f32) -> f32 {
    bf16_to_f32(f32_to_bf16(x))
}

/// One layer's weights (bf16 bits), laid out as on the device ([`crate::inkling2_attn::LayerWeights`]): `q_scale` `[nq][128]`,
/// `r_scale` `[nq][16]`, `rel_proj` `[16][1024]`, the conv weights local `[kv_dim][4]`, global `[4][kv_dim]`.
#[derive(Clone, Debug)]
pub struct RefWeights {
    pub shape: Shape,
    pub kind: LayerKind,
    pub q_scale: Vec<u16>,
    pub r_scale: Vec<u16>,
    pub rel_proj: Vec<u16>,
    pub k_conv: Vec<u16>,
    pub v_conv: Vec<u16>,
}

/// One row's projection outputs (bf16 bits): q `[nq x 128]`, r `[nq x 16]`, gate `[nq x 128]`, sink `[nq]`, k and v raw `[nkv x 128]`,
/// and on global layers the dynamic taps `[nkv x 4]` of K and of V.
#[derive(Clone, Debug, Default)]
pub struct RowIn {
    pub q: Vec<u16>,
    pub r: Vec<u16>,
    pub gate: Vec<u16>,
    pub sink: Vec<u16>,
    pub k: Vec<u16>,
    pub v: Vec<u16>,
    pub dyn_k: Vec<u16>,
    pub dyn_v: Vec<u16>,
}

/// The prologue's results for one row.
#[derive(Clone, Debug, PartialEq)]
pub struct RowOut {
    /// q after the clip (and the log scaling on global layers), `[nq][128]`.
    pub q_hat: Vec<u16>,
    /// r likewise, `[nq][16]`, as fp32 values of bf16.
    pub r_hat: Vec<f32>,
    /// k and v after the conv, clip and norm: `[K heads, V heads]` x 128.
    pub kv_hat: Vec<u16>,
    /// The raw conv inputs: `[K | V]`.
    pub rec: Vec<u16>,
    /// Global layers: the int8 bytes `[K heads]` and `[V heads]` (128 each) and the exponents `[K heads, V heads]` (`2 nkv`).
    pub page: Option<(Vec<u8>, Vec<u8>, Vec<i8>)>,
}

/// The sum over 32 lanes in the kernel's butterfly order (each lane's partial, then xor 16, 8, 4, 2, 1).
pub fn warp_sum(parts: &[f32; 32]) -> f32 {
    let mut v = *parts;
    for o in [16, 8, 4, 2, 1] {
        let old = v;
        for l in 0..32 {
            v[l] = old[l] + old[l ^ o];
        }
    }
    v[0]
}

/// The sum of squares of 128 values as the kernel forms it: lane `l` sums its 4 values `4 l .. 4 l + 3` in order, then the butterfly.
fn sumsq128(x: &[f32]) -> f32 {
    let mut parts = [0f32; 32];
    for (l, p) in parts.iter_mut().enumerate() {
        let mut s = 0f32;
        for &v in &x[4 * l..4 * l + 4] {
            s += v * v;
        }
        *p = s;
    }
    warp_sum(&parts)
}

fn clip_factor(ss: f32, c: f32) -> f32 {
    (c / (ss.sqrt() + EPS)).min(1.0)
}

/// The log scaling of the Small's global layers, an fp32 value: `1 + 0.1 ln(max((p + 1) / 128000, 1))` evaluated in f64.
pub fn tau(pos: usize) -> f32 {
    tau_for(&Shape::SMALL, pos)
}

/// The log scaling at `shape`'s floor and alpha (the port spec 3.7): `1 + alpha ln(max((p + 1) / n_floor, 1))` in f64, rounded to fp32.
pub fn tau_for(shape: &Shape, pos: usize) -> f32 {
    (1.0 + shape.log_alpha * ((pos as f64 + 1.0) / shape.log_floor).max(1.0).ln()) as f32
}

/// The prologue of one row at position `pos`. `hist[i]` is the raw conv input row (`[K | V]`) at position `pos - 3 + i` (zeros before
/// the sequence).
pub fn prologue_row(w: &RefWeights, row: &RowIn, hist: [&[u16]; 3], pos: usize) -> RowOut {
    let sh = w.shape;
    let (nq, nkv, kd) = (sh.nq, sh.nkv, sh.kv_dim());
    let glb = w.kind == LayerKind::Global;
    let t = if glb { tau_for(&sh, pos) } else { 1.0 };
    let mut q_hat = vec![0u16; sh.q_row()];
    for h in 0..nq {
        let x: Vec<f32> = (0..HEAD_DIM).map(|d| bf(row.q[h * HEAD_DIM + d]) * bf(w.q_scale[h * HEAD_DIM + d])).collect();
        let f = clip_factor(sumsq128(&x), QK_CLIP);
        for d in 0..HEAD_DIM {
            let mut v = rbf(x[d] * f);
            if glb {
                v = rbf(v * t);
            }
            q_hat[h * HEAD_DIM + d] = f32_to_bf16(v);
        }
    }
    let mut r_hat = vec![0f32; nq * D_REL];
    for h in 0..nq {
        let x: Vec<f32> = (0..D_REL).map(|j| bf(row.r[h * D_REL + j]) * bf(w.r_scale[h * D_REL + j])).collect();
        let mut ss = 0f32;
        for &v in &x {
            ss += v * v;
        }
        let f = clip_factor(ss, REL_CLIP);
        for j in 0..D_REL {
            let mut v = rbf(x[j] * f);
            if glb {
                v = rbf(v * t);
            }
            r_hat[h * D_REL + j] = v;
        }
    }
    let mut rec = vec![0u16; sh.kv_row()];
    rec[..kd].copy_from_slice(&row.k);
    rec[kd..].copy_from_slice(&row.v);
    let mut kv_hat = vec![0u16; sh.kv_row()];
    let mut bytes = [vec![0u8; kd], vec![0u8; kd]];
    let mut exps = vec![0i8; 2 * nkv];
    for (w4, exp) in exps.iter_mut().enumerate() {
        let is_v = w4 >= nkv;
        let head = w4 % nkv;
        let base = if is_v { kd } else { 0 };
        let wt = if is_v { &w.v_conv } else { &w.k_conv };
        let hx = |back: usize, ch: usize| -> f32 {
            // the raw input `back` positions before this row
            if back == 0 {
                bf(rec[ch])
            } else {
                bf(hist[3 - back][ch])
            }
        };
        let y: Vec<f32> = (0..HEAD_DIM)
            .map(|d| {
                let c = head * HEAD_DIM + d;
                let ch = base + c;
                let xt = hx(0, ch);
                let mut acc = 0f32;
                if glb {
                    let dy = if is_v { &row.dyn_v } else { &row.dyn_k };
                    for l in 0..4 {
                        let tap = bf(wt[l * kd + c]) + bf(dy[head * 4 + l]);
                        acc = tap.mul_add(hx(l, ch), acc);
                    }
                    rbf((acc + xt) * CONV9)
                } else {
                    for k in 0..4 {
                        acc = bf(wt[c * 4 + k]).mul_add(hx(3 - k, ch), acc);
                    }
                    rbf((acc + xt) * CONV5)
                }
            })
            .collect();
        let ss = sumsq128(&y);
        let f = if is_v { 1.0 / (ss * (1.0 / HEAD_DIM as f32) + EPS).sqrt() } else { clip_factor(ss, QK_CLIP) };
        let o: Vec<f32> = y.iter().map(|&v| rbf(v * f)).collect();
        for d in 0..HEAD_DIM {
            kv_hat[base + head * HEAD_DIM + d] = f32_to_bf16(o[d]);
        }
        if glb {
            let (e, b) = kv8::quantise_row_i8(&o);
            bytes[is_v as usize][head * HEAD_DIM..(head + 1) * HEAD_DIM].copy_from_slice(&b);
            *exp = e;
        }
    }
    let [kb, vb] = bytes;
    RowOut { q_hat, r_hat, kv_hat, rec, page: glb.then_some((kb, vb, exps)) }
}

/// The row's relative-bias table by distance, `[nq][1024]` bf16 (`nq` = `r_hat.len() / 16`): entry `d` is
/// `bf16(sum over j in order of r_hat[h][j] rel_proj[j][d])` by fused multiply-adds.
pub fn bias_table(r_hat: &[f32], rel_proj: &[u16]) -> Vec<u16> {
    let nq = r_hat.len() / D_REL;
    let mut t = vec![0u16; nq * REL_EXTENT];
    for h in 0..nq {
        for d in 0..REL_EXTENT {
            let mut acc = 0f32;
            for j in 0..D_REL {
                acc = r_hat[h * D_REL + j].mul_add(bf(rel_proj[j * REL_EXTENT + d]), acc);
            }
            t[h * REL_EXTENT + d] = f32_to_bf16(acc);
        }
    }
    t
}

/// The table as the device stores it for a row at position `pos`, by key: entry `j` is the entry of distance `(pos - j) mod 1024`
/// (the bias of the one key in `[pos - 1023, pos]` congruent to `j`).
pub fn bias_table_by_key(by_distance: &[u16], pos: usize) -> Vec<u16> {
    let nq = by_distance.len() / REL_EXTENT;
    let mut t = vec![0u16; nq * REL_EXTENT];
    for h in 0..nq {
        for j in 0..REL_EXTENT {
            let d = (pos + REL_EXTENT - j % REL_EXTENT) % REL_EXTENT;
            t[h * REL_EXTENT + j] = by_distance[h * REL_EXTENT + d];
        }
    }
    t
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// The attention of one row at position `pos` in f64: query heads `[nq][128]` (bf16 bits), its bias table, gate and sink, and the
/// slot's keys and values by position (`key(s)` gives `(k [kv_dim], v [kv_dim])` as fp32 values, KV heads concatenated) for the visible
/// positions `lo..=pos`. `nq` is `sink.len()`, the KV heads `key(pos).0.len() / 128`. Returns `o . sigmoid(gate) . sigmoid(lse - sink)`
/// `[nq][128]`, unrounded.
pub fn attend_f64<'k>(
    kind: LayerKind,
    q_hat: &[u16],
    bias: &[u16],
    gate: &[u16],
    sink: &[u16],
    pos: usize,
    key: impl Fn(usize) -> (&'k [f32], &'k [f32]),
) -> Vec<f64> {
    let lo = match kind {
        LayerKind::Local => pos.saturating_sub(WINDOW - 1),
        LayerKind::Global => 0,
    };
    let nq = sink.len();
    let nkv = key(pos).0.len() / HEAD_DIM;
    let grp = nq / nkv;
    let scale = (HEAD_DIM as f64).powf(-0.5);
    let mut out = vec![0f64; nq * HEAD_DIM];
    let n = pos + 1 - lo;
    let mut s = vec![0f64; n];
    for h in 0..nq {
        let g = h / grp;
        let q: Vec<f64> = (0..HEAD_DIM).map(|d| bf(q_hat[h * HEAD_DIM + d]) as f64).collect();
        for (i, si) in s.iter_mut().enumerate() {
            let sp = lo + i;
            let (k, _) = key(sp);
            let dot: f64 = (0..HEAD_DIM).map(|d| q[d] * k[g * HEAD_DIM + d] as f64).sum();
            let dl = pos - sp;
            let b = if dl < REL_EXTENT { bf(bias[h * REL_EXTENT + dl]) as f64 } else { 0.0 };
            *si = dot * scale + b;
        }
        let m = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let mut l = 0f64;
        let mut o = vec![0f64; HEAD_DIM];
        for (i, &si) in s.iter().enumerate() {
            let p = (si - m).exp();
            l += p;
            let (_, v) = key(lo + i);
            for d in 0..HEAD_DIM {
                o[d] += p * v[g * HEAD_DIM + d] as f64;
            }
        }
        let lse = m + l.ln();
        let ss = sigmoid(lse - bf(sink[h]) as f64);
        for d in 0..HEAD_DIM {
            out[h * HEAD_DIM + d] = o[d] / l * sigmoid(bf(gate[h * HEAD_DIM + d]) as f64) * ss;
        }
    }
    out
}

/// One sequence of one layer through the reference: the raw conv inputs and the stored K/V by absolute position.
#[derive(Clone, Debug)]
pub struct RefSlot {
    pub shape: Shape,
    pub kind: LayerKind,
    /// Global layers: store K/V as the int8 pages hold them (dequantised), else as bf16.
    pub int8: bool,
    raw: Vec<Vec<u16>>,
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
}

impl RefSlot {
    /// A Small slot.
    pub fn new(kind: LayerKind, int8: bool) -> Self {
        Self::for_shape(Shape::SMALL, kind, int8)
    }

    pub fn for_shape(shape: Shape, kind: LayerKind, int8: bool) -> Self {
        RefSlot { shape, kind, int8, raw: Vec::new(), k: Vec::new(), v: Vec::new() }
    }

    /// Positions held.
    pub fn len(&self) -> usize {
        self.raw.len()
    }

    pub fn is_empty(&self) -> bool {
        self.raw.is_empty()
    }

    /// Drops every position from `pos` on (rejected rows).
    pub fn truncate(&mut self, pos: usize) {
        self.raw.truncate(pos);
        self.k.truncate(pos);
        self.v.truncate(pos);
    }

    /// The raw conv input rows before position `pos` (zeros before the sequence): the `hist` of [`prologue_row`].
    pub fn hist(&self, pos: usize) -> [Vec<u16>; 3] {
        std::array::from_fn(|i| {
            let b = pos as isize - 3 + i as isize;
            if b < 0 {
                vec![0u16; self.shape.kv_row()]
            } else {
                self.raw[b as usize].clone()
            }
        })
    }

    /// Runs the prologue of the row at position `pos` (which must be the next one: `pos == len()`) and stores its raw inputs and K/V.
    pub fn push(&mut self, w: &RefWeights, row: &RowIn, pos: usize) -> RowOut {
        assert_eq!(pos, self.raw.len(), "RefSlot rows go in position order");
        assert_eq!(w.shape, self.shape, "RefSlot and weights of different shapes");
        let (kd, nkv) = (self.shape.kv_dim(), self.shape.nkv);
        let h = self.hist(pos);
        let out = prologue_row(w, row, [&h[0], &h[1], &h[2]], pos);
        self.raw.push(out.rec.clone());
        let (k, v) = match (&out.page, self.int8) {
            (Some((kb, vb, e)), true) => (
                (0..kd).map(|c| kv8::value(kb[c], e[c / HEAD_DIM])).collect(),
                (0..kd).map(|c| kv8::value(vb[c], e[nkv + c / HEAD_DIM])).collect(),
            ),
            _ => (out.kv_hat[..kd].iter().map(|&b| bf(b)).collect(), out.kv_hat[kd..].iter().map(|&b| bf(b)).collect()),
        };
        self.k.push(k);
        self.v.push(v);
        out
    }

    /// The attention of a row whose prologue gave `out` (its position's K/V already pushed).
    pub fn attend(&self, w: &RefWeights, out: &RowOut, row: &RowIn, pos: usize) -> Vec<f64> {
        let bias = bias_table(&out.r_hat, &w.rel_proj);
        attend_f64(self.kind, &out.q_hat, &bias, &row.gate, &row.sink, pos, |s| (&self.k[s][..], &self.v[s][..]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constants_are_the_fp32_values_of_the_spec() {
        assert_eq!(QK_CLIP, 512f64.sqrt() as f32);
        assert_eq!(CONV5, 5f64.powf(-0.5) as f32);
        assert_eq!(CONV9, 9f64.powf(-0.5) as f32);
        assert_eq!(tau(127_998), 1.0);
        assert!(tau(127_999) == 1.0 && tau(1_048_575) > 1.2);
    }

    #[test]
    fn the_minis_log_scaling_uses_the_configs_floor() {
        // the port spec 3.7 / A.14: exactly 1 up to position 8,191, 1.0693 at 16,383, 1.2773 at 131,071, 1.4852 at 1,048,575
        let m = Shape::MINI;
        assert_eq!(tau_for(&m, 8_190), 1.0);
        assert_eq!(tau_for(&m, 8_191), 1.0);
        assert!(tau_for(&m, 8_192) > 1.0);
        for (p, want) in [(16_383usize, 1.0693f32), (131_071, 1.2773), (1_048_575, 1.4852)] {
            let got = tau_for(&m, p);
            assert!((got - want).abs() < 5e-5, "tau({p}) = {got}, spec {want}");
        }
        assert_eq!(tau_for(&Shape::SMALL, 127_999), tau(127_999));
    }

    #[test]
    fn warp_sum_is_the_butterfly() {
        let parts: [f32; 32] = std::array::from_fn(|i| (i as f32 + 1.0) * 0.1);
        let s = warp_sum(&parts);
        assert!((s - 52.8).abs() < 1e-4, "{s}");
    }

    #[test]
    fn attention_of_one_key_is_its_value_times_the_gates() {
        // position 0 sees only itself: softmax weight 1, lse = the score; at both shapes (the heads of a group share the key)
        for sh in [Shape::SMALL, Shape::MINI] {
            let kind = LayerKind::Local;
            let q = vec![f32_to_bf16(0.5); sh.q_row()];
            let bias = vec![f32_to_bf16(0.25); sh.nq * REL_EXTENT];
            let gate = vec![0u16; sh.q_row()];
            let sink = vec![0u16; sh.nq];
            let k = vec![1f32; sh.kv_dim()];
            let v: Vec<f32> = (0..sh.kv_dim()).map(|i| i as f32 * 0.01).collect();
            let o = attend_f64(kind, &q, &bias, &gate, &sink, 0, |_| (&k[..], &v[..]));
            let s = 64.0 / 128f64.sqrt() + 0.25;
            // head 5 reads kv head 5 / grp
            let want = v[(5 / sh.grp()) * HEAD_DIM + 5] as f64 * 0.5 * sigmoid(s);
            assert!((o[5 * HEAD_DIM + 5] - want).abs() < 1e-12, "{sh:?}");
        }
        assert_eq!((N_Q_HEADS, N_KV_HEADS), (12, 2));
    }
}
