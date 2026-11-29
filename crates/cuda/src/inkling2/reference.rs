//! Float64 CPU references of the Inkling 2 ops, transcribed from the lab's oracle (the Python reference oracle, the numerics notes): every op in
//! float64 from the stored values, rounded only at the spec's storage points (`bf16` through fp32, `f32`). The GPU kernels are checked
//! against these by tolerance (their fp32 summation orders differ), and these against oracle fixtures to float64 noise.

/// `bf16(fp32(x))` as the oracle rounds (both round to nearest even).
pub fn bf16(x: f64) -> f64 {
    crate::num::round_bf16(x as f32) as f64
}

/// `fp32(x)`.
pub fn f32r(x: f64) -> f64 {
    x as f32 as f64
}

pub fn sigmoid(x: f64) -> f64 {
    let e = (-x.abs()).exp();
    if x >= 0.0 {
        1.0 / (1.0 + e)
    } else {
        e / (1.0 + e)
    }
}

pub fn softcap(x: f64, cap: f64) -> f64 {
    cap * (x / cap).tanh()
}

/// `y [m, n] = x [m, k] @ w [n, k]^T` in float64 (no rounding: the caller rounds at the storage point).
pub fn linear(x: &[f64], w: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut y = vec![0.0; m * n];
    for r in 0..m {
        let xr = &x[r * k..(r + 1) * k];
        for c in 0..n {
            let wr = &w[c * k..(c + 1) * k];
            y[r * n + c] = xr.iter().zip(wr).map(|(a, b)| a * b).sum();
        }
    }
    y
}

/// The router on fp32 logits `[rows, e]` (§3.13): `(picks [rows, k] in selection order, weights [rows, k] fp32, margin [rows] = k-th minus
/// (k+1)-th selection score)`. Selection in float64 by `sigmoid(logit) + bias`, ties to the lower expert index.
pub fn route(logits: &[f64], bias: &[f64], rows: usize, e: usize, k: usize, scale: f64) -> (Vec<usize>, Vec<f64>, Vec<f64>) {
    let (mut idx, mut w, mut margin) = (Vec::new(), Vec::new(), Vec::new());
    for r in 0..rows {
        let score: Vec<f64> = (0..e).map(|j| sigmoid(logits[r * e + j])).collect();
        let sel: Vec<f64> = (0..e).map(|j| score[j] + bias[j]).collect();
        let mut order: Vec<usize> = (0..e).collect();
        order.sort_by(|&a, &b| sel[b].partial_cmp(&sel[a]).unwrap_or(std::cmp::Ordering::Equal)); // stable: ties keep index order
        let sum: f64 = order[..k].iter().map(|&j| score[j]).sum();
        for &j in &order[..k] {
            idx.push(j);
            w.push(f32r(score[j] / (sum + 1e-20) * scale));
        }
        margin.push(if e > k { sel[order[k - 1]] - sel[order[k]] } else { f64::INFINITY });
    }
    (idx, w, margin)
}

/// The AttnRes mix (§3.3) of one row before any norm: `sources` `[n][h]` (the last already `P + a` in fp32 when an addend applies), `q`
/// `[nq][h]` pre-scaled fp32 values; returns `[nq][h]` in float64, unrounded (round to fp32 at the consumer: [`f32r`]).
pub fn mix_raw_row(sources: &[&[f64]], q: &[&[f64]]) -> Vec<Vec<f64>> {
    let h = sources[0].len();
    let rho: Vec<f64> = sources.iter().map(|x| 1.0 / (x.iter().map(|v| v * v).sum::<f64>() / h as f64 + 1e-6).sqrt()).collect();
    q.iter()
        .map(|qv| {
            let l: Vec<f64> =
                sources.iter().zip(&rho).map(|(x, r)| x.iter().zip(qv.iter()).map(|(a, b)| a * b).sum::<f64>() * r).collect();
            let mx = l.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let ex: Vec<f64> = l.iter().map(|v| (v - mx).exp()).collect();
            let den: f64 = ex.iter().sum();
            let mut m = vec![0.0; h];
            for ((x, r), e) in sources.iter().zip(&rho).zip(&ex) {
                let c = e / den * r;
                for (mj, xj) in m.iter_mut().zip(x.iter()) {
                    *mj += c * xj;
                }
            }
            m
        })
        .collect()
}

/// The AttnRes mix + RMSNorm (§3.2) of one row: `sources` `[n][h]` (the last already `P + a` in fp32 when an addend applies), `q`
/// `[nq][h]` pre-scaled fp32 values, `gammas` `[nq][h]`; returns `[nq][h]` bf16 values.
pub fn mix_row(sources: &[&[f64]], q: &[&[f64]], gammas: &[&[f64]], eps: f64) -> Vec<Vec<f64>> {
    let h = sources[0].len();
    mix_raw_row(sources, q)
        .into_iter()
        .zip(gammas)
        .map(|(m, g)| {
            let rr = 1.0 / (m.iter().map(|v| v * v).sum::<f64>() / h as f64 + eps).sqrt();
            m.iter().zip(g.iter()).map(|(v, gv)| bf16(v * rr * gv)).collect()
        })
        .collect()
}

/// The plain (weightless) RMSNorm factor form `x * rsqrt(mean(x^2) + eps)` of one row.
pub fn rms_plain(x: &[f64], eps: f64) -> Vec<f64> {
    let r = 1.0 / (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64 + eps).sqrt();
    x.iter().map(|v| v * r).collect()
}

/// The stages of one loop controller on one row (§3.4, the oracle's `Inkling2LoopRef.blend`): `dest`, `msg` fp32 values `[h]`, `down`
/// `[rank, 2h]`, `gain` and `forget` `[h, rank]` the stored bf16 values. Returns `(pair bf16 [2h], hdn bf16 [rank], gain fp32 [h],
/// forget fp32 [h], blend fp32 [h])`.
pub fn controller_row(
    dest: &[f64],
    msg: &[f64],
    down: &[f64],
    gain: &[f64],
    forget: &[f64],
    rank: usize,
    eps: f64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let h = dest.len();
    let (d, m): (Vec<f64>, Vec<f64>) = (dest.iter().map(|&v| f32r(v)).collect(), msg.iter().map(|&v| f32r(v)).collect());
    let pair: Vec<f64> = rms_plain(&d, eps).into_iter().chain(rms_plain(&m, eps)).map(bf16).collect();
    let hdn: Vec<f64> =
        (0..rank).map(|j| bf16(pair.iter().zip(&down[j * 2 * h..(j + 1) * 2 * h]).map(|(a, b)| a * b).sum())).collect();
    let proj = |w: &[f64]| -> Vec<f64> {
        (0..h).map(|c| f32r(hdn.iter().zip(&w[c * rank..(c + 1) * rank]).map(|(a, b)| a * b).sum())).collect()
    };
    let (g, f) = (proj(gain), proj(forget));
    let blend: Vec<f64> = (0..h).map(|c| f32r((1.0 - f32r(f[c].tanh())) * d[c] + f32r(g[c].tanh()) * m[c])).collect();
    (pair, hdn, g, f, blend)
}

/// The RMSNorm that consumes a mix or a blend (§3.2): `bf16(x * rsqrt(mean(x^2) + eps) * gamma)` of fp32 values.
pub fn rmsnorm_w(x: &[f64], gamma: &[f64], eps: f64) -> Vec<f64> {
    let r = 1.0 / (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64 + eps).sqrt();
    x.iter().zip(gamma).map(|(v, g)| bf16(v * r * g)).collect()
}

/// The static conv (§3.4) of `t` rows of one window: `x` `[t, c]` bf16 values, `w` `[c, 4]` (tap 3 = current), `state` `[3, c]`
/// (oldest first). Returns `(y [t, c] bf16 values, the state after all t rows)`.
pub fn static_conv(x: &[f64], w: &[f64], state: &[f64], t: usize, c: usize) -> (Vec<f64>, Vec<f64>) {
    let full: Vec<f64> = state.iter().chain(x.iter()).cloned().collect();
    let scale = f32r(5f64.powf(-0.5));
    let mut y = vec![0.0; t * c];
    for r in 0..t {
        for ch in 0..c {
            let acc: f64 = (0..4).map(|k| w[ch * 4 + k] * full[(r + k) * c + ch]).sum();
            y[r * c + ch] = bf16((acc + x[r * c + ch]) * scale);
        }
    }
    (y, full[t * c..].to_vec())
}

/// The softcapped expert activation (§3.14, U11): `bf16(softcap(g, 4) * sigmoid(g) * softcap(u, 25))` of fp32 `g`, `u`.
pub fn softcap_act(g: f64, u: f64, gate_cap: f64, up_cap: f64) -> f64 {
    let (g, u) = (f32r(g), f32r(u));
    bf16(softcap(g, gate_cap) * sigmoid(g) * softcap(u, up_cap))
}

/// The unembed tail of one fp32 logit `z` (U6): `fp32(30 * tanh(z / 30))`.
pub fn logit_softcap(z: f64, cap: f64) -> f64 {
    f32r(cap * (f32r(z) / cap).tanh())
}

/// The best `k` of `vals` (global index = position) under the U14 order: value descending, then the lower index, NaN as -inf.
pub fn topk(vals: &[f64], k: usize) -> Vec<(f64, usize)> {
    let mut v: Vec<(f64, usize)> =
        vals.iter().enumerate().map(|(i, &x)| (if x.is_nan() { f64::NEG_INFINITY } else { x }, i)).collect();
    v.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
    v.truncate(k);
    v
}

/// §2: bf16 rank partials summed in rank order in fp32, rounded once to bf16.
pub fn allreduce(partials: &[&[f64]]) -> Vec<f64> {
    let mut acc: Vec<f64> = partials[0].iter().map(|&v| f32r(v)).collect();
    for p in &partials[1..] {
        for (a, b) in acc.iter_mut().zip(p.iter()) {
            *a = f32r(*a + b);
        }
    }
    acc.into_iter().map(bf16).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn route_breaks_ties_to_the_lower_index_and_weights_ignore_the_bias() {
        let logits = [0.5, 0.5, 2.0, 0.5];
        let (idx, w, _) = route(&logits, &[0.0, 0.0, -10.0, 0.0], 1, 4, 2, 8.0);
        assert_eq!(idx, vec![0, 1]);
        assert!((w[0] - 4.0).abs() < 1e-6 && (w[1] - 4.0).abs() < 1e-6);
    }

    #[test]
    fn static_conv_streams_like_a_batch() {
        let (t, c) = (7, 8);
        let x: Vec<f64> = (0..t * c).map(|i| bf16((i as f64 * 0.37).sin())).collect();
        let w: Vec<f64> = (0..c * 4).map(|i| bf16((i as f64 * 0.11).cos())).collect();
        let (y, s) = static_conv(&x, &w, &vec![0.0; 3 * c], t, c);
        let mut st = vec![0.0; 3 * c];
        let mut ys = Vec::new();
        for r in 0..t {
            let (yr, s2) = static_conv(&x[r * c..(r + 1) * c], &w, &st, 1, c);
            ys.extend(yr);
            st = s2;
        }
        assert_eq!(y, ys);
        assert_eq!(s, st);
    }

    #[test]
    fn topk_orders_by_value_then_index_with_nan_last() {
        let v = [1.0, f64::NAN, 3.0, 3.0, f64::NEG_INFINITY];
        assert_eq!(topk(&v, 3).iter().map(|p| p.1).collect::<Vec<_>>(), vec![2, 3, 0]);
    }
}
