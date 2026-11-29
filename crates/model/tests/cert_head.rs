// SPDX-License-Identifier: Apache-2.0
//! P4.0, the certified greedy LM head: does a rigorous per-strip bound on the EXL3 unembed exclude enough columns to pay for itself?
//!
//! The head is `exl3_project` + the vocab tail: for an input row `x` (the final mix + norm, bf16 `[2304]`) and the EXL3 6-bit unembed
//! `W_q [2304, 201088]` with its scales `suh [2304]`, `svh [201088]`, the kernel computes
//! `y_c = svh[c] * (R (W_q (R (x * suh)))_c)` for one of the 128-column strips (`R` the orthonormal 128-point Hadamard). Because `R` is
//! orthonormal, Cauchy-Schwarz in the rotated space gives the *rigorous* bound
//!
//! ```text
//! |y_c| <= |svh[c]| * ||W_q[:, c]||_2 * ||x * suh||_2                     (no bound tighter than the vector norms)
//! ```
//!
//! and a strip can be skipped when `max_{c in strip} |y_c| < L*`, the best logit among the columns already examined (the pre-softcap
//! value: the kernel applies `30 tanh(y/30)`, so `L* = 30 atanh(l*/30)` from the stored logit `l*`). The fp32 accumulation adds at most
//! `k u / (1 - k u)` relative error (`k = 2304`, `u = 2^-24`): 1.4e-4, taken as `(1 + 2e-4)` on the bound.
//!
//! This test measures, on a real pack and a real row: every column's norm (one `decode_strip` a strip), the real logits (the engine's
//! dump), and hence the fraction of strips the bound excludes and how tight it is.
//!
//! Env: `REXL3_INKLING2_LOOP_DIR` (the pack), `REXL3_CERT_HEAD_DUMP` (a `prefill*.safetensors` of the engine's dump: `h_final` and
//! `logits`), optional `REXL3_CERT_HEAD_NORMS_OUT` (where the norms are written for later runs).

const H: usize = 2304;
const STRIP: usize = 128;
const CAP: f64 = 30.0;

fn env_path(k: &str) -> Option<std::path::PathBuf> {
    std::env::var_os(k).map(std::path::PathBuf::from)
}

/// (name -> (dtype, shape, byte offset in the data)) of a safetensors file, and the data's start.
fn st_header(path: &std::path::Path) -> (std::collections::BTreeMap<String, (String, Vec<usize>, usize)>, usize) {
    use std::io::Read;
    let mut f = std::fs::File::open(path).unwrap();
    let mut len = [0u8; 8];
    f.read_exact(&mut len).unwrap();
    let n = u64::from_le_bytes(len) as usize;
    let mut buf = vec![0u8; n];
    f.read_exact(&mut buf).unwrap();
    let v: serde_json::Value = serde_json::from_slice(&buf).unwrap();
    let mut out = std::collections::BTreeMap::new();
    for (k, t) in v.as_object().unwrap() {
        if k == "__metadata__" {
            continue;
        }
        let shape: Vec<usize> = t["shape"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
        let off = t["data_offsets"].as_array().unwrap();
        out.insert(
            k.clone(),
            (t["dtype"].as_str().unwrap().to_string(), shape, off[0].as_u64().unwrap() as usize),
        );
    }
    (out, 8 + n)
}

fn read_st(path: &std::path::Path, name: &str) -> (Vec<usize>, Vec<u8>) {
    use std::io::{Read, Seek, SeekFrom};
    let (h, data) = st_header(path);
    let (_, shape, off) = h.get(name).expect("the plane");
    let (dt, bytes) = (&h[name].0, shape.iter().product::<usize>() * if h[name].0 == "BF16" { 2 } else { 4 });
    assert!(dt == "BF16" || dt == "F32", "{name}: {dt}");
    let mut f = std::fs::File::open(path).unwrap();
    f.seek(SeekFrom::Start((data + off) as u64)).unwrap();
    let mut buf = vec![0u8; bytes];
    f.read_exact(&mut buf).unwrap();
    (shape.clone(), buf)
}

#[test]
fn cert_head_bound_on_a_real_row() {
    let (Some(pack), Some(dump)) = (env_path("REXL3_INKLING2_LOOP_DIR"), env_path("REXL3_CERT_HEAD_DUMP")) else {
        eprintln!("REXL3_INKLING2_LOOP_DIR or REXL3_CERT_HEAD_DUMP unset: not run");
        return;
    };
    let (hshape, hbytes) = read_st(&dump, "h_final");
    let (lshape, lbytes) = read_st(&dump, "logits");
    let (rows, valid) = (hshape[0], lshape[1]);
    assert_eq!(hshape[1], H);
    assert_eq!(valid, 200_058);
    eprintln!("dump: {rows} rows, logits [{} x {}]", lshape[0], valid);

    // the unembed group: the pack's only 2,304 x 201,088 EXL3 group
    let ck = gb_exl3::checkpoint::scan(&pack, false).expect("the pack");
    let g = ck
        .groups
        .values()
        .find(|g| g.k == H && g.n % STRIP == 0 && g.n >= 200_058)
        .expect("the unembed");
    let lg = ck.load_group(&g.prefix).expect("the unembed's tensors");
    let bits = lg.group.bits;
    let table = gb_exl3::codebook(lg.group.codebook);
    let strips = lg.group.n / STRIP;
    eprintln!(
        "unembed: {} bits, k {}, n {} ({} strips of {STRIP}), trellis {} i16",
        bits.twice() as f64 / 2.0,
        lg.group.k,
        lg.group.n,
        strips,
        lg.trellis.len()
    );

    // every column's ||W_q[:, c]||_2 (with the scales), strip by strip
    let t0 = std::time::Instant::now();
    let mut norm = vec![0f64; lg.group.n];
    for s in 0..strips {
        let w = gb_exl3::decode_strip(&lg.trellis, lg.kt, lg.nt, bits, &table, &lg.suh, &lg.svh, s);
        for c in 0..STRIP {
            let mut acc = 0f64;
            for i in 0..lg.group.k {
                let v = w[i * STRIP + c];
                acc += v * v;
            }
            norm[s * STRIP + c] = acc.sqrt();
        }
    }
    let t_norms = t0.elapsed().as_secs_f64() * 1e3;
    eprintln!("norms: {strips} strips in {t_norms:.0} ms (one-off at load)");
    if let Some(out) = env_path("REXL3_CERT_HEAD_NORMS_OUT") {
        let bytes: Vec<u8> = norm.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(out, bytes).unwrap();
    }
    let strip_max: Vec<f64> = (0..strips).map(|s| norm[s * STRIP..(s + 1) * STRIP].iter().cloned().fold(0f64, f64::max)).collect();
    // the operator's own scale: the dumped logit of a column against the same column's dot with x, on row 0's argmax
    let x0: Vec<f64> = (0..H)
        .map(|i| {
            let b = u16::from_le_bytes([hbytes[i * 2], hbytes[i * 2 + 1]]);
            gb_cuda::num::bf16_to_f32(b) as f64
        })
        .collect();
    let lg0: Vec<f32> = (0..valid)
        .map(|c| f32::from_le_bytes(lbytes[c * 4..c * 4 + 4].try_into().unwrap()))
        .collect();
    let arg0 = lg0.iter().enumerate().fold((0usize, f32::MIN), |a, (c, &v)| if v > a.1 { (c, v) } else { a }).0;
    let w_arg = gb_exl3::decode_strip(&lg.trellis, lg.kt, lg.nt, bits, &table, &lg.suh, &lg.svh, arg0 / STRIP);
    let dot: f64 = (0..H).map(|i| w_arg[i * STRIP + arg0 % STRIP] * x0[i]).sum();
    eprintln!(
        "operator scale: row 0's argmax column {arg0}: dot {dot:.6}, dumped logit {:.6}, ratio {:.6}",
        lg0[arg0],
        lg0[arg0] as f64 / dot
    );
    // the true max |dot| of a few strips, against the bound, at the operator's scale
    let scale = lg0[arg0] as f64 / dot;
    let mut worst_ratio = 0f64;
    for s in (0..strips).step_by(79) {
        let w = gb_exl3::decode_strip(&lg.trellis, lg.kt, lg.nt, bits, &table, &lg.suh, &lg.svh, s);
        let mut mx = 0f64;
        for c in 0..STRIP {
            let d: f64 = (0..H).map(|i| w[i * STRIP + c] * x0[i]).sum();
            mx = mx.max(d.abs() * scale);
        }
        let bound = strip_max[s] * x0.iter().map(|v| v * v).sum::<f64>().sqrt() * scale * (1.0 + 2e-4);
        worst_ratio = worst_ratio.max(bound / mx);
        if s < 400 {
            eprintln!("strip {s}: bound {bound:.3} vs true max |logit| {mx:.3} (ratio {:.2})", bound / mx);
        }
    }
    eprintln!("the bound is at most {worst_ratio:.2} x the true strip max over the sampled strips");
    let gmin = strip_max.iter().cloned().fold(f64::MAX, f64::min);
    let gmax = strip_max.iter().cloned().fold(0f64, f64::max);
    eprintln!("per-strip max column norm: min {gmin:.4} median {:.4} max {gmax:.4}", {
        let mut v = strip_max.clone();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    });

    let mut ex = 0usize;
    let mut worst = f64::MAX;
    for r in 0..rows {
        let x: Vec<f64> = (0..H)
            .map(|i| {
                let b = u16::from_le_bytes([hbytes[(r * H + i) * 2], hbytes[(r * H + i) * 2 + 1]]);
                gb_cuda::num::bf16_to_f32(b) as f64
            })
            .collect();
        let mut xn = 0f64;
        for i in 0..H {
            let v = x[i] * lg.suh[i];
            xn += v * v;
        }
        let xn = xn.sqrt();
        let lg_row: Vec<f32> = (0..valid)
            .map(|c| f32::from_le_bytes(lbytes[(r * valid + c) * 4..(r * valid + c) * 4 + 4].try_into().unwrap()))
            .collect();
        let (arg, lmax) = lg_row.iter().enumerate().fold((0usize, f64::MIN), |a, (c, &v)| if (v as f64) > a.1 { (c, v as f64) } else { a });
        // the pre-softcap logit the bound must beat (the kernel stores 30 tanh(y / 30))
        let l_star = CAP * (lmax / CAP).atanh();
        let mut kept = 0usize;
        let mut ratios = Vec::with_capacity(strips);
        for s in 0..strips {
            let bound = strip_max[s] * xn * (1.0 + 2e-4);
            ratios.push(bound / l_star);
            if bound < l_star {
                kept += 1;
            }
        }
        ratios.sort_by(|a, b| a.partial_cmp(b).unwrap());
        ex += strips - kept;
        worst = worst.min(ratios[0]);
        eprintln!(
            "row {r}: argmax {arg} logit {lmax:.4} (pre-softcap {l_star:.3}), ||x*suh|| {xn:.3}: bound excludes {} of {strips} strips \
             ({:.1} %), bound/L* min {:.2} median {:.2}",
            strips - kept,
            100.0 * (strips - kept) as f64 / strips as f64,
            ratios[0],
            ratios[ratios.len() / 2]
        );
    }
    eprintln!(
        "spread: {:.1} % of all (row, strip) pairs excludable, tightest bound {worst:.2} x L*",
        100.0 * ex as f64 / (rows * strips) as f64
    );
}

// ---------------------------------------------------------------------------------------------------------------
// The sketch screen (P4.0, part 2): a b-bit approximation of a unit-norm column with a per-128-tile scale, and the *rigorous* per-logit
// error bound |err_c| <= ||w_c - w_hat_c||_2 * ||x||_2, so a column is skippable when |s_hat_c| + ||delta_c|| * ||x|| * (1 + 2e-4) < L*.
// The bytes: the sketch costs b/8 B a weight for every column, the exact read 6/8 B for the survivors.

/// b-bit round-to-nearest of a strip's 128 columns with one scale a strip (`max|w|`), and the sketch's dot with `x`, the residual
/// norms, per column.
fn sketch_strip(w: &[f64], x: &[f64], k: usize, strip: usize, b: i32, scale: f64, dots: &mut [f64], resid: &mut [f64]) {
    let q = (1i64 << (b - 1)) - 1; // symmetric, 2^(b-1)-1 levels each side
    let step = scale / q as f64;
    for c in 0..strip {
        let mut s = 0f64;
        let mut r = 0f64;
        for i in 0..k {
            let v = w[i * strip + c];
            let quant = (v / step).round().clamp(-(q as f64), q as f64) * step;
            let d = v - quant;
            s += quant * x[i];
            r += d * d;
        }
        dots[c] = s;
        resid[c] = r.sqrt();
    }
}

#[test]
fn cert_head_sketch_screen() {
    let (Some(pack), Some(dump)) = (env_path("REXL3_INKLING2_LOOP_DIR"), env_path("REXL3_CERT_HEAD_DUMP")) else {
        eprintln!("REXL3_INKLING2_LOOP_DIR or REXL3_CERT_HEAD_DUMP unset: not run");
        return;
    };
    let rows: usize = std::env::var("REXL3_CERT_HEAD_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(20);
    let (_, hbytes) = read_st(&dump, "h_final");
    let ck = gb_exl3::checkpoint::scan(&pack, false).expect("the pack");
    let g = ck.groups.values().find(|g| g.k == H && g.n % STRIP == 0 && g.n >= 200_058).expect("the unembed");
    let lg = ck.load_group(&g.prefix).expect("the unembed's tensors");
    let (bits, table, strips) = (lg.group.bits, gb_exl3::codebook(lg.group.codebook), lg.group.n / STRIP);
    let k = lg.group.k;
    let mut worst_margin = 0f64;
    let mut margins = Vec::new();
    // (sketch bits, exact columns read, sketch bytes, everything in units of one weight)
    let mut tally = [(4i32, 0u64), (5, 0), (6, 0)];
    let mut cols_seen = 0u64;
    for r in 0..rows {
        let x: Vec<f64> = (0..H)
            .map(|i| {
                let b = u16::from_le_bytes([hbytes[(r * H + i) * 2], hbytes[(r * H + i) * 2 + 1]]);
                gb_cuda::num::bf16_to_f32(b) as f64
            })
            .collect();
        let xn = x.iter().map(|v| v * v).sum::<f64>().sqrt();
        let sketch_row = r < 8; // the sketch pass on the first rows (its inner loop is the whole 201,088 x 2,304 matrix)
        let mut exact = vec![0f64; lg.group.n];
        let mut sk = [vec![0f64; lg.group.n], vec![0f64; lg.group.n], vec![0f64; lg.group.n]];
        let mut res = [vec![0f64; lg.group.n], vec![0f64; lg.group.n], vec![0f64; lg.group.n]];
        for s in 0..strips {
            let w = gb_exl3::decode_strip(&lg.trellis, lg.kt, lg.nt, bits, &table, &lg.suh, &lg.svh, s);
            for c in 0..STRIP {
                let mut d = 0f64;
                for i in 0..k {
                    d += w[i * STRIP + c] * x[i];
                }
                exact[s * STRIP + c] = d;
            }
            if sketch_row {
                let sabs = w.iter().fold(0f64, |a, v| a.max(v.abs()));
                for (j, b) in [4i32, 5, 6].into_iter().enumerate() {
                    sketch_strip(&w, &x, k, STRIP, b, sabs, &mut sk[j][s * STRIP..(s + 1) * STRIP], &mut res[j][s * STRIP..(s + 1) * STRIP]);
                }
            }
        }
        // the row's truth: pre-softcap top-1 and top-2
        let mut top = (0usize, f64::MIN);
        let mut second = f64::MIN;
        for (c, &v) in exact.iter().enumerate() {
            if v > top.1 {
                second = top.1;
                top = (c, v);
            } else if v > second {
                second = v;
            }
        }
        let lstar = top.1;
        let margin = lstar - second;
        margins.push(margin);
        worst_margin = worst_margin.max(margin);
        eprintln!(
            "row {r}: ||x|| {xn:.1}, pre-softcap L* {lstar:.3} (col {}), top-2 {second:.3}, margin {margin:.3}",
            top.0
        );
        if !sketch_row {
            continue;
        }
        for (j, b) in [4i32, 5, 6].into_iter().enumerate() {
            let mut kept = 0u64;
            let mut false_neg = 0u64;
            for c in 0..lg.group.n {
                let bound = sk[j][c].abs() + res[j][c] * xn * (1.0 + 2e-4);
                let skippable = bound < lstar;
                if !skippable {
                    kept += 1;
                } else if c == top.0 {
                    false_neg += 1;
                }
            }
            if r == 0 {
                eprintln!(
                    "  b {}: sketch bytes {:.3} of the exact read, survivors {} of {} ({:.2} %), a total of {:.3}",
                    b,
                    b as f64 / 6.0,
                    kept,
                    lg.group.n,
                    100.0 * kept as f64 / lg.group.n as f64,
                    b as f64 / 6.0 + kept as f64 / lg.group.n as f64
                );
            }
            assert_eq!(false_neg, 0, "b {b}: the bound excluded the true argmax");
            tally[j].1 += kept;
        }
        cols_seen += lg.group.n as u64;
    }
    margins.sort_by(|a, b| a.partial_cmp(b).unwrap());
    eprintln!(
        "margins over {rows} rows: min {:.3} median {:.3} max {:.3} (top-1 vs top-2, pre-softcap)",
        margins[0],
        margins[margins.len() / 2],
        worst_margin
    );
    for (b, kept) in tally {
        let f = kept as f64 / cols_seen.max(1) as f64;
        eprintln!(
            "b {b}: mean survivors {:.2} % over the sketched rows -> reads {:.3} x the full head ({:.1} MB of {:.1} MB)",
            100.0 * f,
            b as f64 / 6.0 + f,
            (b as f64 / 6.0 + f) * 347.5,
            347.5
        );
    }
}
