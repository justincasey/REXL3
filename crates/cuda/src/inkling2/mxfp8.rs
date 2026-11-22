//! MXFP8 weights for Inkling 2's dense core (Segment B): e4m3 values with one power-of-two scale (E8M0) for every 32 consecutive `k` of a row, made on
//! the host from the checkpoint's bf16 at load and read by `gb_inkling2_lin_fp8` / `gb_inkling2_dequant_fp8` (`csrc/inkling2_linear.cu`), which turn them
//! back into the exact bf16 values [`dequantize`] returns: the arithmetic of the FP8 path is the bf16 path's on those values, nothing else.
//!
//! Layout of a row of `k` weights (`k % 64 == 0`): the row is cut into pairs of 32-wide chunks, a pair is 64 bytes, byte `16 t + 8 c + j` of pair `p` holds
//! weight `k = 64 p + 32 c + 8 t + j` (`t` 0..4, `c` 0..2, `j` 0..8): lane `t` of the narrow kernel reads its 8 weights of both chunks of the pair as one
//! 16-byte load. Scales: `[n][k / 32]` bytes, byte `e` is the scale `2^(e - 127)`, `e` within [`E_MIN`], [`E_MAX`].

/// Smallest and largest stored scale exponent: the kernel's bf16 arithmetic is exact for them (a block whose weights are all tinier than 2^-100 reads as zero).
pub const E_MIN: i32 = 27;
pub const E_MAX: i32 = 134;

/// e4m3 value of a code (the format's: bias 7, no infinity, 0x7F / 0xFF are NaN and are never produced).
pub fn e4m3_decode(c: u8) -> f32 {
    let s = if c & 0x80 != 0 { -1.0 } else { 1.0 };
    let (e, m) = (((c >> 3) & 15) as i32, (c & 7) as f32);
    if e == 0 {
        s * m * 2f32.powi(-9)
    } else {
        s * (1.0 + m / 8.0) * 2f32.powi(e - 7)
    }
}

/// The e4m3 code nearest to `x` (ties to even), saturating at +-448; `x` must be finite (NaN reads as zero).
pub fn e4m3_encode(x: f32) -> u8 {
    let sign = if x.is_sign_negative() { 0x80 } else { 0 };
    let a = x.abs();
    if !(a > 0.0) {
        return sign;
    }
    let a = a.min(448.0);
    let e = (((a.to_bits() >> 23) & 0xFF) as i32 - 127).max(-6);
    let q = (a / 2f32.powi(e - 3)).round_ties_even() as u32; // 0..=16
    if e == -6 && q < 8 {
        return sign | q as u8; // subnormal: m = q
    }
    let (e, q) = if q >= 16 { (e + 1, 8) } else { (e, q) };
    sign | (((e + 7) as u8) << 3) | (q - 8) as u8
}

fn bf16(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// The 8-bit element type of a block: e4m3 (the OCP MXFP8 element) or two's-complement int8 in -127..=127 (the OCP MXINT8 element, with a power-of-two
/// scale). Both are exactly representable in bf16 after the power-of-two scale, so the kernels' bf16 arithmetic is exact either way; int8 has 2^3 more
/// levels near a block's largest values (6-7 bits against e4m3's 3 mantissa bits plus exponent).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Elem {
    E4m3,
    Int8,
}

impl Elem {
    pub fn decode(self, c: u8) -> f32 {
        match self {
            Elem::E4m3 => e4m3_decode(c),
            Elem::Int8 => (c as i8) as f32,
        }
    }

    /// The code nearest to `x` (ties to even), saturating (448 for e4m3, +-127 for int8); `x` must be finite.
    pub fn encode(self, x: f32) -> u8 {
        match self {
            Elem::E4m3 => e4m3_encode(x),
            Elem::Int8 => (x.round_ties_even().clamp(-127.0, 127.0) as i8) as u8,
        }
    }
}

/// Quantized weights: [`Packed::q`] `[n][k]` bytes in the layout above, [`Packed::s`] `[n][k / 32]` scale bytes.
pub struct Packed {
    pub q: Vec<u8>,
    pub s: Vec<u8>,
    pub n: usize,
    pub k: usize,
    pub elem: Elem,
}

/// Byte offset inside a row's `q` of weight `k` (the layout above).
pub fn q_offset(k: usize) -> usize {
    let (pair, w) = (k / 64, k % 64);
    pair * 64 + ((w % 32) / 8) * 16 + (w / 32) * 8 + w % 8
}

/// One block of 32 weights to its scale exponent and codes: the OCP rule's scale `2^(floor(log2 amax) - 8)` puts amax in 256..512 of its scale, and e4m3 stops
/// at 448, so a block whose amax is above 448 scales is also tried at twice the scale and keeps the smaller squared error (when nothing clips, the rule's
/// scale has the smaller error: the doubled grid is a subset of it). Any scale is a valid MXFP8 scale.
fn quantize_block(v: &[f32; 32], elem: Elem) -> (u8, [u8; 32]) {
    let amax = v.iter().fold(0f32, |m, x| m.max(x.abs()));
    if amax == 0.0 || !amax.is_finite() {
        return (127, v.map(|x| elem.encode(x)));
    }
    let log2_amax = ((amax.to_bits() >> 23) & 0xFF) as i32 - 127;
    if elem == Elem::Int8 {
        // amax in 64..128 of its scale: the largest element keeps 6-7 bits, a value of 127.5 or more clips by under one step
        let e = (log2_amax - 6 + 127).clamp(E_MIN, E_MAX);
        let scale = f32::from_bits((e as u32) << 23);
        return (e as u8, v.map(|x| elem.encode(x / scale)));
    }
    let e0 = (log2_amax - 8 + 127).clamp(E_MIN, E_MAX);
    let run = |e: i32| {
        let scale = f32::from_bits((e as u32) << 23); // 2^(e - 127)
        let codes = v.map(|x| elem.encode(x / scale));
        // f64: the comparison of two scales must not depend on a f32 sum's order (oracle/mxfp8.py compares in f64 too)
        let err: f64 = v
            .iter()
            .zip(&codes)
            .map(|(x, c)| {
                let d = *x as f64 - (elem.decode(*c) * scale) as f64;
                d * d
            })
            .sum();
        (err, codes)
    };
    let (err0, codes0) = run(e0);
    if amax <= 448.0 * f32::from_bits((e0 as u32) << 23) || e0 == E_MAX {
        return (e0 as u8, codes0);
    }
    let (err1, codes1) = run(e0 + 1);
    if err1 < err0 {
        (e0 as u8 + 1, codes1)
    } else {
        (e0 as u8, codes0)
    }
}

/// Quantizes bf16 bits `[n, k]` row-major (`k % 64 == 0`, finite weights) to e4m3, on every core of the host.
pub fn quantize(w: &[u16], n: usize, k: usize) -> Packed {
    quantize_with(w, n, k, Elem::E4m3)
}

/// [`quantize`] to the element type `elem`.
pub fn quantize_with(w: &[u16], n: usize, k: usize, elem: Elem) -> Packed {
    assert!(k % 64 == 0 && w.len() == n * k, "mxfp8::quantize: {} weights as [{n}, {k}]", w.len());
    let (mut q, mut s) = (vec![0u8; n * k], vec![0u8; n * (k / 32)]);
    let threads = std::thread::available_parallelism().map_or(4, |c| c.get()).min(16);
    let per = n.div_ceil(threads).max(1);
    std::thread::scope(|sc| {
        for ((wr, qr), sr) in w.chunks(per * k).zip(q.chunks_mut(per * k)).zip(s.chunks_mut(per * (k / 32))) {
            sc.spawn(move || {
                for ((wrow, qrow), srow) in wr.chunks_exact(k).zip(qr.chunks_exact_mut(k)).zip(sr.chunks_exact_mut(k / 32)) {
                    for (b, blk) in wrow.chunks_exact(32).enumerate() {
                        let mut v = [0f32; 32];
                        for (x, bits) in v.iter_mut().zip(blk) {
                            *x = bf16(*bits);
                        }
                        let (e, codes) = quantize_block(&v, elem);
                        srow[b] = e;
                        for (j, c) in codes.iter().enumerate() {
                            qrow[q_offset(b * 32 + j)] = *c;
                        }
                    }
                }
            });
        }
    });
    Packed { q, s, n, k, elem }
}

/// The bf16 bits `[n, k]` the kernels read back from `p`: element value times scale, exact in bf16.
pub fn dequantize(p: &Packed) -> Vec<u16> {
    let mut out = vec![0u16; p.n * p.k];
    for r in 0..p.n {
        for kk in 0..p.k {
            let e = p.s[r * (p.k / 32) + kk / 32] as i32;
            let v = p.elem.decode(p.q[r * p.k + q_offset(kk)]) * f32::from_bits((e as u32) << 23);
            out[r * p.k + kk] = (v.to_bits() >> 16) as u16;
        }
    }
    out
}

/// `quantize` then `dequantize` of little-endian bf16 bytes `[rows, k]`, in place: the weights the 8-bit path would read, as bf16 (the lab probe
/// `REXL3_INKLING2_FAKE_MXFP8` runs the unchanged bf16 kernels on them), in the element type `elem`.
pub fn roundtrip_bytes_with(bytes: &mut [u8], k: usize, elem: Elem) {
    assert!(k % 64 == 0 && bytes.len() % (2 * k) == 0, "mxfp8::roundtrip_bytes: {} bytes of rows of {k}", bytes.len());
    let w: Vec<u16> = bytes.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
    let back = dequantize(&quantize_with(&w, w.len() / k, k, elem));
    for (b, v) in bytes.chunks_exact_mut(2).zip(back) {
        b.copy_from_slice(&v.to_le_bytes());
    }
}

/// [`roundtrip_bytes_with`] for e4m3.
pub fn roundtrip_bytes(bytes: &mut [u8], k: usize) {
    roundtrip_bytes_with(bytes, k, Elem::E4m3)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: &mut u64) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        // a sum of uniforms: roughly normal, weight-like
        (0..4).map(|i| (((*seed >> (8 + 12 * i)) & 0xFFF) as f32 / 4096.0) - 0.5).sum::<f32>() * 0.05
    }

    fn bf16_bits(x: f32) -> u16 {
        (x.to_bits() >> 16) as u16
    }

    #[test]
    fn every_code_decodes_to_the_value_that_encodes_back() {
        for c in 0..=255u8 {
            if c & 0x7F == 0x7F {
                continue; // NaN
            }
            let v = e4m3_decode(c);
            assert_eq!(e4m3_encode(v), c, "code {c:#04x} = {v}");
        }
        assert_eq!(e4m3_decode(0x7E), 448.0);
        assert_eq!(e4m3_decode(0x01), 2f32.powi(-9));
        assert_eq!(e4m3_decode(0x08), 2f32.powi(-6));
    }

    #[test]
    fn encoding_rounds_to_nearest_even_and_saturates() {
        assert_eq!(e4m3_decode(e4m3_encode(1000.0)), 448.0);
        assert_eq!(e4m3_decode(e4m3_encode(-1000.0)), -448.0);
        assert_eq!(e4m3_decode(e4m3_encode(448.0 + 15.0)), 448.0);
        assert_eq!(e4m3_decode(e4m3_encode(1.0625)), 1.0, "1.0625 is halfway between 1.0 and 1.125: even is 1.0");
        assert_eq!(e4m3_decode(e4m3_encode(1.1875)), 1.25, "halfway between 1.125 and 1.25: even is 1.25");
        assert_eq!(e4m3_decode(e4m3_encode(2f32.powi(-10))), 0.0, "half the smallest subnormal ties to zero (even)");
        assert_eq!(e4m3_decode(e4m3_encode(3.0 * 2f32.powi(-10))), 2.0 * 2f32.powi(-9), "1.5 steps ties to 2");
        assert_eq!(e4m3_decode(e4m3_encode(2f32.powi(-6) * 0.9999)), 2f32.powi(-6), "rounds up out of the subnormals");
        assert_eq!(e4m3_encode(-0.0), 0x80);
        assert_eq!(e4m3_encode(0.0), 0x00);
        // between any two neighbours the nearer one wins, over a sweep of the whole range
        let mut seed = 1u64;
        for _ in 0..20000 {
            let x = lcg(&mut seed) * 4000.0;
            let c = e4m3_encode(x);
            let err = (e4m3_decode(c) - x).abs();
            for d in [c.wrapping_sub(1), c.wrapping_add(1)] {
                if d & 0x7F != 0x7F && (d & 0x80) == (c & 0x80) {
                    assert!(
                        err <= (e4m3_decode(d) - x).abs() + 1e-6,
                        "{x}: code {c:#04x} is not the nearest (neighbour {d:#04x})"
                    );
                }
            }
        }
    }

    #[test]
    fn the_layout_puts_a_lane_s_two_chunks_in_one_sixteen_byte_load() {
        let mut seen = vec![false; 192];
        for k in 0..192 {
            let o = q_offset(k);
            assert!(!seen[o], "offset {o} twice");
            seen[o] = true;
            let (pair, lane16, half) = (k / 64, o % 64 / 16, o % 16 / 8);
            assert_eq!(o / 64, pair);
            assert_eq!(lane16, (k % 32) / 8, "lane t holds k % 32 / 8");
            assert_eq!(half, (k % 64) / 32, "the lane's chunk of the pair is the second half of its 16 bytes");
            assert_eq!(o % 8, k % 8);
        }
    }

    #[test]
    fn quantize_is_idempotent_bounded_and_dequantizes_exactly() {
        let (n, k) = (7, 192);
        let mut seed = 11u64;
        let mut w: Vec<f32> = (0..n * k).map(|_| lcg(&mut seed)).collect();
        w[5] = 0.0;
        w[k + 3] *= -3.0; // an outlier in a block
        for x in &mut w[2 * k + 64..2 * k + 96] {
            *x = 0.0; // a zero block
        }
        w[3 * k + 8] = -0.0;
        w[4 * k] = 1.0e-30; // a block whose scale clamps at E_MIN
        let bits: Vec<u16> = w.iter().map(|x| bf16_bits(*x)).collect();
        let p = quantize(&bits, n, k);
        let back = dequantize(&p);
        let (mut se, mut sx) = (0f64, 0f64);
        for blk in 0..n * k / 32 {
            let a: Vec<f32> = bits[blk * 32..blk * 32 + 32].iter().map(|b| bf16(*b)).collect();
            let amax = a.iter().fold(0f32, |m, x| m.max(x.abs()));
            for i in 0..32 {
                let (x, y) = (a[i], bf16(back[blk * 32 + i]));
                // half a step of the top binade is 1/16 of amax; the clipped top element or the doubled scale give 1/8 (the floor: the clamp at E_MIN)
                let floor = 2f32.powi(E_MIN - 127 - 9);
                assert!((x - y).abs() <= (amax / 8.0 * 1.0001).max(floor), "block {blk} element {i}: {x} -> {y} (amax {amax})");
                se += ((x - y) as f64).powi(2);
                sx += (x as f64).powi(2);
            }
        }
        assert!((se / sx).sqrt() < 0.04, "relative RMS error {}", (se / sx).sqrt());
        assert!(bf16(back[3 * k + 8]).is_sign_negative() && back[3 * k + 8] & 0x7FFF == 0, "-0 stays -0");
        assert!(back[2 * k + 64..2 * k + 96].iter().all(|b| b & 0x7FFF == 0));
        let again = quantize(&back, n, k);
        assert_eq!(again.q, p.q, "quantizing the dequantized weights changes nothing");
        assert_eq!(again.s, p.s);
        let mut bytes: Vec<u8> = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
        roundtrip_bytes(&mut bytes, k);
        assert_eq!(bytes, back.iter().flat_map(|b| b.to_le_bytes()).collect::<Vec<u8>>());
    }

    /// The deterministic weights `tests/test_mxfp8.py` of the recipe repo builds the same way (integer LCG, per-block magnitudes, a clipped block, an outlier, a
    /// tiny block, zeros and -0): `[16][512]` bf16 bits.
    pub fn golden_weights() -> Vec<u16> {
        let (n, k) = (16usize, 512usize);
        let mut s = 12345u64;
        let mut w = Vec::with_capacity(n * k);
        for i in 0..n * k {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let blk = i / 32;
            let u = ((s >> 40) as i64 - (1 << 23)) as f32 * 2f32.powi(-23); // [-1, 1), exact
            let mut x = u * 2f32.powi(((blk * 7919) % 14) as i32 - 10);
            match (blk % 5, i % 32) {
                (1, 3) => x *= 40.0,                            // an outlier in the block
                (2, 0) => x = 0.0,                              // a zero among normals
                (3, 7) => x = -0.0,                             // a negative zero
                (4, _) if blk % 10 == 4 => x *= 2f32.powi(-14), // a block of tiny values
                _ => {}
            }
            // bf16, round to nearest even
            let b = x.to_bits();
            w.push(((b + 0x7FFF + ((b >> 16) & 1)) >> 16) as u16);
        }
        w
    }

    fn fnv(bytes: impl Iterator<Item = u8>) -> u64 {
        bytes.fold(0xcbf29ce484222325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100000001b3))
    }

    #[test]
    fn the_golden_weights_quantize_as_the_python_cross_check_expects() {
        let p = quantize(&golden_weights(), 16, 512);
        let deq = fnv(dequantize(&p).iter().flat_map(|b| b.to_le_bytes()));
        let scales = fnv(p.s.iter().copied());
        assert_eq!(
            (deq, scales),
            (13162351915896225148, 15951772806054347177),
            "update GOLDEN in tests/test_mxfp8.py and here if the quantizer changed on purpose"
        );
    }

    #[test]
    fn a_block_just_past_the_top_of_the_grid_keeps_the_smaller_error() {
        // amax = 480 scales of 2^(floor(log2 480) - 8) = 1: clipped to 448 (error 32) at scale 1; at scale 2 it is 240 (exact). The other elements decide.
        let mut v = [0f32; 32];
        v[0] = 480.0;
        v[1] = 3.0;
        v[2] = 5.0; // odd values are exact at scale 1 and rounded at scale 2
        let (e, codes) = quantize_block(&v, Elem::E4m3);
        let scale = f32::from_bits((e as u32) << 23);
        let err: f32 = (0..32).map(|i| (v[i] - e4m3_decode(codes[i]) * scale).powi(2)).sum();
        for alt in [e - 1, e + 1] {
            let s = f32::from_bits((alt as u32) << 23);
            let e2: f32 = (0..32).map(|i| (v[i] - e4m3_decode(e4m3_encode(v[i] / s)) * s).powi(2)).sum();
            assert!(err <= e2, "scale exponent {e} (error {err}) against {alt} (error {e2})");
        }
    }
}
