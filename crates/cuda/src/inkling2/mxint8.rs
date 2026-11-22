//! MXINT8 weights for Inkling 2's dense core (Segment B): int8 elements (two's complement, -127..=127) with one power-of-two scale (E8M0) for every 32
//! consecutive `k` of a row, made on the host from the checkpoint's bf16 at load and read by `gb_inkling2_lin_i8` / `gb_inkling2_dequant_i8`
//! (`csrc/inkling2_linear.cu`), which turn them back into the exact bf16 values [`dequantize`] returns: the arithmetic of the int8 path is the bf16 path's on
//! those values, nothing else. (An int8 element has 6-7 bits at a block's largest values, e4m3 three mantissa bits: the engine's drift from the spec oracle with
//! e4m3 elements failed one of the four fixtures at a near-tie, with int8 elements all four pass; both read half the bytes of bf16.)
//!
//! Layout of a row of `k` weights (`k % 64 == 0`): the row is cut into pairs of 32-wide chunks, a pair is 64 bytes, byte `16 t + 8 c + j` of pair `p` holds
//! weight `k = 64 p + 32 c + 8 t + j` (`t` 0..4, `c` 0..2, `j` 0..8): lane `t` of the narrow kernel reads its 8 weights of both chunks of the pair as one
//! 16-byte load. Scales: `[n][k / 32]` bytes, byte `e` is the scale `2^(e - 127)`, `e` within [`E_MIN`], [`E_MAX`].

/// Smallest and largest stored scale exponent: the kernel's bf16 arithmetic is exact for them (a block whose weights are all tinier than 2^-100 reads as zero).
pub const E_MIN: i32 = 27;
pub const E_MAX: i32 = 134;

/// The int8 code nearest to `x` (ties to even), saturating at +-127; `x` must be finite (NaN reads as zero).
pub fn encode(x: f32) -> u8 {
    (x.round_ties_even().clamp(-127.0, 127.0) as i8) as u8
}

/// The value of a code.
pub fn decode(c: u8) -> f32 {
    (c as i8) as f32
}

fn bf16(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Quantized weights: [`Packed::q`] `[n][k]` bytes in the layout above, [`Packed::s`] `[n][k / 32]` scale bytes.
pub struct Packed {
    pub q: Vec<u8>,
    pub s: Vec<u8>,
    pub n: usize,
    pub k: usize,
}

/// Byte offset inside a row's `q` of weight `k` (the layout above).
pub fn q_offset(k: usize) -> usize {
    let (pair, w) = (k / 64, k % 64);
    pair * 64 + ((w % 32) / 8) * 16 + (w / 32) * 8 + w % 8
}

/// One block of 32 weights to its scale exponent and codes: the scale `2^(floor(log2 amax) - 6)` puts amax in 64..128 of its scale, so the largest element
/// keeps 6-7 bits, and an amax of 127.5 or more clips to 127 by less than one step. Blocks of all zeros store the scale 1; the exponent is kept within
/// [`E_MIN`], [`E_MAX`].
fn quantize_block(v: &[f32; 32]) -> (u8, [u8; 32]) {
    let amax = v.iter().fold(0f32, |m, x| m.max(x.abs()));
    if amax == 0.0 || !amax.is_finite() {
        return (127, v.map(encode));
    }
    let e = ((((amax.to_bits() >> 23) & 0xFF) as i32 - 127) - 6 + 127).clamp(E_MIN, E_MAX);
    let scale = f32::from_bits((e as u32) << 23); // 2^(e - 127)
    (e as u8, v.map(|x| encode(x / scale)))
}

/// Quantizes bf16 bits `[n, k]` row-major (`k % 64 == 0`, finite weights), on every core of the host.
pub fn quantize(w: &[u16], n: usize, k: usize) -> Packed {
    assert!(k % 64 == 0 && w.len() == n * k, "mxint8::quantize: {} weights as [{n}, {k}]", w.len());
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
                        let (e, codes) = quantize_block(&v);
                        srow[b] = e;
                        for (j, c) in codes.iter().enumerate() {
                            qrow[q_offset(b * 32 + j)] = *c;
                        }
                    }
                }
            });
        }
    });
    Packed { q, s, n, k }
}

/// The bf16 bits `[n, k]` the kernels read back from `p`: code times scale, exact in bf16.
pub fn dequantize(p: &Packed) -> Vec<u16> {
    let mut out = vec![0u16; p.n * p.k];
    for r in 0..p.n {
        for kk in 0..p.k {
            let e = p.s[r * (p.k / 32) + kk / 32] as i32;
            let v = decode(p.q[r * p.k + q_offset(kk)]) * f32::from_bits((e as u32) << 23);
            out[r * p.k + kk] = (v.to_bits() >> 16) as u16;
        }
    }
    out
}

/// `quantize` then `dequantize` of little-endian bf16 bytes `[rows, k]`, in place: the weights the int8 path reads, as bf16 (the lab probe
/// `REXL3_INKLING2_FAKE_MXINT8` runs the unchanged bf16 kernels on them).
pub fn roundtrip_bytes(bytes: &mut [u8], k: usize) {
    assert!(k % 64 == 0 && bytes.len() % (2 * k) == 0, "mxint8::roundtrip_bytes: {} bytes of rows of {k}", bytes.len());
    let w: Vec<u16> = bytes.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
    let back = dequantize(&quantize(&w, w.len() / k, k));
    for (b, v) in bytes.chunks_exact_mut(2).zip(back) {
        b.copy_from_slice(&v.to_le_bytes());
    }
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
    fn codes_round_to_nearest_even_and_saturate_symmetrically() {
        for (x, want) in [
            (0.5, 0),
            (1.5, 2),
            (2.5, 2),
            (-0.5, 0),
            (-1.5, -2),
            (126.5, 126),
            (127.4, 127),
            (300.0, 127),
            (-300.0, -127),
            (-127.0, -127),
        ] {
            assert_eq!(decode(encode(x)), want as f32, "{x}");
        }
        assert_eq!(encode(-0.0), 0, "-0 is the code 0 (int8 has no negative zero)");
        for c in 0..=255u8 {
            if c != 0x80 {
                assert_eq!(encode(decode(c)), c, "code {c:#04x}");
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
            let e = p.s[blk] as i32;
            let scale = f32::from_bits((e as u32) << 23);
            for i in 0..32 {
                let (x, y) = (a[i], bf16(back[blk * 32 + i]));
                // half a step, or one step for the largest element when it is clipped from 127.5..128; a block clamped at E_MIN holds values below its step
                assert!((x - y).abs() <= scale * 1.0001 || e == E_MIN, "block {blk} element {i}: {x} -> {y} (scale {scale})");
                se += ((x - y) as f64).powi(2);
                sx += (x as f64).powi(2);
            }
        }
        assert!((se / sx).sqrt() < 0.01, "relative RMS error {}", (se / sx).sqrt());
        assert!(back[3 * k + 8] & 0x7FFF == 0 && back[5] & 0x7FFF == 0, "zeros stay zero");
        assert!(back[2 * k + 64..2 * k + 96].iter().all(|b| b & 0x7FFF == 0));
        assert!(p.s.iter().all(|e| (E_MIN..=E_MAX).contains(&(*e as i32)) || *e == 127));
        let again = quantize(&back, n, k);
        assert_eq!(again.q, p.q, "quantizing the dequantized weights changes nothing");
        assert_eq!(again.s, p.s);
        let mut bytes: Vec<u8> = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
        roundtrip_bytes(&mut bytes, k);
        assert_eq!(bytes, back.iter().flat_map(|b| b.to_le_bytes()).collect::<Vec<u8>>());
    }

    #[test]
    fn the_largest_element_of_a_block_uses_6_to_7_bits_and_clips_by_under_one_step() {
        // amax = 100 -> the scale 2^(6 - 6) = 1: the code 100; amax = 127.9 -> the same scale, clipped to 127
        for (amax, want) in [(100.0f32, 100.0f32), (127.4, 127.0), (127.9, 127.0), (64.0, 64.0)] {
            let mut v = [0f32; 32];
            v[0] = amax;
            let (e, codes) = quantize_block(&v);
            assert_eq!(e as i32, 127 + 6 - 6, "scale of {amax}");
            assert_eq!(decode(codes[0]), want);
        }
        let mut v = [0f32; 32];
        v[0] = 128.0; // the next binade: the scale doubles, 128 is the code 64
        let (e, codes) = quantize_block(&v);
        assert_eq!((e as i32, decode(codes[0])), (127 + 1, 64.0));
    }

    /// The deterministic weights `tests/test_mxint8.py` of the recipe repo builds the same way (integer LCG, per-block magnitudes, an outlier, a zero among
    /// normals, -0, tiny blocks): `[16][512]` bf16 bits.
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
            (2454325368447749915, 6942978267287460357),
            "update GOLDEN in tests/test_mxint8.py and here if the quantizer changed on purpose"
        );
    }
}
