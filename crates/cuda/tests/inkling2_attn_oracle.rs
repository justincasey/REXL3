//! The Inkling 2 attention of one rank against the lab's Python oracle (`Inkling2Ref.attention`, float64 with the spec's bf16
//! storage points): `testdata/inkling2/attn_oracle_{local,global}.bin`, written by `tools/inkling2_attn_oracle.py` from the same
//! splitmix64 input stream this file regenerates (1,300 positions from 0 in four chunks; 113 rows of outputs kept: the first and
//! last 40 and every 37th).
//!
//! * the CPU reference (`gb_cuda::inkling2_attn_ref`, global K/V kept as bf16 like the oracle's cache) agrees with the oracle up to
//!   a bf16 ulp on a few elements (its prologue is fp32 where the oracle's is float64);
//! * the kernels agree within the attention tolerance (local), and within the int8 KV's tolerance (global).
//!
//! The CPU part runs everywhere; the GPU part skips when there is no device.

mod common;

use common::Rng;
use gb_cuda::inkling2_attn::*;
use gb_cuda::inkling2_attn_ref::*;
use gb_cuda::num::{bf16_to_f32, f32_to_bf16};

const T: usize = 1300;

fn seeds(kind: LayerKind) -> (u64, u64) {
    match kind {
        LayerKind::Local => (101, 202),
        LayerKind::Global => (303, 404),
    }
}

fn bfv(g: &mut Rng, n: usize, lo: f32, hi: f32) -> Vec<u16> {
    (0..n).map(|_| f32_to_bf16(g.uniform(lo, hi))).collect()
}

/// The weights of the stream (tools/inkling2_attn_oracle.py `weights`).
fn weights(kind: LayerKind) -> RefWeights {
    let mut g = Rng(seeds(kind).0);
    RefWeights {
        shape: Shape::SMALL,
        kind,
        q_scale: bfv(&mut g, Q_ROW, 0.5, 1.5),
        r_scale: bfv(&mut g, N_Q_HEADS * D_REL, 0.5, 1.5),
        rel_proj: bfv(&mut g, D_REL * REL_EXTENT, -1.0, 1.0),
        k_conv: bfv(&mut g, 1024, -0.6, 0.6),
        v_conv: bfv(&mut g, 1024, -0.6, 0.6),
    }
}

/// The rows of the stream (tools/inkling2_attn_oracle.py `rows`).
fn rows(kind: LayerKind) -> Vec<RowIn> {
    let mut g = Rng(seeds(kind).1);
    (0..T)
        .map(|_| {
            let amp = [0.4f32, 1.0, 3.0][(g.next_u64() % 3) as usize];
            RowIn {
                q: bfv(&mut g, Q_ROW, -amp, amp),
                r: bfv(&mut g, N_Q_HEADS * D_REL, -2.0 * amp, 2.0 * amp),
                gate: bfv(&mut g, Q_ROW, -3.0, 3.0),
                sink: bfv(&mut g, N_Q_HEADS, -2.0, 8.0),
                k: bfv(&mut g, 256, -3.0, 3.0),
                v: bfv(&mut g, 256, -3.0, 3.0),
                dyn_k: bfv(&mut g, 8, -0.5, 0.5),
                dyn_v: bfv(&mut g, 8, -0.5, 0.5),
            }
        })
        .collect()
}

/// The oracle's kept rows: (position, output bits `[1536]`).
fn oracle(kind: LayerKind) -> Vec<(usize, Vec<u16>)> {
    let name = match kind {
        LayerKind::Local => "attn_oracle_local.bin",
        LayerKind::Global => "attn_oracle_global.bin",
    };
    let path = common::repo_root().join("testdata/inkling2").join(name);
    let b = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let u32_at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as usize;
    assert_eq!(&b[..4], b"I2AO", "{}", path.display());
    assert_eq!((u32_at(4), u32_at(8)), (1, T), "{}: version and length", path.display());
    let n = u32_at(12);
    let mut o = 16;
    (0..n)
        .map(|_| {
            let p = u32_at(o);
            o += 4;
            let v = (0..Q_ROW).map(|i| u16::from_le_bytes([b[o + 2 * i], b[o + 2 * i + 1]])).collect();
            o += 2 * Q_ROW;
            (p, v)
        })
        .collect()
}

/// (elements that differ, the largest difference in bf16 ulps of the larger magnitude, max |got - want| / max |want| of a head,
/// lowest cosine of a head) of `got` against `want`, both bf16.
fn compare(got: &[u16], want: &[u16]) -> (usize, u32, f64, f64) {
    let mut diff = 0;
    let mut ulps = 0u32;
    for (&g, &w) in got.iter().zip(want) {
        if g != w {
            diff += 1;
            let (gi, wi) = (g as i32, w as i32);
            // same sign: the distance in representations; across zero, count both sides
            let d = if (gi ^ wi) & 0x8000 == 0 { (gi - wi).unsigned_abs() } else { ((gi & 0x7fff) + (wi & 0x7fff)) as u32 };
            ulps = ulps.max(d);
        }
    }
    let (mut worst, mut cos_min) = (0f64, 1f64);
    for h in 0..N_Q_HEADS {
        let (mut me, mut mw, mut dot, mut gg, mut ww) = (0f64, 0f64, 0f64, 0f64, 0f64);
        for i in h * 128..(h + 1) * 128 {
            let (g, w) = (bf16_to_f32(got[i]) as f64, bf16_to_f32(want[i]) as f64);
            me = me.max((g - w).abs());
            mw = mw.max(w.abs());
            dot += g * w;
            gg += g * g;
            ww += w * w;
        }
        worst = worst.max(me / mw.max(1e-30));
        cos_min = cos_min.min(dot / (gg.sqrt() * ww.sqrt()).max(1e-300));
    }
    (diff, ulps, worst, cos_min)
}

#[test]
fn cpu_reference_matches_the_python_oracle() {
    for kind in [LayerKind::Local, LayerKind::Global] {
        let w = weights(kind);
        let xs = rows(kind);
        let want = oracle(kind);
        let mut slot = RefSlot::new(kind, false);
        let mut outs = Vec::with_capacity(T);
        for (p, x) in xs.iter().enumerate() {
            outs.push(slot.push(&w, x, p));
        }
        let (mut diff, mut ulps, mut n) = (0, 0, 0);
        for (p, o) in &want {
            let got: Vec<u16> = slot_attend(&slot, &w, &outs[*p], &xs[*p], *p);
            let (d, u, _, _) = compare(&got, o);
            diff += d;
            ulps = ulps.max(u);
            n += Q_ROW;
        }
        eprintln!("{kind:?}: CPU reference vs oracle: {diff} of {n} outputs differ, by at most {ulps} bf16 ulp");
        // the prologue rounds fp32 values to bf16 where the oracle rounds float64 ones: a rare input differs by an ulp
        assert!(diff * 1000 <= n && ulps <= 2, "{kind:?}: {diff} of {n} differ, max {ulps} ulp");
    }
}

/// The f64 attention of the reference, rounded to bf16 as the kernels' output is.
fn slot_attend(slot: &RefSlot, w: &RefWeights, out: &RowOut, x: &RowIn, p: usize) -> Vec<u16> {
    slot.attend(w, out, x, p).iter().map(|&v| f32_to_bf16(v as f32)).collect()
}

#[cfg(not(gb_no_cuda))]
#[test]
fn kernels_match_the_python_oracle() {
    use gb_cuda::attention::BlockTable;
    use gb_cuda::{device_available, DevBuf, Stream};
    if !device_available() {
        eprintln!("no CUDA device: skipping");
        return;
    }
    let st = Stream::new().unwrap();
    for kind in [LayerKind::Local, LayerKind::Global] {
        let w = weights(kind);
        let xs = rows(kind);
        let want = oracle(kind);
        let up = |v: &Vec<u16>| DevBuf::from_slice(v).unwrap();
        let wd = [up(&w.q_scale), up(&w.r_scale), up(&w.rel_proj), up(&w.k_conv), up(&w.v_conv)];
        let lw = LayerWeights { kind, q_scale: &wd[0], r_scale: &wd[1], rel_proj: &wd[2], k_conv: &wd[3], v_conv: &wd[4] };
        let mut conv = ConvState::new(1).unwrap();
        let mut ring = Ring::new(1).unwrap();
        let pages = T.div_ceil(PAGE_TOKENS);
        let kv = new_global_kv(pages).unwrap();
        let table = BlockTable::from_host(&[(0..pages as u32).collect()], pages).unwrap();
        let mut scratch = Scratch::new(1024, 4096).unwrap();
        let mut rws = Rows::with_capacity(1024).unwrap();
        let mut rec = DevBuf::zeroed(1024 * KV_ROW * 2).unwrap();
        let mut out_all = Vec::new();
        // the oracle's chunks
        for &(a, b) in &[(0, 700), (700, 701), (701, 1031), (1031, T)] {
            let n = b - a;
            let (mut q, mut r, mut g, mut s, mut k, mut v, mut dk, mut dv) =
                (vec![], vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
            for x in &xs[a..b] {
                q.extend(&x.q);
                r.extend(&x.r);
                g.extend(&x.gate);
                s.extend(&x.sink);
                k.extend(&x.k);
                v.extend(&x.v);
                dk.extend(&x.dyn_k);
                dv.extend(&x.dyn_v);
            }
            let bufs = [up(&q), up(&r), up(&g), up(&s), up(&k), up(&v), up(&dk), up(&dv)];
            let glb = kind == LayerKind::Global;
            let proj = Proj {
                q: Mat::dense(&bufs[0], Q_ROW),
                r: Mat::dense(&bufs[1], N_Q_HEADS * D_REL),
                gate: Mat::dense(&bufs[2], Q_ROW),
                sink: Mat::dense(&bufs[3], N_Q_HEADS),
                k: Mat::dense(&bufs[4], 256),
                v: Mat::dense(&bufs[5], 256),
                dyn_k: glb.then(|| Mat::dense(&bufs[6], 8)),
                dyn_v: glb.then(|| Mat::dense(&bufs[7], 8)),
            };
            let pos: Vec<i32> = (a as i32..b as i32).collect();
            rws.upload_on(&vec![0; n], &pos, &st).unwrap();
            let mut out = DevBuf::zeroed(n * Q_ROW * 2).unwrap();
            {
                let kvr = if glb { Kv::Global(&kv, &table) } else { Kv::Local(&ring) };
                prologue(&lw, &proj, &rws, &conv, &kvr, &mut scratch, &mut rec, &st).unwrap();
                attention(&proj, &rws, &kvr, &mut scratch, None, &mut out, Q_ROW, &st).unwrap();
            }
            if !glb {
                ring_write(&rws, &scratch, &mut ring, &st).unwrap();
            }
            conv_commit(&rws, &rec, None, &mut conv, &st).unwrap();
            st.sync().unwrap();
            out_all.extend(out.to_vec::<u16>().unwrap());
        }
        let (mut worst, mut cos_min, mut diff) = (0f64, 1f64, 0usize);
        for (p, o) in &want {
            let (d, _, e, c) = compare(&out_all[p * Q_ROW..(p + 1) * Q_ROW], o);
            diff += d;
            worst = worst.max(e);
            cos_min = cos_min.min(c);
        }
        eprintln!(
            "{kind:?}: kernels vs oracle over {} rows: {diff} outputs differ, worst max-rel error {worst:.3e}, min cosine {cos_min:.7}",
            want.len()
        );
        // local: the kernel's fixed-split online softmax (bf16 P) against float64; global adds the int8 KV
        let (tol, cos) = match kind {
            LayerKind::Local => (0.02, 0.9999),
            LayerKind::Global => (0.05, 0.9995),
        };
        assert!(worst < tol && cos_min > cos, "{kind:?}: max rel error {worst:.3e}, cosine {cos_min:.7}");
    }
}
