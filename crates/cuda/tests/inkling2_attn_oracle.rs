//! The Inkling 2 attention of one rank against the lab's Python oracle (`Inkling2Ref.attention`, float64 with the spec's bf16
//! storage points), at both shapes: the Small (`testdata/inkling2/attn_oracle_{local,global}.bin`, written by
//! `tools/inkling2_attn_oracle.py`) and the Mini (`testdata/inkling2_loop/attn_oracle_{local,global}.bin`, written by
//! `tools/inkling2_loop_attn_oracle.py`), each from the splitmix64 input stream this file regenerates (1,300 positions from 0 in
//! four chunks; 113 rows of outputs kept: the first and last 40 and every 37th).
//!
//! * the CPU reference (`gb_cuda::inkling2_attn_ref`, global K/V kept as bf16 like the oracle's cache) agrees with the oracle up to
//!   a bf16 ulp on a few elements (its prologue is fp32 where the oracle's is float64);
//! * the kernels agree within the attention tolerance (local), and within the int8 KV's tolerance (global).
//!
//! The Mini's real-tensor test (`real`) runs the prologue and attention of a real local and a real global layer, op by op, against a
//! container written by the oracle (`I2L_ATTN_REAL`: its path).
//!
//! The CPU parts run everywhere; the GPU parts skip when there is no device.

mod common;

use common::Rng;
use gb_cuda::inkling2_attn::*;
use gb_cuda::inkling2_attn_ref::*;
use gb_cuda::num::{bf16_to_f32, f32_to_bf16};

const T: usize = 1300;

macro_rules! oracle {
    ($m:ident, $shape:expr, $dir:expr, $seeds_local:expr, $seeds_global:expr) => {
        mod $m {
            use super::*;

            const SHAPE: Shape = $shape;
            const N_Q_HEADS: usize = SHAPE.nq;
            const N_KV_HEADS: usize = SHAPE.nkv;
            const Q_ROW: usize = SHAPE.q_row();
            const KV_ROW: usize = SHAPE.kv_row();
            const KVD: usize = SHAPE.kv_dim();

            fn seeds(kind: LayerKind) -> (u64, u64) {
                match kind {
                    LayerKind::Local => $seeds_local,
                    LayerKind::Global => $seeds_global,
                }
            }

            fn bfv(g: &mut Rng, n: usize, lo: f32, hi: f32) -> Vec<u16> {
                (0..n).map(|_| f32_to_bf16(g.uniform(lo, hi))).collect()
            }

            /// The weights of the stream (tools/inkling2_attn_oracle.py `weights`, tools/inkling2_loop_attn_oracle.py at the Mini).
            fn weights(kind: LayerKind) -> RefWeights {
                let mut g = Rng(seeds(kind).0);
                RefWeights {
                    shape: SHAPE,
                    kind,
                    q_scale: bfv(&mut g, Q_ROW, 0.5, 1.5),
                    r_scale: bfv(&mut g, N_Q_HEADS * D_REL, 0.5, 1.5),
                    rel_proj: bfv(&mut g, D_REL * REL_EXTENT, -1.0, 1.0),
                    k_conv: bfv(&mut g, 4 * KVD, -0.6, 0.6),
                    v_conv: bfv(&mut g, 4 * KVD, -0.6, 0.6),
                }
            }

            /// The rows of the stream (the oracle scripts' `rows`).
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
                            k: bfv(&mut g, KVD, -3.0, 3.0),
                            v: bfv(&mut g, KVD, -3.0, 3.0),
                            dyn_k: bfv(&mut g, N_KV_HEADS * 4, -0.5, 0.5),
                            dyn_v: bfv(&mut g, N_KV_HEADS * 4, -0.5, 0.5),
                        }
                    })
                    .collect()
            }

            /// The oracle's kept rows: (position, output bits `[Q_ROW]`).
            fn oracle(kind: LayerKind) -> Vec<(usize, Vec<u16>)> {
                let name = match kind {
                    LayerKind::Local => "attn_oracle_local.bin",
                    LayerKind::Global => "attn_oracle_global.bin",
                };
                let path = common::repo_root().join($dir).join(name);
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

            /// (elements that differ, the largest difference in bf16 ulps of the larger magnitude, max |got - want| / max |want| of a
            /// head, lowest cosine of a head) of `got` against `want`, both bf16.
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
                    // the Mini's global fixture is the oracle's kv8 emulation (tools/inkling2_loop_attn_oracle.py): the reference reads the int8 values
                    let mut slot = RefSlot::for_shape(SHAPE, kind, SHAPE == Shape::MINI && kind == LayerKind::Global);
                    let mut outs = Vec::with_capacity(T);
                    for (p, x) in xs.iter().enumerate() {
                        outs.push(slot.push(&w, x, p));
                    }
                    let (mut diff, mut ulps, mut n, mut worst) = (0, 0, 0, 0f64);
                    for (p, o) in &want {
                        let got: Vec<u16> = slot_attend(&slot, &w, &outs[*p], &xs[*p], *p);
                        let (d, u, e, _) = compare(&got, o);
                        diff += d;
                        ulps = ulps.max(u);
                        worst = worst.max(e);
                        n += Q_ROW;
                    }
                    eprintln!(
                        "{kind:?}: CPU reference vs oracle: {diff} of {n} outputs differ, by at most {ulps} bf16 ulp, worst head max-rel error {worst:.3e}"
                    );
                    // the prologue rounds fp32 values to bf16 where the oracle rounds float64 ones: a rare input differs by an ulp
                    // (one bf16 ulp of a head's largest output is 4e-3 to 8e-3 of it)
                    assert!(diff * 1000 <= n && worst < 8e-3, "{kind:?}: {diff} of {n} differ, max {ulps} ulp, worst head error {worst:.3e}");
                }
            }

            /// The f64 attention of the reference, rounded to bf16 as the kernels' output is.
            fn slot_attend(slot: &RefSlot, w: &RefWeights, out: &RowOut, x: &RowIn, p: usize) -> Vec<u16> {
                slot.attend(w, out, x, p).iter().map(|&v| f32_to_bf16(v as f32)).collect()
            }

            /// The int8 pages of a global layer: the Small's pool type, or the paged pool at any shape.
            #[cfg(not(gb_no_cuda))]
            enum Pool {
                Small(gb_cuda::nemotron_attn::NemoKv),
                Paged(PagedKv),
            }

            #[cfg(not(gb_no_cuda))]
            impl Pool {
                fn new(pages: usize) -> Pool {
                    if SHAPE == Shape::SMALL {
                        Pool::Small(new_global_kv(pages).unwrap())
                    } else {
                        Pool::Paged(PagedKv::new(SHAPE, pages).unwrap())
                    }
                }

                fn kv<'a>(&'a self, table: &'a gb_cuda::attention::BlockTable) -> Kv<'a> {
                    match self {
                        Pool::Small(kv) => Kv::Global(kv, table),
                        Pool::Paged(kv) => Kv::Paged(kv, table),
                    }
                }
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
                    let mut conv = ConvState::with_shape(SHAPE, 1).unwrap();
                    let mut ring = Ring::new_for(SHAPE, 1).unwrap();
                    let pages = T.div_ceil(PAGE_TOKENS);
                    let pool = Pool::new(pages);
                    let table = BlockTable::from_host(&[(0..pages as u32).collect()], pages).unwrap();
                    let mut scratch = Scratch::with_shape(SHAPE, 1024, 4096).unwrap();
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
                            k: Mat::dense(&bufs[4], KVD),
                            v: Mat::dense(&bufs[5], KVD),
                            dyn_k: glb.then(|| Mat::dense(&bufs[6], N_KV_HEADS * 4)),
                            dyn_v: glb.then(|| Mat::dense(&bufs[7], N_KV_HEADS * 4)),
                        };
                        let pos: Vec<i32> = (a as i32..b as i32).collect();
                        rws.upload_for(SHAPE, &vec![0; n], &pos, &st).unwrap();
                        let mut out = DevBuf::zeroed(n * Q_ROW * 2).unwrap();
                        {
                            let kvr = if glb { pool.kv(&table) } else { Kv::Local(&ring) };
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
                        LayerKind::Global if SHAPE == Shape::MINI => (0.02, 0.9999), // against the oracle's kv8 emulation
                        LayerKind::Global => (0.05, 0.9995),
                    };
                    assert!(worst < tol && cos_min > cos, "{kind:?}: max rel error {worst:.3e}, cosine {cos_min:.7}");
                }
            }
        }
    };
}

oracle!(small, Shape::SMALL, "testdata/inkling2", (101, 202), (303, 404));
oracle!(mini, Shape::MINI, "testdata/inkling2_loop", (1101, 1202), (1303, 1404));

/// The Mini's prologue and attention on the tensors of a real local layer (`l0`) and a real global layer (`g11`), op by op against
/// the oracle's intermediate results: the container of `I2L_ATTN_REAL` (magic `I2LR`, u32 version 1, u32 entries; per entry u16 name
/// length, name, u8 dtype (0 bf16 bits, 1 f32, 2 i32), u8 rank, u32 dims, little-endian data).
mod real {
    use super::*;
    use std::collections::HashMap;

    const SHAPE: Shape = Shape::MINI;
    const N_Q_HEADS: usize = SHAPE.nq;
    const N_KV_HEADS: usize = SHAPE.nkv;
    const Q_ROW: usize = SHAPE.q_row();
    const KV_ROW: usize = SHAPE.kv_row();
    const KVD: usize = SHAPE.kv_dim();
    /// Tokens of the fixture's prompt.
    const TOKENS: usize = 16;

    /// An op passes while at most 1 element in this many differs from the oracle's ...
    const OP_DIFF_ONE_IN: usize = 5000;
    /// ... and by at most this many bf16 ulps (a flip of an fp32 against a float64 rounding: one ulp).
    const OP_MAX_ULP: u32 = 1;
    /// The kernel's attention output against the oracle's `attn_bf16_p` emulation: at most one element in this many differs ...
    const ATTN_DIFF_ONE_IN: usize = 1000;
    /// ... and by less than this fraction of their head's largest output (one bf16 ulp of it is 4e-3 to 8e-3).
    const ATTN_EMUL_REL: f64 = 8e-3;
    /// The kernels' attention against the exact softmax: max |diff| / max |exact| of a head, lowest cosine of a head (local layer).
    const LOCAL_TOL: (f64, f64) = (0.02, 0.9999);
    /// The same on the global layer, which adds the int8 KV.
    const GLOBAL_TOL: (f64, f64) = (0.05, 0.9995);
    /// The CPU reference's f64 attention against the exact softmax, max relative error of a head.
    const CPU_TOL: f64 = 0.02;

    /// The container's entries by name: dtype, dims and the raw bytes.
    struct Container(HashMap<String, (u8, Vec<usize>, Vec<u8>)>);

    impl Container {
        fn read(path: &str) -> Container {
            let b = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
            assert_eq!(&b[..4], b"I2LR", "{path}: magic");
            let u32_at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as usize;
            assert_eq!(u32_at(4), 1, "{path}: version");
            let n = u32_at(8);
            let mut o = 12;
            let mut m = HashMap::new();
            for _ in 0..n {
                let len = u16::from_le_bytes([b[o], b[o + 1]]) as usize;
                let name = String::from_utf8(b[o + 2..o + 2 + len].to_vec()).unwrap();
                o += 2 + len;
                let (dtype, rank) = (b[o], b[o + 1] as usize);
                o += 2;
                let dims: Vec<usize> = (0..rank).map(|i| u32_at(o + 4 * i)).collect();
                o += 4 * rank;
                let elem = if dtype == 0 { 2 } else { 4 };
                let bytes = dims.iter().product::<usize>() * elem;
                m.insert(name, (dtype, dims, b[o..o + bytes].to_vec()));
                o += bytes;
            }
            assert_eq!(o, b.len(), "{path}: trailing bytes");
            Container(m)
        }

        fn get(&self, name: &str, dtype: u8) -> &(u8, Vec<usize>, Vec<u8>) {
            let e = self.0.get(name).unwrap_or_else(|| panic!("the container has no entry {name}"));
            assert_eq!(e.0, dtype, "{name}: dtype");
            e
        }

        fn has(&self, name: &str) -> bool {
            self.0.contains_key(name)
        }

        /// A bf16 entry's bits, its element count checked against `n`.
        fn bf16(&self, name: &str, n: usize) -> Vec<u16> {
            let e = self.get(name, 0);
            assert_eq!(e.1.iter().product::<usize>(), n, "{name}: {:?} elements", e.1);
            e.2.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
        }

        fn i32s(&self, name: &str) -> Vec<i32> {
            self.get(name, 2).2.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect()
        }
    }

    /// bf16 distance in representations of the same sign, the sum of both sides across zero.
    fn ulps(g: u16, w: u16) -> u32 {
        let (gi, wi) = (g as i32, w as i32);
        if (gi ^ wi) & 0x8000 == 0 {
            (gi - wi).unsigned_abs()
        } else {
            ((gi & 0x7fff) + (wi & 0x7fff)) as u32
        }
    }

    /// (elements that differ, the largest difference in ulps); +0 and -0 are the same value (the oracle's `round(x / 2^e) 2^e` gives -0
    /// where the int8 store holds 0).
    fn bit_diff(got: &[u16], want: &[u16]) -> (usize, u32) {
        assert_eq!(got.len(), want.len());
        let mut diff = 0;
        let mut worst = 0;
        for (&g, &w) in got.iter().zip(want) {
            if g != w && !(g & 0x7fff == 0 && w & 0x7fff == 0) {
                diff += 1;
                worst = worst.max(ulps(g, w));
            }
        }
        (diff, worst)
    }

    /// Per query head over all rows of `got` (`[rows][Q_ROW]`): (max |got - want| / max |want|, cosine).
    fn head_errors(got: &[u16], want: &[u16]) -> Vec<(f64, f64)> {
        assert_eq!(got.len(), want.len());
        (0..N_Q_HEADS)
            .map(|h| {
                let (mut me, mut mw, mut dot, mut gg, mut ww) = (0f64, 0f64, 0f64, 0f64, 0f64);
                for r in 0..got.len() / Q_ROW {
                    for i in r * Q_ROW + h * 128..r * Q_ROW + (h + 1) * 128 {
                        let (g, w) = (bf16_to_f32(got[i]) as f64, bf16_to_f32(want[i]) as f64);
                        me = me.max((g - w).abs());
                        mw = mw.max(w.abs());
                        dot += g * w;
                        gg += g * g;
                        ww += w * w;
                    }
                }
                (me / mw.max(1e-30), dot / (gg.sqrt() * ww.sqrt()).max(1e-300))
            })
            .collect()
    }

    /// The results of one layer visit over the 16 rows, from the oracle (the fixture) or from an implementation under test.
    struct Ops {
        /// `[16][nq * 128]`.
        q_hat: Vec<u16>,
        /// Per row the bias table by key, `[16][nq * 1024]`; the fixture stores it for some P0 only.
        bias: Option<Vec<u16>>,
        /// `[16][K heads | V heads]`, before the int8 pages.
        kv_hat: Vec<u16>,
        /// Global: K then V as the int8 pages hold them, `[16][kv_dim]` each.
        kv8: Option<(Vec<u16>, Vec<u16>)>,
        /// The gated attention output `[16][Q_ROW]` (P0 = 0 only).
        out: Option<Vec<u16>>,
    }

    /// The oracle's results and its exact-softmax output.
    struct Fixture {
        ops: Ops,
        out_exact: Option<Vec<u16>>,
    }

    fn concat(parts: impl Iterator<Item = Vec<u16>>) -> Vec<u16> {
        parts.flatten().collect()
    }

    /// The weights and the 16 input rows of a case (`l0` or `g11`).
    fn inputs(c: &Container, pre: &str, kind: LayerKind) -> (RefWeights, Vec<RowIn>) {
        let w = RefWeights {
            shape: SHAPE,
            kind,
            q_scale: c.bf16(&format!("{pre}.w.q_scale"), Q_ROW),
            r_scale: c.bf16(&format!("{pre}.w.r_scale"), N_Q_HEADS * D_REL),
            rel_proj: c.bf16(&format!("{pre}.w.rel_proj"), D_REL * REL_EXTENT),
            k_conv: c.bf16(&format!("{pre}.w.k_conv"), 4 * KVD),
            v_conv: c.bf16(&format!("{pre}.w.v_conv"), 4 * KVD),
        };
        let x = |n: &str, cols: usize| c.bf16(&format!("{pre}.x.{n}"), TOKENS * cols);
        let (q, r, gate, sink, k, v) =
            (x("q", Q_ROW), x("r", N_Q_HEADS * D_REL), x("gate", Q_ROW), x("sink", N_Q_HEADS), x("k", KVD), x("v", KVD));
        let glb = kind == LayerKind::Global;
        let dyn_cols = N_KV_HEADS * 4;
        let (dk, dv) = if glb { (x("dyn_k", dyn_cols), x("dyn_v", dyn_cols)) } else { (vec![0; TOKENS * dyn_cols], vec![0; TOKENS * dyn_cols]) };
        let row = |m: &[u16], cols: usize, t: usize| m[t * cols..(t + 1) * cols].to_vec();
        let rows = (0..TOKENS)
            .map(|t| RowIn {
                q: row(&q, Q_ROW, t),
                r: row(&r, N_Q_HEADS * D_REL, t),
                gate: row(&gate, Q_ROW, t),
                sink: row(&sink, N_Q_HEADS, t),
                k: row(&k, KVD, t),
                v: row(&v, KVD, t),
                dyn_k: row(&dk, dyn_cols, t),
                dyn_v: row(&dv, dyn_cols, t),
            })
            .collect();
        (w, rows)
    }

    /// The oracle's results at position offset `p0`.
    fn fixture(c: &Container, pre: &str, kind: LayerKind, p0: usize) -> Fixture {
        let n = |what: &str| format!("{pre}.p{p0}.{what}");
        let q_hat = c.bf16(&n("q_hat"), TOKENS * Q_ROW);
        let bias = c.has(&n("bias")).then(|| {
            let by_distance = c.bf16(&n("bias"), TOKENS * N_Q_HEADS * REL_EXTENT);
            concat((0..TOKENS).map(|t| {
                bias_table_by_key(&by_distance[t * N_Q_HEADS * REL_EXTENT..(t + 1) * N_Q_HEADS * REL_EXTENT], p0 + t)
            }))
        });
        let (k_hat, v_hat) = (c.bf16(&n("k_hat"), TOKENS * KVD), c.bf16(&n("v_hat"), TOKENS * KVD));
        let kv_hat = concat((0..TOKENS).map(|t| [&k_hat[t * KVD..(t + 1) * KVD], &v_hat[t * KVD..(t + 1) * KVD]].concat()));
        let kv8 = (kind == LayerKind::Global).then(|| (c.bf16(&n("k_rt"), TOKENS * KVD), c.bf16(&n("v_rt"), TOKENS * KVD)));
        let (out, out_exact) = if p0 == 0 {
            (Some(c.bf16(&n("out_emul"), TOKENS * Q_ROW)), Some(c.bf16(&n("out_exact"), TOKENS * Q_ROW)))
        } else {
            (None, None)
        };
        Fixture { ops: Ops { q_hat, bias, kv_hat, kv8, out }, out_exact }
    }

    /// The CPU reference's results for the 16 rows at positions `p0..p0 + 16` of one segment, from a zero conv state. At P0 = 0 the
    /// attention is the reference's f64 one (a fresh slot holds exactly the oracle's positions); at P0 > 0 the reference has no
    /// earlier positions to attend to, so only the prologue runs.
    fn cpu_ops(w: &RefWeights, xs: &[RowIn], p0: usize) -> Ops {
        let glb = w.kind == LayerKind::Global;
        let mut slot = RefSlot::for_shape(SHAPE, w.kind, glb);
        let outs: Vec<RowOut> = if p0 == 0 {
            xs.iter().enumerate().map(|(p, x)| slot.push(w, x, p)).collect()
        } else {
            let zero = vec![0u16; KV_ROW];
            let mut raw: Vec<Vec<u16>> = Vec::new();
            let mut outs = Vec::new();
            for (t, x) in xs.iter().enumerate() {
                let hist: Vec<&[u16]> = (0..3)
                    .map(|i| {
                        let b = t as isize - 3 + i as isize;
                        if b < 0 {
                            &zero[..]
                        } else {
                            &raw[b as usize][..]
                        }
                    })
                    .collect();
                let o = prologue_row(w, x, [hist[0], hist[1], hist[2]], p0 + t);
                raw.push(o.rec.clone());
                outs.push(o);
            }
            outs
        };
        let kv8 = glb.then(|| {
            let deq = |bytes: &dyn Fn(&RowOut) -> &Vec<u8>, exp0: usize| {
                concat(outs.iter().map(|o| {
                    let e = &o.page.as_ref().unwrap().2;
                    let b = bytes(o);
                    (0..KVD).map(|c| f32_to_bf16(kv8::value(b[c], e[exp0 + c / 128]))).collect::<Vec<u16>>()
                }))
            };
            (deq(&|o| &o.page.as_ref().unwrap().0, 0), deq(&|o| &o.page.as_ref().unwrap().1, N_KV_HEADS))
        });
        let out = (p0 == 0).then(|| {
            concat(
                outs.iter().zip(xs).enumerate().map(|(p, (o, x))| {
                    slot.attend(w, o, x, p).iter().map(|&v| f32_to_bf16(v as f32)).collect::<Vec<u16>>()
                }),
            )
        });
        Ops {
            q_hat: concat(outs.iter().map(|o| o.q_hat.clone())),
            bias: Some(concat(outs.iter().enumerate().map(|(t, o)| bias_table_by_key(&bias_table(&o.r_hat, &w.rel_proj), p0 + t)))),
            kv_hat: concat(outs.iter().map(|o| o.kv_hat.clone())),
            kv8,
            out,
        }
    }

    /// The kernels' results for the same rows (slot 0, one call, zero ring and pages). At P0 > 0 only the prologue runs.
    #[cfg(not(gb_no_cuda))]
    fn kernel_ops(w: &RefWeights, xs: &[RowIn], p0: usize, st: &gb_cuda::Stream) -> Ops {
        use gb_cuda::attention::BlockTable;
        use gb_cuda::DevBuf;
        let kind = w.kind;
        let glb = kind == LayerKind::Global;
        let up = |v: &Vec<u16>| DevBuf::from_slice(v).unwrap();
        let wd = [up(&w.q_scale), up(&w.r_scale), up(&w.rel_proj), up(&w.k_conv), up(&w.v_conv)];
        let lw = LayerWeights { kind, q_scale: &wd[0], r_scale: &wd[1], rel_proj: &wd[2], k_conv: &wd[3], v_conv: &wd[4] };
        let conv = ConvState::with_shape(SHAPE, 1).unwrap();
        let ring = Ring::new_for(SHAPE, 1).unwrap();
        // two physical pages hold the 16 positions (a boundary may fall between them); the logical pages before are never read
        let pages = PagedKv::new(SHAPE, 2).unwrap();
        let (first, last) = (p0 / PAGE_TOKENS, (p0 + TOKENS - 1) / PAGE_TOKENS);
        let mut tab = vec![0u32; last + 1];
        tab[last] = (last != first) as u32;
        let table = BlockTable::from_host(&[tab.clone()], last + 1).unwrap();
        let mut scratch = Scratch::with_shape(SHAPE, TOKENS, 4096).unwrap();
        let mut rws = Rows::with_capacity(TOKENS).unwrap();
        let mut rec = DevBuf::zeroed(TOKENS * KV_ROW * 2).unwrap();
        let col = |f: &dyn Fn(&RowIn) -> &Vec<u16>| concat(xs.iter().map(|x| f(x).clone()));
        let bufs = [
            up(&col(&|x| &x.q)),
            up(&col(&|x| &x.r)),
            up(&col(&|x| &x.gate)),
            up(&col(&|x| &x.sink)),
            up(&col(&|x| &x.k)),
            up(&col(&|x| &x.v)),
            up(&col(&|x| &x.dyn_k)),
            up(&col(&|x| &x.dyn_v)),
        ];
        let proj = Proj {
            q: Mat::dense(&bufs[0], Q_ROW),
            r: Mat::dense(&bufs[1], N_Q_HEADS * D_REL),
            gate: Mat::dense(&bufs[2], Q_ROW),
            sink: Mat::dense(&bufs[3], N_Q_HEADS),
            k: Mat::dense(&bufs[4], KVD),
            v: Mat::dense(&bufs[5], KVD),
            dyn_k: glb.then(|| Mat::dense(&bufs[6], N_KV_HEADS * 4)),
            dyn_v: glb.then(|| Mat::dense(&bufs[7], N_KV_HEADS * 4)),
        };
        let pos: Vec<i32> = (p0 as i32..(p0 + TOKENS) as i32).collect();
        rws.upload_for(SHAPE, &[0; TOKENS], &pos, st).unwrap();
        let mut out = DevBuf::zeroed(TOKENS * Q_ROW * 2).unwrap();
        {
            let kvr = if glb { Kv::Paged(&pages, &table) } else { Kv::Local(&ring) };
            prologue(&lw, &proj, &rws, &conv, &kvr, &mut scratch, &mut rec, st).unwrap();
            if p0 == 0 {
                attention(&proj, &rws, &kvr, &mut scratch, None, &mut out, Q_ROW, st).unwrap();
            }
        }
        st.sync().unwrap();
        let q_hat = scratch.q_hat().to_vec::<u16>().unwrap()[..TOKENS * Q_ROW].to_vec();
        let bias = scratch.bias().to_vec::<u16>().unwrap()[..TOKENS * N_Q_HEADS * REL_EXTENT].to_vec();
        let kv_hat = scratch.kv_hat().to_vec::<u16>().unwrap()[..TOKENS * KV_ROW].to_vec();
        let kv8 = glb.then(|| {
            // page `phys`: [256 tokens][nkv][128] int8, then [256][nkv] exponent bytes
            let deq = |pool: &DevBuf| {
                let b = pool.to_vec::<u8>().unwrap();
                let mut r = vec![0u16; TOKENS * KVD];
                for t in 0..TOKENS {
                    let tok = p0 + t;
                    let base = tab[tok / PAGE_TOKENS] as usize * SHAPE.page_bytes();
                    let slot = tok % PAGE_TOKENS;
                    for h in 0..N_KV_HEADS {
                        let e = b[base + SHAPE.page_exp_offset() + slot * N_KV_HEADS + h] as i8;
                        for d in 0..128 {
                            let q = b[base + (slot * N_KV_HEADS + h) * 128 + d];
                            r[t * KVD + h * 128 + d] = f32_to_bf16(kv8::value(q, e));
                        }
                    }
                }
                r
            };
            (deq(&pages.k), deq(&pages.v))
        });
        let out = (p0 == 0).then(|| out.to_vec::<u16>().unwrap());
        Ops { q_hat, bias: Some(bias), kv_hat, kv8, out }
    }

    /// One op: print the counts, assert the thresholds.
    fn op(label: &str, case: &str, p0: usize, name: &str, got: &[u16], want: &[u16]) {
        let (diff, worst) = bit_diff(got, want);
        eprintln!("{label} {case} P0={p0} {name}: {diff} of {} elements differ, max {worst} ulp", got.len());
        assert!(
            diff * OP_DIFF_ONE_IN <= got.len() && worst <= OP_MAX_ULP,
            "{label} {case} P0={p0} {name}: {diff} of {} differ, max {worst} ulp",
            got.len()
        );
    }

    /// The ops of `got` against the oracle's `fx`, and the attention against the exact softmax.
    fn report(label: &str, case: &str, kind: LayerKind, p0: usize, got: &Ops, fx: &Fixture) {
        op(label, case, p0, "q_hat", &got.q_hat, &fx.ops.q_hat);
        if let (Some(g), Some(w)) = (&got.bias, &fx.ops.bias) {
            op(label, case, p0, "bias (r_hat)", g, w);
        }
        op(label, case, p0, "kv_hat", &got.kv_hat, &fx.ops.kv_hat);
        if let (Some((gk, gv)), Some((wk, wv))) = (&got.kv8, &fx.ops.kv8) {
            op(label, case, p0, "k int8", gk, wk);
            op(label, case, p0, "v int8", gv, wv);
        }
        if let (Some(g), Some(emul), Some(exact)) = (&got.out, &fx.ops.out, &fx.out_exact) {
            let (diff, worst) = bit_diff(g, emul);
            let heads = head_errors(g, exact);
            let rel = heads.iter().map(|h| h.0).fold(0f64, f64::max);
            let cos = heads.iter().map(|h| h.1).fold(1f64, f64::min);
            eprintln!(
                "{label} {case} P0={p0} attention: {diff} of {} elements differ from out_emul, max {worst} ulp; vs out_exact: max-rel error {rel:.3e}, min cosine {cos:.7}",
                g.len()
            );
            eprintln!(
                "{label} {case} P0={p0} attention per head (max-rel, cosine): {}",
                heads.iter().map(|h| format!("{:.2e}/{:.6}", h.0, h.1)).collect::<Vec<_>>().join(" ")
            );
            if label == "cpu" {
                assert!(rel < CPU_TOL, "cpu {case}: max rel error {rel:.3e} against the exact softmax");
            } else {
                let (tol, min_cos) = if kind == LayerKind::Global { GLOBAL_TOL } else { LOCAL_TOL };
                assert!(rel < tol && cos > min_cos, "{label} {case}: max rel error {rel:.3e}, cosine {cos:.7}");
                // the kernel against the oracle's emulation of its own structure (bf16 P, chunks of tiles): nearly every bit equal, and no
                // element off by more than one bf16 ulp of its head's largest output (a near-zero output moves many ulps of itself when a sum
                // of terms of both signs differs in its last fp32 bits)
                let rel_emul = head_errors(g, emul).iter().map(|h| h.0).fold(0f64, f64::max);
                eprintln!("{label} {case} P0={p0} attention vs out_emul: max error {rel_emul:.3e} of the head's largest output");
                assert!(
                    diff * ATTN_DIFF_ONE_IN <= g.len() && rel_emul < ATTN_EMUL_REL,
                    "{label} {case}: {diff} of {} attention outputs differ from out_emul (max {worst} ulp), head-scaled error {rel_emul:.3e}",
                    g.len()
                );
            }
        }
    }

    #[test]
    fn real_tensors_global_layer_11_and_local_layer_0_per_op() {
        let Ok(path) = std::env::var("I2L_ATTN_REAL") else {
            eprintln!("I2L_ATTN_REAL is unset: skipping");
            return;
        };
        let c = Container::read(&path);
        let p0s: Vec<usize> = c.i32s("meta.p0s").iter().map(|&p| p as usize).collect();
        #[cfg(not(gb_no_cuda))]
        let st = gb_cuda::device_available().then(|| gb_cuda::Stream::new().unwrap());
        #[cfg(not(gb_no_cuda))]
        if st.is_none() {
            eprintln!("no CUDA device: the kernel part skips");
        }
        for (pre, kind) in [("l0", LayerKind::Local), ("g11", LayerKind::Global)] {
            let (w, xs) = inputs(&c, pre, kind);
            for &p0 in &p0s {
                let fx = fixture(&c, pre, kind, p0);
                report("cpu", pre, kind, p0, &cpu_ops(&w, &xs, p0), &fx);
                #[cfg(not(gb_no_cuda))]
                if let Some(st) = &st {
                    report("gpu", pre, kind, p0, &kernel_ops(&w, &xs, p0, st), &fx);
                }
            }
        }
    }
}
