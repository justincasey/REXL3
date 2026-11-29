//! The Inkling 2 attention of one rank (csrc/inkling2_attn.cu, gb_cuda::inkling2_attn) against its CPU reference
//! (gb_cuda::inkling2_attn_ref) on seeded synthetic weights and rows, local and global layers:
//!
//! * the prologue (conv, clips, value norm, log scaling, bias tables, int8 pages) equals the CPU's fp32 transcription bit for bit;
//! * the attention is within tolerance of the f64 attention, from position 0 through ring wraparound, past 1,024 (the bias edge)
//!   and past the log-scaling floor (128,000 at the Small, 8,192 at the Mini);
//! * bits do not depend on the call: chunked prefill == whole prefill == serial decode, other slots' rows as neighbours, the row
//!   block size, partial vs fold mode, verify windows with rejected rows then the conv commit == serial replay, graph == eager;
//! * golden hashes (`testdata/gpu/golden_inkling2_attn.txt` at the Small, `testdata/gpu/golden_inkling2_loop_attn.txt` at the Mini;
//!   `REXL3_GOLDEN_OUT=<file>` writes a new one instead of comparing);
//! * the whole battery runs at `Shape::SMALL` (tests `small::*`) and at `Shape::MINI` (`mini::*`); the Mini adds the per-visit
//!   state of the 48-visit loop schedule and its int8 page size.
//!
//! GPU tests skip when there is no device. The benchmark is `#[ignore]`:
//!     cargo test --release -p gb-cuda --test inkling2_attn bench -- --ignored --nocapture
#![cfg(not(gb_no_cuda))]

mod common;

/// The battery of tests at one `Shape`: a module `$m` with the shape `$shape` and the golden file `$golden` (relative to the repo).
macro_rules! battery {
    ($m:ident, $shape:expr, $golden:expr) => {
mod $m {
use super::common::{self, Rng};
use gb_cuda::attention::BlockTable;
use gb_cuda::graph::Graph;
use gb_cuda::inkling2_attn::*;
use gb_cuda::inkling2_attn_ref::*;
use gb_cuda::nemotron_attn::NemoKv;
use gb_cuda::num::{bf16_to_f32, f32_to_bf16};
use gb_cuda::{device_available, DevBuf, Stream};

const SHAPE: Shape = $shape;
// the Small's constants of `gb_cuda::inkling2_attn`, shadowed by this shape's
const N_Q_HEADS: usize = SHAPE.nq;
const N_KV_HEADS: usize = SHAPE.nkv;
const Q_ROW: usize = SHAPE.q_row();
const KV_ROW: usize = SHAPE.kv_row();
const KVD: usize = SHAPE.kv_dim();
const SLOT_BYTES: usize = SHAPE.slot_bytes();
/// The two row block sizes of the shape's kernels.
const RBS: [usize; 2] = SHAPE.row_blocks();
/// The position where the log scaling starts (`n_floor`).
const FLOOR: usize = SHAPE.log_floor as usize;

/// One fused projection row: q | r | gate | sink (the columns a fused GEMM would give), so the kernels read strided rows.
const QW: usize = Q_ROW + N_Q_HEADS * D_REL + Q_ROW + N_Q_HEADS;
/// The output's row stride: wider than its 1,536 columns, as inside a larger buffer.
const OUT_LD: usize = Q_ROW + 64;

fn gpu() -> Option<Stream> {
    if !device_available() {
        // `REXL3_REQUIRE_GPU=1` (set by every gate run): a missing device fails the test instead of passing it by not running
        assert!(std::env::var("REXL3_REQUIRE_GPU").as_deref() != Ok("1"), "REXL3_REQUIRE_GPU=1 and no CUDA device");
        eprintln!("no CUDA device: skipping");
        return None;
    }
    Some(Stream::new().unwrap())
}

fn mix(a: u64, b: u64) -> u64 {
    let mut r = Rng(a ^ b.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    r.next_u64()
}

fn bfv(g: &mut Rng, n: usize, lo: f32, hi: f32) -> Vec<u16> {
    (0..n).map(|_| f32_to_bf16(g.uniform(lo, hi))).collect()
}

fn weights(kind: LayerKind, seed: u64) -> RefWeights {
    let mut g = Rng(seed);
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

/// The projection outputs of `slot`'s row at `pos`; `variant` != 0 gives another row at the same place (a rejected draft).
fn row_in(kind: LayerKind, seed: u64, slot: usize, pos: usize, variant: u64) -> RowIn {
    let mut g = Rng(mix(mix(seed, slot as u64 + 1), ((pos as u64) << 8) | variant));
    let amp = [0.4f32, 1.0, 3.0][(g.next_u64() % 3) as usize]; // below, around and above the clip thresholds
    RowIn {
        q: bfv(&mut g, Q_ROW, -amp, amp),
        r: bfv(&mut g, N_Q_HEADS * D_REL, -2.0 * amp, 2.0 * amp),
        gate: bfv(&mut g, Q_ROW, -3.0, 3.0),
        sink: bfv(&mut g, N_Q_HEADS, -2.0, 8.0),
        k: bfv(&mut g, KVD, -3.0, 3.0),
        v: bfv(&mut g, KVD, -3.0, 3.0),
        dyn_k: if kind == LayerKind::Global { bfv(&mut g, N_KV_HEADS * 4, -0.5, 0.5) } else { Vec::new() },
        dyn_v: if kind == LayerKind::Global { bfv(&mut g, N_KV_HEADS * 4, -0.5, 0.5) } else { Vec::new() },
    }
}

/// A row of a step: (slot, position, variant).
type R = (usize, usize, u64);

fn seg(slot: usize, from: usize, n: usize) -> Vec<R> {
    (from..from + n).map(|p| (slot, p, 0)).collect()
}

struct StepIn {
    fused: DevBuf,
    k: DevBuf,
    v: DevBuf,
    dk: DevBuf,
    dv: DevBuf,
}

#[derive(Clone, Default)]
struct RunOpt {
    mode: Option<Mode>,
    rb: Option<usize>,
    no_attn: bool,
    keep: Option<Vec<i32>>,
}

/// The int8 pages of one global layer: the Small keeps the Nemotron pool type (`Kv::Global`), the Mini the shape-generic one.
enum Pool {
    Nemo(NemoKv),
    Paged(PagedKv),
}

impl Pool {
    fn new(blocks: usize) -> Self {
        if SHAPE == Shape::SMALL {
            Pool::Nemo(new_global_kv(blocks).unwrap())
        } else {
            Pool::Paged(PagedKv::new(SHAPE, blocks).unwrap())
        }
    }

    fn k(&self) -> &DevBuf {
        match self {
            Pool::Nemo(p) => &p.k,
            Pool::Paged(p) => &p.k,
        }
    }

    fn v(&self) -> &DevBuf {
        match self {
            Pool::Nemo(p) => &p.v,
            Pool::Paged(p) => &p.v,
        }
    }

    fn k_mut(&mut self) -> &mut DevBuf {
        match self {
            Pool::Nemo(p) => &mut p.k,
            Pool::Paged(p) => &mut p.k,
        }
    }

    fn v_mut(&mut self) -> &mut DevBuf {
        match self {
            Pool::Nemo(p) => &mut p.v,
            Pool::Paged(p) => &mut p.v,
        }
    }

    fn n_blocks(&self) -> usize {
        match self {
            Pool::Nemo(p) => p.n_blocks,
            Pool::Paged(p) => p.n_blocks,
        }
    }

    fn kv<'a>(&'a self, t: &'a BlockTable) -> Kv<'a> {
        match self {
            Pool::Nemo(p) => Kv::Global(p, t),
            Pool::Paged(p) => Kv::Paged(p, t),
        }
    }
}

/// A layer's weights on the device: q_scale, r_scale, rel_proj, k_conv, v_conv.
fn upload_weights(w: &RefWeights) -> [DevBuf; 5] {
    let up = |v: &Vec<u16>| DevBuf::from_slice(v).unwrap();
    [up(&w.q_scale), up(&w.r_scale), up(&w.rel_proj), up(&w.k_conv), up(&w.v_conv)]
}

fn lw_of(kind: LayerKind, wd: &[DevBuf; 5]) -> LayerWeights<'_> {
    LayerWeights { kind, q_scale: &wd[0], r_scale: &wd[1], rel_proj: &wd[2], k_conv: &wd[3], v_conv: &wd[4] }
}

/// The device inputs of a step's rows (the rows of `row_in(kind, seed, ..)`).
fn step_in(kind: LayerKind, seed: u64, rows: &[R]) -> StepIn {
    let n = rows.len();
    let dyn_n = N_KV_HEADS * 4;
    let (mut fused, mut k, mut v, mut dk, mut dv) = (Vec::with_capacity(n * QW), vec![], vec![], vec![], vec![]);
    for &(s, p, var) in rows {
        let x = row_in(kind, seed, s, p, var);
        fused.extend(&x.q);
        fused.extend(&x.r);
        fused.extend(&x.gate);
        fused.extend(&x.sink);
        k.extend(&x.k);
        v.extend(&x.v);
        dk.extend(if x.dyn_k.is_empty() { vec![0u16; dyn_n] } else { x.dyn_k.clone() });
        dv.extend(if x.dyn_v.is_empty() { vec![0u16; dyn_n] } else { x.dyn_v.clone() });
    }
    let up = |v: &Vec<u16>| DevBuf::from_slice(v).unwrap();
    StepIn { fused: up(&fused), k: up(&k), v: up(&v), dk: up(&dk), dv: up(&dv) }
}

fn proj_of(kind: LayerKind, s: &StepIn) -> Proj<'_> {
    let glb = kind == LayerKind::Global;
    Proj {
        q: Mat::new(&s.fused, 0, QW),
        r: Mat::new(&s.fused, Q_ROW, QW),
        gate: Mat::new(&s.fused, Q_ROW + N_Q_HEADS * D_REL, QW),
        sink: Mat::new(&s.fused, 2 * Q_ROW + N_Q_HEADS * D_REL, QW),
        k: Mat::dense(&s.k, KVD),
        v: Mat::dense(&s.v, KVD),
        dyn_k: glb.then(|| Mat::dense(&s.dk, N_KV_HEADS * 4)),
        dyn_v: glb.then(|| Mat::dense(&s.dv, N_KV_HEADS * 4)),
    }
}

/// One layer of one rank on the device, its state for `slots` slots.
struct Gpu {
    kind: LayerKind,
    seed: u64,
    wd: [DevBuf; 5],
    conv: ConvState,
    ring: Option<Ring>,
    kv: Option<(Pool, BlockTable)>,
    scratch: Scratch,
    rows: Rows,
    rec: DevBuf,
    st: Stream,
}

impl Gpu {
    fn new(kind: LayerKind, seed: u64, slots: usize, max_ctx: usize, max_rows: usize, part_cap: usize, st: Stream) -> Self {
        let w = weights(kind, seed);
        let wd = upload_weights(&w);
        let (ring, kv) = match kind {
            LayerKind::Local => (Some(Ring::new_for(SHAPE, slots).unwrap()), None),
            LayerKind::Global => {
                // the pages of every slot in a shuffled order, so a row's page is found only through the table
                let per = max_ctx.div_ceil(PAGE_TOKENS);
                let mut ids: Vec<u32> = (0..(slots * per) as u32).collect();
                let mut g = Rng(seed ^ 0xBEEF);
                for i in (1..ids.len()).rev() {
                    ids.swap(i, (g.next_u64() % (i as u64 + 1)) as usize);
                }
                let lists: Vec<Vec<u32>> = (0..slots).map(|s| ids[s * per..(s + 1) * per].to_vec()).collect();
                let mut kv = Pool::new(slots * per);
                // zeroed, so the never-written tail of a last page hashes the same in every run
                kv.k_mut().memset_async(0, &st).unwrap();
                kv.v_mut().memset_async(0, &st).unwrap();
                (None, Some((kv, BlockTable::from_host(&lists, per).unwrap())))
            }
        };
        Gpu {
            kind,
            seed,
            wd,
            conv: ConvState::with_shape(SHAPE, slots).unwrap(),
            ring,
            kv,
            scratch: Scratch::with_shape(SHAPE, max_rows, part_cap).unwrap(),
            rows: Rows::with_capacity(max_rows).unwrap(),
            rec: DevBuf::zeroed(max_rows * KV_ROW * 2).unwrap(),
            st,
        }
    }

    fn inputs(&self, rows: &[R]) -> StepIn {
        step_in(self.kind, self.seed, rows)
    }

    fn proj<'a>(&self, s: &'a StepIn) -> Proj<'a> {
        proj_of(self.kind, s)
    }

    fn lw(&self) -> LayerWeights<'_> {
        lw_of(self.kind, &self.wd)
    }

    fn upload_rows(&mut self, rows: &[R], rb: Option<usize>) {
        let slots: Vec<i32> = rows.iter().map(|r| r.0 as i32).collect();
        let pos: Vec<i32> = rows.iter().map(|r| r.1 as i32).collect();
        self.rows.upload_rb(&slots, &pos, rb.unwrap_or(SHAPE.default_rb(rows.len())), &self.st).unwrap();
    }

    /// Enqueues prologue, attention and the ring write for the uploaded rows (no host work: what a graph captures).
    fn launch(&mut self, inp: &StepIn, mode: Option<Mode>, attn: bool, out: &mut DevBuf) {
        let p = self.proj(inp);
        let lw = LayerWeights {
            kind: self.kind,
            q_scale: &self.wd[0],
            r_scale: &self.wd[1],
            rel_proj: &self.wd[2],
            k_conv: &self.wd[3],
            v_conv: &self.wd[4],
        };
        {
            let kv = match (&self.ring, &self.kv) {
                (Some(r), _) => Kv::Local(r),
                (_, Some((kv, t))) => kv.kv(t),
                _ => unreachable!(),
            };
            prologue(&lw, &p, &self.rows, &self.conv, &kv, &mut self.scratch, &mut self.rec, &self.st).unwrap();
            if attn {
                attention(&p, &self.rows, &kv, &mut self.scratch, mode, out, OUT_LD, &self.st).unwrap();
            }
        }
        if let Some(ring) = self.ring.as_mut() {
            ring_write(&self.rows, &self.scratch, ring, &self.st).unwrap();
        }
    }

    /// One step: the rows' prologue, attention (unless `no_attn`), the ring write and the conv commit. Returns the output rows,
    /// `[n][1536]` bf16 (empty without attention).
    fn run(&mut self, rows: &[R], o: &RunOpt) -> Vec<u16> {
        let n = rows.len();
        let inp = self.inputs(rows);
        self.upload_rows(rows, o.rb);
        let mut out = DevBuf::zeroed(n * OUT_LD * 2).unwrap();
        self.launch(&inp, o.mode, !o.no_attn, &mut out);
        let keep = o.keep.as_ref().map(|k| DevBuf::from_slice(k).unwrap());
        conv_commit(&self.rows, &self.rec, keep.as_ref(), &mut self.conv, &self.st).unwrap();
        self.st.sync().unwrap();
        if o.no_attn {
            return Vec::new();
        }
        let all = out.to_vec::<u16>().unwrap();
        (0..n).flat_map(|r| all[r * OUT_LD..r * OUT_LD + Q_ROW].to_vec()).collect()
    }

    /// A long history for `slot`: rows `from..to` in prefill chunks of 4,096 without attention.
    fn fill(&mut self, slot: usize, from: usize, to: usize) {
        let mut p = from;
        while p < to {
            let n = (to - p).min(4096).min(self.rows.capacity());
            self.run(&seg(slot, p, n), &RunOpt { no_attn: true, ..Default::default() });
            p += n;
        }
    }

    /// The layer's state bytes for comparing two worlds: conv state, ring (local) or pages (global).
    fn state(&self) -> (Vec<u8>, Vec<u8>) {
        let conv = self.conv.buf.to_vec::<u8>().unwrap();
        let kv = match (&self.ring, &self.kv) {
            (Some(r), _) => r.buf.to_vec::<u8>().unwrap(),
            (_, Some((kv, _))) => {
                let mut b = kv.k().to_vec::<u8>().unwrap();
                b.extend(kv.v().to_vec::<u8>().unwrap());
                b
            }
            _ => unreachable!(),
        };
        (conv, kv)
    }
}

/// The CPU side of the same layer: one reference slot a slot.
struct Cpu {
    kind: LayerKind,
    seed: u64,
    w: RefWeights,
    slots: Vec<RefSlot>,
}

impl Cpu {
    fn new(kind: LayerKind, seed: u64, slots: usize) -> Self {
        Cpu { kind, seed, w: weights(kind, seed), slots: (0..slots).map(|_| RefSlot::for_shape(SHAPE, kind, true)).collect() }
    }

    /// Pushes the rows (rows past a slot's length are a resumed position after rejected ones: truncated first).
    fn push(&mut self, rows: &[R]) -> Vec<(RowIn, RowOut)> {
        rows.iter()
            .map(|&(s, p, var)| {
                let x = row_in(self.kind, self.seed, s, p, var);
                self.slots[s].truncate(p);
                let o = self.slots[s].push(&self.w, &x, p);
                (x, o)
            })
            .collect()
    }

    fn fill(&mut self, slot: usize, from: usize, to: usize) {
        for p in from..to {
            self.push(&[(slot, p, 0)]);
        }
    }
}

/// (max |got - want| / max |want|, cosine) over one output row.
fn row_err(got: &[u16], want: &[f64]) -> (f64, f64) {
    let (mut me, mut mw, mut dot, mut gg, mut ww) = (0f64, 0f64, 0f64, 0f64, 0f64);
    for (&g, &w) in got.iter().zip(want) {
        let g = bf16_to_f32(g) as f64;
        me = me.max((g - w).abs());
        mw = mw.max(w.abs());
        dot += g * w;
        gg += g * g;
        ww += w * w;
    }
    (me / mw.max(1e-30), dot / (gg.sqrt() * ww.sqrt()).max(1e-300))
}

/// The tolerance of the kernel against the f64 attention (bf16 P per tile, fp32 sums, ex2.approx), relative to the row's largest
/// output, and the cosine floor.
const TOL_MAX_REL: f64 = 0.02;
const TOL_COS: f64 = 0.9999;

fn assert_bits(what: &str, got: &[u16], want: &[u16]) {
    assert_eq!(got.len(), want.len(), "{what}: lengths");
    if let Some(i) = got.iter().zip(want).position(|(a, b)| a != b) {
        let n = got.iter().zip(want).filter(|(a, b)| a != b).count();
        panic!(
            "{what}: {n} of {} differ, first at {i}: {:#06x} vs {:#06x}",
            got.len(),
            got[i],
            want[i]
        );
    }
}

fn kinds() -> [LayerKind; 2] {
    [LayerKind::Local, LayerKind::Global]
}

// ---------------------------------------------------------------------------------------------------- prologue

#[test]
fn prologue_matches_the_cpu_transcription_bit_for_bit() {
    let Some(st) = gpu() else { return };
    let mut st = Some(st);
    for kind in kinds() {
        let mut g = Gpu::new(kind, 11, 3, 4096, 256, 64, st.take().unwrap());
        let mut c = Cpu::new(kind, 11, 3);
        // slot 0 a prefill from 0 in uneven chunks, slot 1 decode rows, slot 2 a verify-sized window, side by side
        let steps: Vec<Vec<R>> = vec![
            [seg(0, 0, 5), seg(1, 0, 1), seg(2, 0, 2)].concat(),
            [seg(1, 1, 1), seg(0, 5, 70), seg(2, 2, 8)].concat(),
            [seg(2, 10, 8), seg(1, 2, 1), seg(0, 75, 1)].concat(),
            [seg(0, 76, 130), seg(1, 3, 2)].concat(),
        ];
        for rows in &steps {
            let n = rows.len();
            g.run(rows, &RunOpt::default());
            let want = c.push(rows);
            let q_hat = g.scratch.q_hat().to_vec::<u16>().unwrap();
            let kv_hat = g.scratch.kv_hat().to_vec::<u16>().unwrap();
            let rec = g.rec.to_vec::<u16>().unwrap();
            let bias = g.scratch.bias().to_vec::<u16>().unwrap();
            for (r, (_, o)) in want.iter().enumerate() {
                assert_bits(&format!("{kind:?} q_hat row {r}"), &q_hat[r * Q_ROW..(r + 1) * Q_ROW], &o.q_hat);
                assert_bits(&format!("{kind:?} kv_hat row {r}"), &kv_hat[r * KV_ROW..(r + 1) * KV_ROW], &o.kv_hat);
                assert_bits(&format!("{kind:?} rec row {r}"), &rec[r * KV_ROW..(r + 1) * KV_ROW], &o.rec);
                let bt = bias_table_by_key(&bias_table(&o.r_hat, &c.w.rel_proj), rows[r].1);
                let n_b = N_Q_HEADS * REL_EXTENT;
                assert_bits(&format!("{kind:?} bias row {r}"), &bias[r * n_b..(r + 1) * n_b], &bt);
            }
            if let Some((kv, table)) = &g.kv {
                let (kb, vb) = (kv.k().to_vec::<u8>().unwrap(), kv.v().to_vec::<u8>().unwrap());
                let lists = table_lists(table);
                for (r, &(s, p, _)) in rows.iter().enumerate() {
                    let (k8, v8, e) = want[r].1.page.clone().unwrap();
                    let base = lists[s][p / PAGE_TOKENS] as usize * SHAPE.page_bytes();
                    let t = p % PAGE_TOKENS;
                    assert_eq!(&kb[base + t * KVD..base + t * KVD + KVD], &k8[..], "K page bytes row {r}");
                    assert_eq!(&vb[base + t * KVD..base + t * KVD + KVD], &v8[..], "V page bytes row {r}");
                    for h in 0..N_KV_HEADS {
                        let ex = base + SHAPE.page_exp_offset() + t * N_KV_HEADS + h;
                        assert_eq!(kb[ex] as i8, e[h], "K exponent row {r}");
                        assert_eq!(vb[ex] as i8, e[N_KV_HEADS + h], "V exponent row {r}");
                    }
                }
            }
            assert!(n > 0);
        }
        st = Some(g.st);
    }
}

fn table_lists(t: &BlockTable) -> Vec<Vec<u32>> {
    let flat = t.buf.to_vec::<i32>().unwrap();
    (0..t.slots).map(|s| flat[s * t.max_blocks..(s + 1) * t.max_blocks].iter().map(|&b| b as u32).collect()).collect()
}

#[test]
fn prologue_log_scaling_past_the_floor_matches_the_cpu() {
    let Some(st) = gpu() else { return };
    let kind = LayerKind::Global;
    let mut g = Gpu::new(kind, 5, 1, FLOOR + 4096, 4096, 64, st);
    let mut c = Cpu::new(kind, 5, 1);
    // the rows straddling tau's floor (position FLOOR - 1 is the first with tau != 1 in exact arithmetic) and far past it
    let start = FLOOR - 10;
    g.fill(0, 0, start);
    c.fill(0, 0, start);
    let rows = seg(0, start, 20);
    g.run(&rows, &RunOpt { no_attn: true, ..Default::default() });
    let want = c.push(&rows);
    let q_hat = g.scratch.q_hat().to_vec::<u16>().unwrap();
    for (r, (_, o)) in want.iter().enumerate() {
        assert_bits(&format!("q_hat at {}", start + r), &q_hat[r * Q_ROW..(r + 1) * Q_ROW], &o.q_hat);
    }
    assert_eq!(tau_for(&SHAPE, FLOOR - 2), 1.0);
    assert!(tau_for(&SHAPE, start + 19) > 1.0);
}

// ---------------------------------------------------------------------------------------------------- against the f64 attention

/// Rows of slot 0 checked against the f64 attention: the history is filled to `from` without attention, then `rows` steps run.
fn check_vs_ref(kind: LayerKind, seed: u64, from: usize, steps: &[Vec<R>], max_ctx: usize) -> (f64, f64) {
    let st = gpu().unwrap();
    let mut g = Gpu::new(kind, seed, 3, max_ctx, 4096, 4096, st);
    let mut c = Cpu::new(kind, seed, 3);
    if from > 0 {
        g.fill(0, 0, from);
        c.fill(0, 0, from);
    }
    let (mut worst, mut cos_min) = (0f64, 1f64);
    for rows in steps {
        let out = g.run(rows, &RunOpt::default());
        let pushed = c.push(rows);
        for (r, &(s, p, _)) in rows.iter().enumerate() {
            if s != 0 {
                continue;
            }
            let (x, o) = &pushed[r];
            let want = c.slots[0].attend(&c.w, o, x, p);
            let got = &out[r * Q_ROW..(r + 1) * Q_ROW];
            for h in 0..N_Q_HEADS {
                let (e, cs) = row_err(&got[h * 128..(h + 1) * 128], &want[h * 128..(h + 1) * 128]);
                worst = worst.max(e);
                cos_min = cos_min.min(cs);
                assert!(e < TOL_MAX_REL && cs > TOL_COS, "{kind:?} pos {p} head {h}: max rel err {e:.2e}, cosine {cs:.7}");
            }
        }
    }
    eprintln!("{kind:?} from {from}: worst max-rel error {worst:.3e}, min cosine {cos_min:.8}");
    (worst, cos_min)
}

#[test]
fn local_attention_matches_f64_through_the_ring_wrap() {
    if gpu().is_none() {
        return;
    }
    // from 0: a prefill chunk, decode rows, a window across 1,024 and 1,031, a long chunk past two ring wraps, decode after it
    let steps = vec![
        seg(0, 0, 70),
        seg(0, 70, 1),
        [seg(0, 71, 8), seg(1, 0, 3)].concat(),
        seg(0, 79, 940),
        seg(0, 1019, 8),
        seg(0, 1027, 6),
        seg(0, 1033, 1500),
        seg(0, 2533, 1),
        seg(0, 2534, 8),
        [seg(2, 0, 5), seg(0, 2542, 600)].concat(),
        seg(0, 3142, 1),
    ];
    check_vs_ref(LayerKind::Local, 21, 0, &steps, 4096);
}

#[test]
fn global_attention_matches_f64_from_the_start_and_past_the_bias_extent() {
    if gpu().is_none() {
        return;
    }
    let steps = vec![
        seg(0, 0, 70),
        seg(0, 70, 1),
        [seg(1, 0, 2), seg(0, 71, 8)].concat(),
        seg(0, 79, 1000),
        seg(0, 1079, 8),
        seg(0, 1087, 1100),
        seg(0, 2187, 1),
        seg(0, 2188, 8),
    ];
    check_vs_ref(LayerKind::Global, 22, 0, &steps, 4096);
}

#[test]
fn global_attention_matches_f64_past_the_floor() {
    if gpu().is_none() {
        return;
    }
    let from = FLOOR - 5;
    let steps = vec![seg(0, from, 1), seg(0, from + 1, 8), seg(0, from + 9, 40), seg(0, from + 49, 1)];
    check_vs_ref(LayerKind::Global, 23, from, &steps, FLOOR + 4096);
}

// ---------------------------------------------------------------------------------------------------- invariance

/// Past 256 global chunks (131,072 keys) the merge folds its partials in several passes: the same rows in partial mode and in fold mode
/// (and at both row-block sizes) have the same bits. The conv state is not advanced between the runs (`keep` 0), so each run's
/// prologue sees the same state and rewrites the same pages.
#[test]
fn partial_mode_equals_fold_mode_past_256_chunks() {
    let Some(st) = gpu() else { return };
    let from = 140_000;
    let mut g = Gpu::new(LayerKind::Global, 81, 2, from + 4096, 4096, 4096, st);
    g.fill(0, 0, from);
    let rows = [seg(0, from, 3), seg(1, 0, 2)].concat();
    let keep = Some(vec![0; rows.len()]);
    let mut outs = Vec::new();
    for (mode, rb) in [(Mode::Partial, RBS[0]), (Mode::Fold, RBS[0]), (Mode::Partial, RBS[1]), (Mode::Fold, RBS[1])] {
        outs.push(g.run(&rows, &RunOpt { mode: Some(mode), rb: Some(rb), keep: keep.clone(), ..Default::default() }));
    }
    for o in &outs[1..] {
        assert_bits("partial vs fold past 256 chunks", o, &outs[0]);
    }
}

/// Runs `slot 0` over `0..len` in the given chunks (each chunk one step, with `side` rows of other slots in it), returns slot 0's
/// outputs in position order and the final state.
fn run_chunks(
    kind: LayerKind,
    seed: u64,
    len: usize,
    chunks: &[usize],
    side: bool,
    opt: impl Fn(usize) -> RunOpt,
) -> (Vec<u16>, (Vec<u8>, Vec<u8>)) {
    let st = gpu().unwrap();
    let mut g = Gpu::new(kind, seed, 4, 8192, 4096, 16_384, st);
    let mut out = Vec::new();
    let (mut p, mut side_pos) = (0usize, [0usize; 3]);
    let mut i = 0;
    while p < len {
        let n = chunks[i % chunks.len()].min(len - p);
        let mut rows = Vec::new();
        if side {
            // neighbours of other slots before and after: a decode row, a window, a short prefill
            rows.extend(seg(1, side_pos[0], 1));
            side_pos[0] += 1;
        }
        rows.extend(seg(0, p, n));
        if side {
            rows.extend(seg(2, side_pos[1], 8));
            side_pos[1] += 8;
            rows.extend(seg(3, side_pos[2], 3 + i % 5));
            side_pos[2] += 3 + i % 5;
        }
        let o = g.run(&rows, &opt(i));
        let first = rows.iter().position(|r| r.0 == 0).unwrap();
        out.extend_from_slice(&o[first * Q_ROW..(first + n) * Q_ROW]);
        p += n;
        i += 1;
    }
    // slot 0's state only (the side slots differ between runs)
    let (conv, kv) = g.state();
    let conv0 = conv[..SLOT_BYTES].to_vec();
    let kv0 = match kind {
        LayerKind::Local => kv[..Ring::bytes_for_shape(SHAPE, 1, RING_ROWS)].to_vec(),
        LayerKind::Global => {
            let (_, t) = g.kv.as_ref().unwrap();
            let lists = table_lists(t);
            let half = kv.len() / 2;
            let mut b = Vec::new();
            for blk in lists[0].iter().take(len.div_ceil(PAGE_TOKENS)) {
                let o = *blk as usize * SHAPE.page_bytes();
                // the written tokens of the page (the tail of the last page was never written)
                b.extend_from_slice(&kv[o..o + SHAPE.page_bytes()]);
                b.extend_from_slice(&kv[half + o..half + o + SHAPE.page_bytes()]);
            }
            b
        }
    };
    assert!(out.iter().filter(|&&x| x & 0x7fff != 0).count() > out.len() * 9 / 10, "{kind:?}: the outputs are mostly zero");
    (out, (conv0, kv0))
}

#[test]
fn chunked_prefill_equals_whole_equals_serial_decode_with_neighbours() {
    if gpu().is_none() {
        return;
    }
    for kind in kinds() {
        let len = 2300;
        let whole =
            run_chunks(kind, 31, len, &[4096], false, |_| RunOpt { mode: Some(Mode::Fold), rb: Some(RBS[1]), ..Default::default() });
        let chunked = run_chunks(kind, 31, len, &[1, 7, 300, 1031, 2, 64, 513], true, |i| RunOpt {
            mode: Some(if i % 2 == 0 { Mode::Partial } else { Mode::Fold }),
            rb: Some(if i % 3 == 0 { RBS[1] } else { RBS[0] }),
            ..Default::default()
        });
        assert_bits(&format!("{kind:?} chunked vs whole"), &chunked.0, &whole.0);
        assert!(chunked.1 == whole.1, "{kind:?}: the state after chunked prefill differs from whole prefill's");
        // serial decode of the last 40 rows after a prefill of the rest
        let serial = run_chunks(kind, 31, len, &[len - 40, 1], true, |_| RunOpt::default());
        assert_bits(&format!("{kind:?} serial decode vs whole"), &serial.0, &whole.0);
        assert!(serial.1 == whole.1, "{kind:?}: the state after serial decode differs");
    }
}

#[test]
fn verify_windows_with_rejected_rows_equal_serial_replay() {
    if gpu().is_none() {
        return;
    }
    for kind in kinds() {
        let (seed, start, total) = (41, 1000, 160);
        // serial: every row on its own
        let st = gpu().unwrap();
        let mut s = Gpu::new(kind, seed, 2, 4096, 4096, 4096, st);
        s.run(&seg(0, 0, start), &RunOpt::default());
        let mut serial = Vec::new();
        for p in start..start + total {
            serial.push(s.run(&[(0, p, 0)], &RunOpt::default()));
        }
        // windows of 8: the first `a + 1` rows true, the rest drafts that are rejected (another row's inputs); conv commit keeps a + 1
        let st = gpu().unwrap();
        let mut v = Gpu::new(kind, seed, 2, 4096, 4096, 4096, st);
        v.run(&seg(0, 0, start), &RunOpt::default());
        let mut g = Rng(seed);
        let mut p = start;
        let mut side = 0;
        while p < start + total {
            let a = ((g.next_u64() % 8) as usize).min(start + total - p - 1);
            let mut rows: Vec<R> = (0..8).map(|j| (0, p + j, if j <= a { 0 } else { 7 + j as u64 })).collect();
            rows.extend(seg(1, side, 3)); // a neighbour slot's prefill rows
            let mut keep = vec![0i32; rows.len()];
            keep[0] = a as i32 + 1;
            keep[8] = 3;
            let out = v.run(&rows, &RunOpt { keep: Some(keep), ..Default::default() });
            for j in 0..=a {
                assert_bits(
                    &format!("{kind:?} window row at {}", p + j),
                    &out[j * Q_ROW..(j + 1) * Q_ROW],
                    &serial[p + j - start],
                );
            }
            p += a + 1;
            side += 3;
        }
        let (sc, _) = s.state();
        let (vc, _) = v.state();
        assert!(
            sc[..SLOT_BYTES] == vc[..SLOT_BYTES],
            "{kind:?}: conv state after windows differs from serial"
        );
    }
}

#[test]
fn graph_replay_equals_eager() {
    let Some(st) = gpu() else { return };
    let mut st = Some(st);
    for kind in kinds() {
        let mut g = Gpu::new(kind, 51, 3, 4096, 2048, 4096, st.take().unwrap());
        g.run(&seg(0, 0, 1500), &RunOpt::default());
        g.run(&seg(1, 0, 300), &RunOpt::default());
        let rows = [seg(0, 1500, 8), seg(1, 300, 1), seg(2, 0, 4)].concat();
        let inp = g.inputs(&rows);
        g.upload_rows(&rows, None);
        let mut eager = DevBuf::zeroed(rows.len() * OUT_LD * 2).unwrap();
        g.launch(&inp, None, true, &mut eager);
        g.st.sync().unwrap();
        let mut replay = DevBuf::zeroed(rows.len() * OUT_LD * 2).unwrap();
        // capture on a non-blocking stream (the buffers above were set on the legacy stream: wait for them first)
        gb_cuda::rt::device_sync().unwrap();
        let blocking = std::mem::replace(&mut g.st, Stream::new_nonblocking().unwrap());
        let graph = {
            let cap = Graph::begin(&g.st).unwrap();
            g.launch(&inp, None, true, &mut replay);
            cap.finish::<()>(Ok(())).ok().unwrap()
        };
        for _ in 0..3 {
            graph.launch(&g.st).unwrap();
        }
        g.st.sync().unwrap();
        assert_bits(&format!("{kind:?} graph vs eager"), &replay.to_vec::<u16>().unwrap(), &eager.to_vec::<u16>().unwrap());
        drop(graph);
        g.st = blocking;
        st = Some(g.st);
    }
}

// ---------------------------------------------------------------------------------------------------- golden

fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x100000001b3))
}

fn u16_bytes(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Hashes of the outputs and state of fixed seeded runs; compared with the shape's golden file (or written to
/// `REXL3_GOLDEN_OUT`). A change that must keep every bit keeps this file.
#[test]
fn golden_inkling2_attn_hashes() {
    if gpu().is_none() {
        return;
    }
    let mut text = String::new();
    for kind in kinds() {
        let (out, (conv, kv)) = run_chunks(kind, 61, 2100, &[700, 1, 8, 1391], true, |_| RunOpt::default());
        text += &format!(
            "{kind:?} prefill+decode 2100 out {:016x} conv {:016x} kv {:016x}\n",
            fnv(&u16_bytes(&out)),
            fnv(&conv),
            fnv(&kv)
        );
        let st = gpu().unwrap();
        let mut g = Gpu::new(kind, 62, 2, 4096, 2048, 4096, st);
        g.run(&seg(0, 0, 1200), &RunOpt::default());
        let o = g.run(&[seg(0, 1200, 8), seg(1, 0, 1)].concat(), &RunOpt { mode: Some(Mode::Partial), ..Default::default() });
        text += &format!("{kind:?} window 8 at 1200 + one row {:016x}\n", fnv(&u16_bytes(&o)));
    }
    let path = common::repo_root().join($golden);
    if let Ok(dst) = std::env::var("REXL3_GOLDEN_OUT") {
        std::fs::write(&dst, &text).unwrap();
        eprintln!("wrote {dst}:\n{text}");
        return;
    }
    let want = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("{}: {e} (generate it with REXL3_GOLDEN_OUT=<file> and commit it)", path.display()));
    assert_eq!(text, want, "golden hashes differ from {}", path.display());
}

// ---------------------------------------------------------------------------------------------------- benchmark

fn time_ms(st: &Stream, iters: usize, mut f: impl FnMut()) -> f64 {
    f();
    st.sync().unwrap();
    let t = std::time::Instant::now();
    for _ in 0..iters {
        f();
    }
    st.sync().unwrap();
    t.elapsed().as_secs_f64() * 1e3 / iters as f64
}

/// Decode attention per layer (one row, and a verify window of 8) at contexts of 4K, 128K and 1M on a global layer and on a local
/// layer, and prefill throughput at 32K (prologue + attention per layer, chunks of 4,096). The KV of the long contexts is random
/// int8 pages (the arithmetic does not depend on the values).
#[test]
#[ignore]
fn bench() {
    let st = gpu().unwrap();
    let mut st = Some(st);
    for &ctx in &[4096usize, 131_072, 1 << 20] {
        let kind = LayerKind::Global;
        let mut g = Gpu::new(kind, 71, 1, ctx + 64, 4096, Scratch::partials_for(8, ctx + 64), st.take().unwrap());
        {
            let (kv, _) = g.kv.as_mut().unwrap();
            let mut r = Rng(3);
            let mut page = vec![0u8; SHAPE.page_bytes()];
            let mut buf = Vec::with_capacity(kv.n_blocks() * SHAPE.page_bytes());
            for _ in 0..kv.n_blocks() {
                for (i, b) in page.iter_mut().enumerate() {
                    *b = if i < SHAPE.page_exp_offset() { (r.next_u64() % 200) as u8 } else { (-6i8) as u8 };
                }
                buf.extend_from_slice(&page);
            }
            kv.k_mut().upload(&buf).unwrap();
            kv.v_mut().upload(&buf).unwrap();
        }
        for (w, label) in [(1usize, "1 row"), (8, "window 8")] {
            let rows = seg(0, ctx - w, w);
            let inp = g.inputs(&rows);
            g.upload_rows(&rows, None);
            let p = g.proj(&inp);
            let lw = g.lw();
            let (pool, table) = g.kv.as_ref().unwrap();
            let kvr = pool.kv(table);
            let mut scratch = Scratch::with_shape(SHAPE, 8, Scratch::partials_for(8, ctx + 64)).unwrap();
            let mut out = DevBuf::zeroed(w * OUT_LD * 2).unwrap();
            let mut rec = DevBuf::zeroed(w * KV_ROW * 2).unwrap();
            prologue(&lw, &p, &g.rows, &g.conv, &kvr, &mut scratch, &mut rec, &g.st).unwrap();
            let ms = time_ms(&g.st, 20, || {
                attention(&p, &g.rows, &kvr, &mut scratch, Some(Mode::Partial), &mut out, OUT_LD, &g.st).unwrap()
            });
            let pro = time_ms(&g.st, 20, || prologue(&lw, &p, &g.rows, &g.conv, &kvr, &mut scratch, &mut rec, &g.st).unwrap());
            eprintln!("global decode ctx {ctx:>8} {label:>8}: attention {:.1} us, prologue {:.1} us", ms * 1e3, pro * 1e3);
        }
        st = Some(g.st);
    }
    // local decode (the window is the same at every context)
    {
        let mut g = Gpu::new(LayerKind::Local, 72, 1, 8192, 4096, 4096, st.take().unwrap());
        g.fill(0, 0, 4000);
        for w in [1usize, 8] {
            let rows = seg(0, 4000, w);
            let inp = g.inputs(&rows);
            g.upload_rows(&rows, None);
            let p = g.proj(&inp);
            let ring = g.ring.as_ref().unwrap();
            let kvr = Kv::Local(ring);
            let lw = g.lw();
            let mut scratch = Scratch::with_shape(SHAPE, 8, 64).unwrap();
            let mut out = DevBuf::zeroed(w * OUT_LD * 2).unwrap();
            let mut rec = DevBuf::zeroed(w * KV_ROW * 2).unwrap();
            prologue(&lw, &p, &g.rows, &g.conv, &kvr, &mut scratch, &mut rec, &g.st).unwrap();
            let ms = time_ms(&g.st, 50, || {
                attention(&p, &g.rows, &kvr, &mut scratch, Some(Mode::Partial), &mut out, OUT_LD, &g.st).unwrap()
            });
            let pro = time_ms(&g.st, 50, || prologue(&lw, &p, &g.rows, &g.conv, &kvr, &mut scratch, &mut rec, &g.st).unwrap());
            eprintln!("local decode {w} rows: attention {:.1} us, prologue {:.1} us", ms * 1e3, pro * 1e3);
        }
        st = Some(g.st);
    }
    // prefill of 32K in chunks of 4,096: prologue + attention, each layer kind
    for kind in kinds() {
        let mut g = Gpu::new(kind, 73, 1, 32_768, 4096, 64, st.take().unwrap());
        let mut total = 0f64;
        let mut attn = 0f64;
        for c in 0..8 {
            let rows = seg(0, c * 4096, 4096);
            let inp = g.inputs(&rows);
            g.upload_rows(&rows, None);
            let mut out = DevBuf::zeroed(4096 * OUT_LD * 2).unwrap();
            g.st.sync().unwrap();
            let t = std::time::Instant::now();
            {
                let p = g.proj(&inp);
                let lw = LayerWeights {
                    kind,
                    q_scale: &g.wd[0],
                    r_scale: &g.wd[1],
                    rel_proj: &g.wd[2],
                    k_conv: &g.wd[3],
                    v_conv: &g.wd[4],
                };
                let kvr = match (&g.ring, &g.kv) {
                    (Some(r), _) => Kv::Local(r),
                    (_, Some((kv, t))) => kv.kv(t),
                    _ => unreachable!(),
                };
                prologue(&lw, &p, &g.rows, &g.conv, &kvr, &mut g.scratch, &mut g.rec, &g.st).unwrap();
                g.st.sync().unwrap();
                let ta = std::time::Instant::now();
                attention(&p, &g.rows, &kvr, &mut g.scratch, Some(Mode::Fold), &mut out, OUT_LD, &g.st).unwrap();
                g.st.sync().unwrap();
                attn += ta.elapsed().as_secs_f64();
            }
            if let Some(ring) = g.ring.as_mut() {
                ring_write(&g.rows, &g.scratch, ring, &g.st).unwrap();
            }
            conv_commit(&g.rows, &g.rec, None, &mut g.conv, &g.st).unwrap();
            g.st.sync().unwrap();
            total += t.elapsed().as_secs_f64();
        }
        eprintln!(
            "{kind:?} prefill 32K: {:.1} ms a layer ({:.0} tok/s), attention {:.1} ms",
            total * 1e3,
            32_768.0 / total,
            attn * 1e3
        );
        st = Some(g.st);
    }
}

// ---------------------------------------------------------------------------------------------------- row blocks, boundary

/// Every head of one output row within the tolerance of the f64 attention.
fn assert_attn(what: &str, got: &[u16], want: &[f64]) {
    for h in 0..N_Q_HEADS {
        let (e, cs) = row_err(&got[h * 128..(h + 1) * 128], &want[h * 128..(h + 1) * 128]);
        assert!(e < TOL_MAX_REL && cs > TOL_COS, "{what} head {h}: max rel err {e:.2e}, cosine {cs:.7}");
    }
}

/// A mixed step (a verify-sized window after 1,500 rows of history, a long segment of another slot, a decode row of a third) has the
/// same bits at both row block sizes of the shape and in both merge modes. The conv state is not advanced between the runs.
#[test]
fn row_block_size_changes_no_bit() {
    let Some(st) = gpu() else { return };
    let mut st = Some(st);
    for kind in kinds() {
        let mut g = Gpu::new(kind, 91, 3, 4096, 1024, 4096, st.take().unwrap());
        g.fill(0, 0, 1500);
        let rows = [seg(0, 1500, 8), seg(1, 0, 70), seg(2, 0, 1)].concat();
        let keep = Some(vec![0; rows.len()]);
        let mut outs = Vec::new();
        for (mode, rb) in [(Mode::Partial, RBS[0]), (Mode::Fold, RBS[0]), (Mode::Partial, RBS[1]), (Mode::Fold, RBS[1])] {
            outs.push(g.run(&rows, &RunOpt { mode: Some(mode), rb: Some(rb), keep: keep.clone(), ..Default::default() }));
        }
        for (i, o) in outs.iter().enumerate().skip(1) {
            assert_bits(&format!("{kind:?} run {i} vs run 0 (modes x row blocks {RBS:?})"), o, &outs[0]);
        }
        st = Some(g.st);
    }
}

/// Positions 1,000..1,040 decoded one at a time, across the 1,024 where the window starts dropping keys and the relative bias
/// reaches distance 1,023: the outputs against the f64 attention, then the ring rows (local) or the int8 pages (global) of those
/// positions against the CPU's.
#[test]
fn boundary_1020_to_1040_ring_and_page() {
    let Some(st) = gpu() else { return };
    let mut st = Some(st);
    for kind in kinds() {
        let mut g = Gpu::new(kind, 92, 1, 2048, 1024, 4096, st.take().unwrap());
        let mut c = Cpu::new(kind, 92, 1);
        g.fill(0, 0, 1000);
        c.fill(0, 0, 1000);
        let mut outs = Vec::new();
        for p in 1000..1040 {
            let out = g.run(&[(0, p, 0)], &RunOpt::default());
            let pushed = c.push(&[(0, p, 0)]);
            let (x, o) = &pushed[0];
            let want = c.slots[0].attend(&c.w, o, x, p);
            assert_attn(&format!("{kind:?} pos {p}"), &out, &want);
            outs.push(o.clone());
        }
        match kind {
            LayerKind::Local => {
                let ring = g.ring.as_ref().unwrap().buf.to_vec::<u16>().unwrap();
                for (j, o) in outs.iter().enumerate() {
                    let row = (1000 + j) % RING_ROWS;
                    assert_bits(&format!("ring row of position {}", 1000 + j), &ring[row * KV_ROW..(row + 1) * KV_ROW], &o.kv_hat);
                }
            }
            LayerKind::Global => {
                let (kv, table) = g.kv.as_ref().unwrap();
                let (kb, vb) = (kv.k().to_vec::<u8>().unwrap(), kv.v().to_vec::<u8>().unwrap());
                let lists = table_lists(table);
                for (j, o) in outs.iter().enumerate() {
                    let p = 1000 + j;
                    let (k8, v8, e) = o.page.clone().unwrap();
                    assert_eq!(e.len(), 2 * N_KV_HEADS, "exponents of position {p}");
                    let base = lists[0][p / PAGE_TOKENS] as usize * SHAPE.page_bytes();
                    let t = p % PAGE_TOKENS;
                    assert_eq!(&kb[base + t * KVD..base + (t + 1) * KVD], &k8[..], "K page bytes of position {p}");
                    assert_eq!(&vb[base + t * KVD..base + (t + 1) * KVD], &v8[..], "V page bytes of position {p}");
                    for h in 0..N_KV_HEADS {
                        let ex = base + SHAPE.page_exp_offset() + t * N_KV_HEADS + h;
                        assert_eq!(kb[ex] as i8, e[h], "K exponent {h} of position {p}");
                        assert_eq!(vb[ex] as i8, e[N_KV_HEADS + h], "V exponent {h} of position {p}");
                    }
                }
            }
        }
        st = Some(g.st);
    }
}

// ---------------------------------------------------------------------------------------------------- the Mini's loop

/// The state of the Mini's 48 visits (layers 0..6, the core 6..18 three times, 18..24) is per visit: every visit has its own conv
/// state, ring or pages, while the three passes of a core layer share its weights. Two slots (one decodes while the other prefills,
/// then steps of 1-8 rows) run through all 48 visits a step with one shared scratch and output buffer: every visit's outputs match
/// its own CPU reference slot and, at the end, so does every visit's device conv state.
#[test]
fn per_visit_state_follows_the_loop_schedule() {
    let Some(st) = gpu() else { return };
    if SHAPE != Shape::MINI {
        return;
    }
    let order: Vec<usize> = (0..6).chain((0..3).flat_map(|_| 6..18)).chain(18..24).collect();
    let kind_of = |layer: usize| if (layer + 1) % 6 == 0 { LayerKind::Global } else { LayerKind::Local };
    let kinds: Vec<LayerKind> = order.iter().map(|&l| kind_of(l)).collect();
    assert_eq!(kinds.len(), 48);
    let globals: Vec<usize> = (0..48).filter(|&v| kinds[v] == LayerKind::Global).collect();
    assert_eq!(globals, [5, 11, 17, 23, 29, 35, 41, 47]);

    // the bytes of the state by hand: conv 12,288 B a slot a visit, a record of 4,096 B a row, a ring of 1,031 rows of 4,096 B a slot,
    // a layer page (K and V) of 528,384 B
    assert_eq!((SLOT_BYTES, KV_ROW * 2, SHAPE.layer_page_bytes()), (12_288, 4_096, 528_384));
    assert_eq!(RING_ROWS * 4_096, 4_222_976);
    let hand = |slots: usize, record_rows: usize, pages: usize| -> usize {
        kinds
            .iter()
            .map(|k| {
                slots * 12_288
                    + record_rows * 4_096
                    + match k {
                        LayerKind::Local => slots * 4_222_976,
                        LayerKind::Global => pages * 528_384,
                    }
            })
            .sum()
    };
    assert_eq!(VisitState::bytes_for(SHAPE, &kinds, 2, RING_ROWS, 4, 8), hand(2, 8, 4));
    assert_eq!(VisitState::bytes_for(SHAPE, &kinds, 1, RING_ROWS, 4, 8), hand(1, 8, 4));
    assert_eq!(40 * Ring::bytes_for_shape(SHAPE, 1, RING_ROWS), 168_919_040);

    // a record of 24 rows (not the verify window's 8): the first step is 21 rows
    let mut vs = VisitState::new(SHAPE, &kinds, 2, RING_ROWS, 4, 24).unwrap();
    assert_eq!(vs.counts(), (40, 8));
    assert_eq!(VisitState::bytes_for(SHAPE, &kinds, 2, RING_ROWS, 4, 24), hand(2, 24, 4));
    assert_eq!(vs.len(), 48);
    for v in 0..48 {
        assert!(vs.conv(v).shape == SHAPE && vs.shape() == SHAPE, "visit {v}: shape");
        assert_eq!(vs.kind(v), kinds[v]);
    }

    // weights a layer, inputs a visit
    let layer_w: Vec<RefWeights> = (0..24).map(|l| weights(kind_of(l), 500 + l as u64)).collect();
    let layer_d: Vec<[DevBuf; 5]> = layer_w.iter().map(upload_weights).collect();
    // one block table for every global visit: slot 0 on pages 3 and 1, slot 1 on pages 0 and 2 (a visit's pool holds 4 pages)
    let table = BlockTable::from_host(&[vec![3, 1], vec![0, 2]], 2).unwrap();
    let mut scratch = Scratch::with_shape(SHAPE, 32, 256).unwrap();
    let mut rows_dev = Rows::with_capacity(32).unwrap();
    let mut out = DevBuf::zeroed(32 * OUT_LD * 2).unwrap();
    let mut cpu: Vec<Vec<RefSlot>> =
        (0..48).map(|v| (0..2).map(|_| RefSlot::for_shape(SHAPE, kinds[v], true)).collect()).collect();
    let mut len = [0usize; 2];
    for step in 0..7usize {
        // step 0: slot 0 decodes one row while slot 1 prefills 20; then 1-8 rows each
        let counts = if step == 0 { [1, 20] } else { [1 + (step * 3) % 8, 1 + (step * 5 + 2) % 8] };
        let rows: Vec<R> = [seg(0, len[0], counts[0]), seg(1, len[1], counts[1])].concat();
        let n = rows.len();
        let slots_h: Vec<i32> = rows.iter().map(|r| r.0 as i32).collect();
        let pos_h: Vec<i32> = rows.iter().map(|r| r.1 as i32).collect();
        rows_dev.upload_rb(&slots_h, &pos_h, SHAPE.default_rb(n), &st).unwrap();
        // every row of a segment is kept, given at the segment's first row
        let mut keep = vec![0i32; n];
        keep[0] = counts[0] as i32;
        keep[counts[0]] = counts[1] as i32;
        let keep_dev = DevBuf::from_slice(&keep).unwrap();
        for v in 0..48 {
            let (kind, layer) = (kinds[v], order[v]);
            let vseed = mix(600, v as u64);
            let inp = step_in(kind, vseed, &rows);
            let p = proj_of(kind, &inp);
            let lw = lw_of(kind, &layer_d[layer]);
            vs.prologue(v, &lw, &p, &rows_dev, &table, &mut scratch, &st).unwrap();
            vs.attention(v, &p, &rows_dev, &table, &mut scratch, None, &mut out, OUT_LD, &st).unwrap();
            vs.ring_write(v, &rows_dev, &scratch, &st).unwrap();
            st.sync().unwrap();
            let got = out.to_vec::<u16>().unwrap();
            for (r, &(s, pos, var)) in rows.iter().enumerate() {
                let x = row_in(kind, vseed, s, pos, var);
                let o = cpu[v][s].push(&layer_w[layer], &x, pos);
                let want = cpu[v][s].attend(&layer_w[layer], &o, &x, pos);
                assert_attn(&format!("step {step} visit {v} ({kind:?}, layer {layer}) slot {s} pos {pos}"), &got[r * OUT_LD..r * OUT_LD + Q_ROW], &want);
            }
        }
        if step == 3 {
            // one step commits visit by visit (visits 11 and 12 included) instead of in one launch
            for v in 0..48 {
                vs.commit_visit(v, &rows_dev, Some(&keep_dev), &st).unwrap();
            }
        } else {
            vs.commit(&rows_dev, Some(&keep_dev), &st).unwrap();
        }
        st.sync().unwrap();
        len[0] += counts[0];
        len[1] += counts[1];
    }
    let conv: Vec<Vec<u16>> = (0..48).map(|v| vs.conv(v).buf.to_vec::<u16>().unwrap()).collect();
    for v in 0..48 {
        for s in 0..2 {
            let want: Vec<u16> = cpu[v][s].hist(len[s]).concat();
            assert_eq!(want.len(), 3 * KV_ROW);
            assert_bits(&format!("visit {v} slot {s} conv state"), &conv[v][s * 3 * KV_ROW..(s + 1) * 3 * KV_ROW], &want);
        }
    }
    // the passes of a core layer have states of their own
    assert!(conv[6] != conv[18] && conv[18] != conv[30], "the passes of layer 6 hold the same conv state");
}

/// The int8 page of the Mini: 256 tokens of 8 heads x (128 values + 1 exponent byte), 264,192 bytes for K and again for V.
#[test]
fn kv8_page_is_264192_bytes_at_the_mini() {
    if SHAPE != Shape::MINI {
        return;
    }
    assert_eq!(SHAPE.page_bytes(), 264_192);
    assert_eq!(SHAPE.layer_page_bytes(), 528_384);
    assert_eq!(8 * SHAPE.kv8_token_bytes(), 16_512);
    if !device_available() {
        return;
    }
    let kv = PagedKv::new(SHAPE, 3).unwrap();
    assert_eq!(kv.bytes(), 2 * 3 * 264_192);
    assert_eq!(kv.k.bytes(), 3 * 264_192);
}
}
    };
}

battery!(small, Shape::SMALL, "testdata/gpu/golden_inkling2_attn.txt");
battery!(mini, Shape::MINI, "testdata/gpu/golden_inkling2_loop_attn.txt");
