//! The real Inkling 2 pack for the GPU tests: `REXL3_INKLING2_DIR` (a whole pack or one rank's share: experts with E mod 4 == rank
//! plus every shared file), scanned once; and the Mini's pack, `REXL3_INKLING2_LOOP_DIR` ([`mini_pack`]), with the compact goldens of
//! `testdata/inkling2_loop/gpu/` (their generator is `gen_goldens.py` there) and the seeded input recipe both sides use.
#![allow(dead_code)]

use gb_exl3::checkpoint::{scan_indexed, Checkpoint};
use std::os::unix::fs::FileExt;
use std::sync::LazyLock;

static CK: LazyLock<Option<Checkpoint>> = LazyLock::new(|| {
    let dir = std::env::var_os("REXL3_INKLING2_DIR")?;
    Some(scan_indexed(std::path::Path::new(&dir), true).expect("scan the Inkling 2 pack"))
});

pub fn pack() -> Option<&'static Checkpoint> {
    CK.as_ref()
}

/// Rows `r0 .. r1` of a plain 2-D (or 1-D: elements) BF16 / F32 tensor as f64 values.
pub fn rows(name: &str, r0: usize, r1: usize) -> Vec<f64> {
    let ck = pack().expect("REXL3_INKLING2_DIR");
    let e = ck.plain.get(name).unwrap_or_else(|| panic!("{name} is not a plain tensor of the pack"));
    let row: usize = e.shape[1..].iter().product::<usize>().max(1);
    let sz = match e.dtype.as_str() {
        "BF16" => 2,
        "F32" => 4,
        d => panic!("{name}: dtype {d}"),
    };
    let (path, start) = ck.tensor_location(e).unwrap();
    let mut b = vec![0u8; (r1 - r0) * row * sz];
    std::fs::File::open(path).unwrap().read_exact_at(&mut b, start + (r0 * row * sz) as u64).unwrap();
    if sz == 2 {
        b.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16) as f64).collect()
    } else {
        b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64).collect()
    }
}

/// A whole plain tensor as f64 values.
pub fn tensor(name: &str) -> Vec<f64> {
    let ck = pack().expect("REXL3_INKLING2_DIR");
    let e = ck.plain.get(name).unwrap_or_else(|| panic!("{name} is not a plain tensor of the pack"));
    rows(name, 0, e.shape[0])
}

// ---------------------------------------------------------------------------------------------------------------------------------
// the Mini

static MINI: LazyLock<Option<Checkpoint>> = LazyLock::new(|| {
    let dir = std::env::var_os("REXL3_INKLING2_LOOP_DIR")?;
    let p = std::path::Path::new(&dir);
    // the variable names the model directory a lab node would hold; a missing one is "not run", like every real-weights test
    if !p.is_dir() {
        return None;
    }
    Some(scan_indexed(p, true).expect("scan the Inkling 2 Mini pack"))
});

/// The Mini pack (`REXL3_INKLING2_LOOP_DIR`), scanned once; `None` when the variable is unset or not a directory.
pub fn mini_pack() -> Option<&'static Checkpoint> {
    MINI.as_ref()
}

/// A whole plain (BF16 or F32) tensor of the Mini pack as f64 values.
pub fn mini_tensor(name: &str) -> Vec<f64> {
    let ck = mini_pack().expect("REXL3_INKLING2_LOOP_DIR");
    let e = ck.plain.get(name).unwrap_or_else(|| panic!("{name} is not a plain tensor of the pack"));
    let sz = match e.dtype.as_str() {
        "BF16" => 2,
        "F32" => 4,
        d => panic!("{name}: dtype {d}"),
    };
    let n: usize = e.shape.iter().product::<usize>().max(1);
    let (path, start) = ck.tensor_location(e).unwrap();
    let mut b = vec![0u8; n * sz];
    std::fs::File::open(path).unwrap().read_exact_at(&mut b, start).unwrap();
    if sz == 2 {
        b.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16) as f64).collect()
    } else {
        b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64).collect()
    }
}

/// A whole plain BF16 tensor of the Mini pack as its raw bits.
pub fn mini_bf16_bits(name: &str) -> Vec<u16> {
    let ck = mini_pack().expect("REXL3_INKLING2_LOOP_DIR");
    let e = ck.plain.get(name).unwrap_or_else(|| panic!("{name} is not a plain tensor of the pack"));
    assert_eq!(e.dtype, "BF16", "{name}");
    let n: usize = e.shape.iter().product::<usize>().max(1);
    let (path, start) = ck.tensor_location(e).unwrap();
    let mut b = vec![0u8; n * 2];
    std::fs::File::open(path).unwrap().read_exact_at(&mut b, start).unwrap();
    b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
}

// ---------------------------------------------------------------------------------------------------------------------------------
// the seeded input recipe (mirrored by `gen_goldens.py`: integer splitmix64 and exact fp32 operations)

const GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;

fn fnv1a64(s: &str) -> u64 {
    s.bytes().fold(0xCBF2_9CE4_8422_2325u64, |h, b| (h ^ b as u64).wrapping_mul(0x0100_0000_01B3))
}

/// `n` values in `[-1, 1)` (fp32, exact): the top 24 bits of splitmix64 of `seed(name) + (i + 1) * GAMMA`.
pub fn recipe_u(name: &str, n: usize) -> Vec<f32> {
    let seed = fnv1a64(name);
    (0..n as u64)
        .map(|i| {
            let mut z = seed.wrapping_add((i + 1).wrapping_mul(GAMMA));
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            (z >> 40) as f32 / 16_777_216.0 * 2.0 - 1.0
        })
        .collect()
}

/// `recipe_u * amp` rounded to bf16 (bits).
pub fn recipe_bf16(name: &str, n: usize, amp: f32) -> Vec<u16> {
    recipe_u(name, n).into_iter().map(|v| gb_cuda::num::f32_to_bf16(v * amp)).collect()
}

/// `recipe_u * amp` as fp32.
pub fn recipe_f32(name: &str, n: usize, amp: f32) -> Vec<f32> {
    recipe_u(name, n).into_iter().map(|v| v * amp).collect()
}

/// The lab's RMSNorm gamma: `bf16(1 + 0.25 u)`.
pub fn recipe_gamma(name: &str, n: usize) -> Vec<u16> {
    recipe_u(name, n).into_iter().map(|v| gb_cuda::num::f32_to_bf16(1.0 + v * 0.25)).collect()
}

pub fn bf16_to_f64(b: &[u16]) -> Vec<f64> {
    b.iter().map(|&x| gb_cuda::num::bf16_to_f32(x) as f64).collect()
}

// ---------------------------------------------------------------------------------------------------------------------------------
// goldens

fn gpu_dir() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../testdata/inkling2_loop/gpu")
}

struct Cursor<'a>(&'a [u8], usize);

impl Cursor<'_> {
    fn u32(&mut self) -> u32 {
        let v = u32::from_le_bytes(self.0[self.1..self.1 + 4].try_into().unwrap());
        self.1 += 4;
        v
    }
    fn bytes(&mut self, n: usize) -> &[u8] {
        let b = &self.0[self.1..self.1 + n];
        self.1 += n;
        b
    }
    fn f64s(&mut self, n: usize) -> Vec<f64> {
        self.bytes(n * 8).chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect()
    }
    fn f32s(&mut self, n: usize) -> Vec<f32> {
        self.bytes(n * 4).chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
    }
    fn u16s(&mut self, n: usize) -> Vec<u16> {
        self.bytes(n * 2).chunks_exact(2).map(|c| u16::from_le_bytes(c.try_into().unwrap())).collect()
    }
}

/// The oracle's dense EXL3 values for one real tensor over `strips` (128-column strips): see `gen_goldens.py`.
pub struct DenseGolden {
    pub k: usize,
    pub n: usize,
    pub m: usize,
    pub has_bias: bool,
    pub strips: Vec<usize>,
    /// float64 `x . W_eff` (+ bias), `[m, strips * 128]`
    pub exact: Vec<f64>,
    /// the same with the rotated input and the bias rounded to fp16 (what the engine's kernels store)
    pub emul: Vec<f64>,
    pub bf16_exact: Vec<u16>,
    pub bf16_emul: Vec<u16>,
}

pub fn dense_golden(tag: &str) -> DenseGolden {
    let path = gpu_dir().join(format!("dense_{tag}.bin"));
    let buf = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    assert_eq!(&buf[..8], b"I2LDENSE");
    let mut c = Cursor(&buf, 8);
    let (k, n, m, ns, bias) = (c.u32() as usize, c.u32() as usize, c.u32() as usize, c.u32() as usize, c.u32() != 0);
    let strips: Vec<usize> = (0..ns).map(|_| c.u32() as usize).collect();
    let cnt = m * ns * 128;
    let exact = c.f64s(cnt);
    let emul = c.f64s(cnt);
    let bf16_exact = c.u16s(cnt);
    let bf16_emul = c.u16s(cnt);
    assert_eq!(c.1, buf.len(), "{tag}: trailing bytes");
    DenseGolden { k, n, m, has_bias: bias, strips, exact, emul, bf16_exact, bf16_emul }
}

/// One controller case of `controllers.bin`: the oracle's blend (fp32) and the layer RMSNorm of it with the lab notes gamma (bf16 bits).
pub struct CtrlCase {
    pub layer: usize,
    pub stream: usize,
    pub blend: Vec<f32>,
    pub out: Vec<u16>,
}

pub fn controller_golden() -> (usize, usize, Vec<CtrlCase>) {
    let path = gpu_dir().join("controllers.bin");
    let buf = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    assert_eq!(&buf[..8], b"I2LCTRL\0");
    let mut c = Cursor(&buf, 8);
    let (h, rows, ncase) = (c.u32() as usize, c.u32() as usize, c.u32() as usize);
    let cases = (0..ncase)
        .map(|_| {
            let (layer, stream) = (c.u32() as usize, c.u32() as usize);
            CtrlCase { layer, stream, blend: c.f32s(rows * h), out: c.u16s(rows * h) }
        })
        .collect();
    assert_eq!(c.1, buf.len(), "controllers: trailing bytes");
    (h, rows, cases)
}

/// `msgmix.bin`: per core layer the oracle's 4 message mixes `[4, rows, h]` fp32 of the lab's 2-source bank.
pub fn msgmix_golden() -> (usize, usize, Vec<(usize, Vec<f32>)>) {
    let path = gpu_dir().join("msgmix.bin");
    let buf = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    assert_eq!(&buf[..8], b"I2LMSGMX");
    let mut c = Cursor(&buf, 8);
    let (h, rows, ncase) = (c.u32() as usize, c.u32() as usize, c.u32() as usize);
    let cases = (0..ncase)
        .map(|_| {
            let layer = c.u32() as usize;
            (layer, c.f32s(4 * rows * h))
        })
        .collect();
    assert_eq!(c.1, buf.len(), "msgmix: trailing bytes");
    (h, rows, cases)
}
