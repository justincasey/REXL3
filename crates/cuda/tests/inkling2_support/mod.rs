//! The real Inkling 2 pack for the GPU tests: `REXL3_INKLING2_DIR` (a whole pack or one rank's share: experts with E mod 4 == rank
//! plus every shared file), scanned once.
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
