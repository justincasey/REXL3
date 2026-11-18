//! Inkling 2 image preprocessing (the port spec §5 of the lab notes; HF transformers `image_processing_inkling2.py` @fc00b5b3, vLLM PR #67325
//! `vllm/models/inkling2/processing.py` and `nvidia/ops/vision.py` @1448919f).
//!
//! * **Decode**: PNG, JPEG or WebP to 8-bit RGB; an image with transparency data is composited onto the 8-pixel 204/153 checkerboard
//!   ([`AlphaPolicy::Checkerboard`]).
//! * **No resize.** The image is padded on the right and bottom to whole 40-pixel cells with the raw value **-1** (the numerics notes U7: the
//!   padding is normalised like a pixel and never masked). One cell is one language-model token: `rows = ceil(H / 40)`,
//!   `cols = ceil(W / 40)`. An image of more than `max_tokens` cells is refused (nothing shrinks it).
//! * **Patches**: each cell is 2 x 2 native 20-pixel patches. The tensor is the native patches in **merge order** (cell in raster order,
//!   then its patches `(my, mx)` in raster order), each patch's 1,200 features in `(py, px, c)` order: HF's `pixel_values [cells, 40, 40,
//!   3]` read as `Inkling2VisionEmbeddings` reads it, and the order `gb_cuda::inkling2::vision` takes.
//! * **Normalisation** (vLLM `_gather_patches_kernel`, every op fp32 without FMA): `bf16(2 * (bf16((v / 255 - mean) / clip_std') * std
//!   + mean) - 1)` with the CLIP mean, the processor's float32-rounded CLIP std `clip_std'` and the model's CLIP std. HF's processor gives
//!   `(v - 127.5) / 127.5` instead (no bf16 midpoint); the raw layout ([`raw_patches`]) is what both share, and the tests compare it with
//!   HF's `pixel_values` exactly.

use crate::preprocessor::{ImagePlan, ImagePreprocessor};
use crate::rgb_decode::{decode_rgb, AlphaPolicy};
use crate::{pixel_hash, Preprocessed, Rgb, VisionError};

/// Pixels per side of one cell (one LM token).
pub const CELL: usize = 40;
/// Pixels per side of one native patch, and native patches per side of a cell.
pub const PATCH: usize = 20;
pub const MERGE: usize = 2;
/// Features of one native patch: `(py, px, c)`.
pub const PATCH_K: usize = PATCH * PATCH * 3;
/// The raw value of a padding pixel.
pub const PAD: i16 = -1;

/// CLIP's mean, the processor's float32-rounded CLIP std, and CLIP's std (vLLM `_CLIP_MEAN`, `_PROCESSOR_CLIP_STD`, `_CLIP_STD`): Python
/// floats, rounded to f32 where the kernel takes them.
pub const CLIP_MEAN: [f32; 3] = [0.48145466f64 as f32, 0.4578275f64 as f32, 0.40821073f64 as f32];
pub const PROCESSOR_CLIP_STD: [f32; 3] = [0.26862954f64 as f32, 0.2613026f64 as f32, 0.2757771f64 as f32];
pub const CLIP_STD: [f32; 3] = [0.26862954f64 as f32, 0.26130258f64 as f32, 0.27577711f64 as f32];

/// The LM grid `(rows, cols)` of a `width x height` image.
pub fn grid(width: usize, height: usize) -> (usize, usize) {
    (height.div_ceil(CELL), width.div_ceil(CELL))
}

/// fp32 to bf16 bits, round to nearest even (finite inputs).
fn bf16_bits(x: f32) -> u16 {
    let b = x.to_bits();
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}

fn bf16_value(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// The tower's input value of raw sample `v` (-1 or 0..=255) of channel `c`, as bf16 bits.
pub fn normalize(v: i16, c: usize) -> u16 {
    let clip = bf16_value(bf16_bits((v as f32 / 255.0 - CLIP_MEAN[c]) / PROCESSOR_CLIP_STD[c]));
    bf16_bits(2.0 * (clip * CLIP_STD[c] + CLIP_MEAN[c]) - 1.0)
}

/// [`normalize`] of every channel and raw value: `lut[c][v + 1]`.
pub fn lut() -> [[u16; 257]; 3] {
    std::array::from_fn(|c| std::array::from_fn(|i| normalize(i as i16 - 1, c)))
}

/// Visit every feature of the patch tensor in order: `f(i, x, y, c)` for feature `i` at pixel `(x, y)`, channel `c` (pixels outside the
/// `width x height` image are padding).
fn for_each_feature(width: usize, height: usize, mut f: impl FnMut(usize, usize, usize, usize)) {
    let (rows, cols) = grid(width, height);
    let mut i = 0;
    for t in 0..rows * cols {
        let (ty, tx) = (t / cols, t % cols);
        for s in 0..MERGE * MERGE {
            let (y0, x0) = (ty * CELL + (s / MERGE) * PATCH, tx * CELL + (s % MERGE) * PATCH);
            for py in 0..PATCH {
                for px in 0..PATCH {
                    for c in 0..3 {
                        f(i, x0 + px, y0 + py, c);
                        i += 1;
                    }
                }
            }
        }
    }
}

/// The raw patch tensor `[4 * rows * cols, PATCH_K]`: the image's samples, [`PAD`] beyond its right and bottom edges.
pub fn raw_patches(img: &Rgb) -> Vec<i16> {
    let (rows, cols) = grid(img.width, img.height);
    let mut out = vec![PAD; MERGE * MERGE * rows * cols * PATCH_K];
    for_each_feature(img.width, img.height, |i, x, y, c| {
        if x < img.width && y < img.height {
            out[i] = img.data[(y * img.width + x) * 3 + c] as i16;
        }
    });
    out
}

/// The preprocessing of Inkling 2's tower, for a server that takes images of up to `max_tokens` tokens.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Inkling2Preprocessing {
    pub max_tokens: usize,
}

impl Inkling2Preprocessing {
    pub fn new(max_tokens: usize) -> Self {
        Self { max_tokens: max_tokens.max(1) }
    }
}

impl ImagePreprocessor for Inkling2Preprocessing {
    fn family(&self) -> &'static str {
        "inkling2"
    }

    fn id(&self) -> String {
        let bits = |a: &[f32; 3]| a.iter().map(|v| format!("{:08x}", v.to_bits())).collect::<Vec<_>>().join(",");
        format!(
            "inkling2-v1:cell{CELL}:patch{PATCH}:pad{PAD}:checker8-204-153:mean{}:clipstd{}:std{}:tok{}",
            bits(&CLIP_MEAN),
            bits(&PROCESSOR_CLIP_STD),
            bits(&CLIP_STD),
            self.max_tokens
        )
    }

    fn decode(&self, bytes: &[u8]) -> Result<Rgb, VisionError> {
        decode_rgb(bytes, AlphaPolicy::Checkerboard)
    }

    fn plan(&self, width: usize, height: usize) -> Result<ImagePlan, VisionError> {
        if width == 0 || height == 0 {
            return Err(VisionError::Unsupported(format!("an image of {width}x{height} has no pixels")));
        }
        let (rows, cols) = grid(width, height);
        let tokens = rows * cols;
        if tokens > self.max_tokens {
            return Err(VisionError::Unsupported(format!(
                "{width}x{height} is {rows} x {cols} = {tokens} tokens of {CELL} pixels, over the cap of {} (Inkling 2 does not resize)",
                self.max_tokens
            )));
        }
        Ok(ImagePlan { canvas: (cols * CELL, rows * CELL), grid: (1, MERGE * rows, MERGE * cols), tokens })
    }

    fn preprocess(&self, img: &Rgb) -> Result<Preprocessed, VisionError> {
        let p = self.plan(img.width, img.height)?;
        let lut = lut();
        let mut patches = vec![0u16; p.tokens * MERGE * MERGE * PATCH_K];
        let pad: [u16; 3] = std::array::from_fn(|c| lut[c][0]);
        for_each_feature(img.width, img.height, |i, x, y, c| {
            patches[i] =
                if x < img.width && y < img.height { lut[c][img.data[(y * img.width + x) * 3 + c] as usize + 1] } else { pad[c] };
        });
        Ok(Preprocessed {
            size: p.canvas,
            grid: p.grid,
            patches,
            patch_dim: PATCH_K,
            // the canvas is the image and its size (the padding follows from the size)
            pixel_hash: pixel_hash(img.width, img.height, &img.data),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_grid_is_ceil_of_forty_pixel_cells() {
        assert_eq!(grid(40, 40), (1, 1));
        assert_eq!(grid(41, 40), (1, 2));
        assert_eq!(grid(333, 517), (13, 9));
        assert_eq!(grid(2048, 1536), (39, 52));
        let p = Inkling2Preprocessing::new(4096);
        assert_eq!(p.plan(333, 517).unwrap(), ImagePlan { canvas: (360, 520), grid: (1, 26, 18), tokens: 117 });
        assert!(p.plan(0, 5).is_err());
        assert!(Inkling2Preprocessing::new(116).plan(333, 517).is_err());
    }

    #[test]
    fn the_normalisation_has_its_bf16_midpoint() {
        // 0 and 255 land near -1 and 1, the padding below -1; every value is a bf16 the reference formula gives
        let v = |b: u16| bf16_value(b);
        assert!((v(normalize(0, 0)) + 1.0).abs() < 0.01 && (v(normalize(255, 2)) - 1.0).abs() < 0.01);
        assert!(v(normalize(PAD, 1)) < -1.0);
        // the midpoint rounding: the exact affine map would give 2v/255 - 1; the bf16 CLIP value moves some samples off it
        let off = (0..=255i16).filter(|&x| v(normalize(x, 0)) != bf16_value(bf16_bits(2.0 * (x as f32 / 255.0) - 1.0))).count();
        assert!(off > 0, "the midpoint rounding changes some values");
        assert_eq!(lut()[1][0], normalize(PAD, 1));
        assert_eq!(lut()[2][256], normalize(255, 2));
    }

    #[test]
    fn patches_are_merge_ordered_py_px_c_with_padding() {
        // a 41 x 21 image: 1 x 2 cells; cell 1 holds only column 40, rows 0..21
        let (w, h) = (41usize, 21usize);
        let img = Rgb { width: w, height: h, data: (0..w * h * 3).map(|i| (i % 251) as u8).collect() };
        let raw = raw_patches(&img);
        assert_eq!(raw.len(), 8 * PATCH_K);
        let at = |x: usize, y: usize, c: usize| img.data[(y * w + x) * 3 + c] as i16;
        // patch 1 of cell 0 is (my 0, mx 1): pixels x 20..40, y 0..20; feature (py 2, px 3, c 1)
        assert_eq!(raw[PATCH_K + (2 * PATCH + 3) * 3 + 1], at(23, 2, 1));
        // patch 2 of cell 0 (my 1, mx 0): y 20..40; row 20 is the image's last, row 21 padding
        assert_eq!(raw[2 * PATCH_K], at(0, 20, 0));
        assert_eq!(raw[2 * PATCH_K + PATCH * 3], PAD);
        // cell 1, patch 0: column 40 real, 41.. padding
        assert_eq!((raw[4 * PATCH_K], raw[4 * PATCH_K + 3]), (at(40, 0, 0), PAD));
        // the bf16 tensor is the lookup of the raw one
        let pre = Inkling2Preprocessing::new(16).preprocess(&img).unwrap();
        assert_eq!((pre.size, pre.grid, pre.patch_dim), ((80, 40), (1, 2, 4), PATCH_K));
        let l = lut();
        assert!(raw.iter().enumerate().all(|(i, &r)| pre.patches[i] == l[i % 3][(r + 1) as usize]));
    }
}
