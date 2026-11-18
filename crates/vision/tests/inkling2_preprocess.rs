//! `gb_vision::inkling2` against HF transformers' `Inkling2ImageProcessor` (@fc00b5b3) and vLLM's patch normalisation (PR #67325
//! @1448919f), on the committed fixture images (`testdata/inkling2/vision`, written by `gen_vision_ref.py` there): the decode with its
//! checkerboard alpha, the grid and token count, the raw padded patch tensor, HF's `pixel_values` reproduced bit for bit from it, and the
//! bf16 tensor REXL3's tower reads — all exact (sha256 of the bytes).

use gb_vision::inkling2::{grid, raw_patches, Inkling2Preprocessing, CELL, PAD};
use gb_vision::preprocessor::ImagePreprocessor;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::path::PathBuf;

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../testdata/inkling2/vision")
}

fn sha(bytes: impl IntoIterator<Item = u8>) -> String {
    let mut h = Sha256::new();
    h.update(bytes.into_iter().collect::<Vec<u8>>());
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

#[test]
fn the_preprocessor_matches_hf_and_vllm_exactly_on_the_fixtures() {
    let expected: Value = serde_json::from_str(&std::fs::read_to_string(dir().join("expected.json")).unwrap()).unwrap();
    assert_eq!(expected["hf_pixel_formula"], "(v-127.5)/127.5", "HF's normalisation of the raw values");
    let pre = Inkling2Preprocessing::new(4096);
    let images = expected["images"].as_array().unwrap();
    assert_eq!(images.len(), 4);
    let mut kinds = Vec::new();
    for e in images {
        let file = e["file"].as_str().unwrap();
        let img = pre.decode(&std::fs::read(dir().join(file)).unwrap()).unwrap();
        let (w, h) = (e["width"].as_u64().unwrap() as usize, e["height"].as_u64().unwrap() as usize);
        let (rows, cols) = (e["rows"].as_u64().unwrap() as usize, e["cols"].as_u64().unwrap() as usize);
        assert_eq!((img.width, img.height), (w, h), "{file}");
        assert_eq!(grid(w, h), (rows, cols), "{file}");
        let plan = pre.plan(w, h).unwrap();
        assert_eq!(
            (plan.tokens, plan.grid, plan.canvas),
            (rows * cols, (1, 2 * rows, 2 * cols), (cols * CELL, rows * CELL)),
            "{file}"
        );
        // the raw padded tensor (merge order, (py, px, c), -1 padding)
        let raw = raw_patches(&img);
        assert_eq!(sha(raw.iter().flat_map(|v| v.to_le_bytes())), e["raw_sha256"].as_str().unwrap(), "{file}: raw patches");
        // HF's pixel_values [cells, 40, 40, 3] = (v - 127.5) / 127.5 in f32 over the same padded canvas
        let mut hf = Vec::with_capacity(rows * cols * CELL * CELL * 3 * 4);
        for t in 0..rows * cols {
            let (y0, x0) = ((t / cols) * CELL, (t % cols) * CELL);
            for y in y0..y0 + CELL {
                for x in x0..x0 + CELL {
                    for c in 0..3 {
                        let v = if x < w && y < h { img.data[(y * w + x) * 3 + c] as i16 } else { PAD };
                        hf.extend(((v as f32 - 127.5f32) / 127.5f32).to_le_bytes());
                    }
                }
            }
        }
        assert_eq!(sha(hf), e["hf_pixel_sha256"].as_str().unwrap(), "{file}: HF pixel_values");
        // the bf16 tower input (vLLM's normalisation)
        let p = pre.preprocess(&img).unwrap();
        assert_eq!(p.patches.len(), 4 * rows * cols * 1200);
        assert_eq!(
            sha(p.patches.iter().flat_map(|v| v.to_le_bytes())),
            e["v_patches_sha256"].as_str().unwrap(),
            "{file}: bf16 patches"
        );
        kinds.push((e["mode"].as_str().unwrap().to_string(), w % CELL == 0 && h % CELL == 0));
    }
    // the set covers an alpha image, a gray + alpha image and an image that is not a multiple of 40
    assert!(kinds.iter().any(|k| k.0 == "RGBA") && kinds.iter().any(|k| k.0 == "LA") && kinds.iter().any(|k| !k.1));
}

#[test]
fn an_image_over_the_token_cap_is_refused_not_resized() {
    let pre = Inkling2Preprocessing::new(100);
    assert_eq!(pre.plan(400, 400).unwrap().tokens, 100);
    let e = pre.plan(401, 400).unwrap_err().to_string();
    assert!(e.contains("110 tokens") && e.contains("does not resize"), "{e}");
}
