//! `gb_vision::inkling2` for the Inkling 2 Mini against HF transformers' `Inkling2ImageProcessor` at the pinned revision
//! (`be48e7a0`, the port spec section 5) run with the Mini pack's own `processor_config.json`, on the four fixture images
//! (`testdata/inkling2/vision`; `testdata/inkling2_loop/vision/gen_vision_ref.py` wrote `expected.json`): the decode with its checkerboard
//! alpha, the grid and the number of image tokens a request needs (HF's `image_grid_thw.prod()`), the raw padded patch tensor, HF's
//! `pixel_values` reproduced bit for bit from it, and the bf16 tensor the tower reads, all exact (sha256 of the bytes). The processor
//! settings the engine's constants assume are read back out of the pack's file.

use gb_vision::inkling2::{grid, raw_patches, Inkling2Preprocessing, CELL, CLIP_MEAN, MERGE, PAD, PATCH};
use gb_vision::preprocessor::ImagePreprocessor;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::path::PathBuf;

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../testdata/inkling2_loop/vision")
}

fn images() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../testdata/inkling2/vision")
}

fn sha(bytes: impl IntoIterator<Item = u8>) -> String {
    let mut h = Sha256::new();
    h.update(bytes.into_iter().collect::<Vec<u8>>());
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

fn expected() -> Value {
    serde_json::from_str(&std::fs::read_to_string(dir().join("expected.json")).unwrap()).unwrap()
}

#[test]
fn the_pack_s_processor_settings_are_the_ones_the_engine_assumes() {
    let v: Value = serde_json::from_str(&std::fs::read_to_string(dir().join("processor_config.json")).unwrap()).unwrap();
    let p = &v["image_processor"];
    assert_eq!(p["image_processor_type"], "Inkling2ImageProcessor");
    assert_eq!(
        (p["size"]["height"].as_u64(), p["size"]["width"].as_u64()),
        (Some(CELL as u64), Some(CELL as u64)),
        "one 40 x 40 cell is one token"
    );
    assert_eq!(
        (p["do_convert_rgb"].as_bool(), p["do_rescale"].as_bool(), p["do_normalize"].as_bool()),
        (Some(true), Some(true), Some(true))
    );
    // HF's own normalisation: (v / 255 - 0.5) / 0.5 over the raw value (the engine's tower reads vLLM's CLIP-form bf16 midpoint, tested below
    // against the digest of the tensor it builds)
    assert_eq!(p["image_mean"], serde_json::json!([0.5, 0.5, 0.5]));
    assert_eq!(p["image_std"], serde_json::json!([0.5, 0.5, 0.5]));
    assert_eq!(p["rescale_factor"].as_f64().unwrap(), 1.0 / 255.0);
    assert_eq!(v["image_token"], "<|unused_200054|>");
    assert_eq!((PATCH, MERGE, CELL), (20, 2, 40));
    assert!(CLIP_MEAN.iter().all(|m| (0.4..0.5).contains(m)));
}

#[test]
fn the_preprocessor_matches_hf_exactly_on_the_fixtures_and_plans_its_image_tokens() {
    let expected = expected();
    assert_eq!(expected["hf_pixel_formula"], "(v-127.5)/127.5", "HF's normalisation of the raw values");
    assert_eq!(expected["transformers_commit"], "be48e7a0b63d2ff22ce1ebccbccbd0374c1592ef");
    let pre = Inkling2Preprocessing::new(4096);
    let imgs = expected["images"].as_array().unwrap();
    assert_eq!(imgs.len(), 4);
    let mut kinds = Vec::new();
    for e in imgs {
        let file = e["file"].as_str().unwrap();
        let img = pre.decode(&std::fs::read(images().join(file)).unwrap()).unwrap();
        let (w, h) = (e["width"].as_u64().unwrap() as usize, e["height"].as_u64().unwrap() as usize);
        let (rows, cols) = (e["rows"].as_u64().unwrap() as usize, e["cols"].as_u64().unwrap() as usize);
        assert_eq!((img.width, img.height), (w, h), "{file}");
        assert_eq!(grid(w, h), (rows, cols), "{file}");
        // the tokens a request needs, planned from the size alone, are HF's image_grid_thw.prod()
        let plan = pre.plan(w, h).unwrap();
        assert_eq!(plan.tokens, e["tokens"].as_u64().unwrap() as usize, "{file}: planned image tokens");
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
        // the bf16 tower input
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
