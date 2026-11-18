#!/usr/bin/env python3
"""The Inkling 2 vision references (`crates/vision/tests/inkling2_vision.rs`, `crates/cuda/tests/inkling2_vision.rs`).

Runs HF transformers' own Inkling2 image processor and vision tower (huggingface/transformers@fc00b5b3, CPU) on the real pack's
`model.visual.*` weights for the fixture images here, and writes

* `expected.json` (committed): per image its size, LM grid and token count, sha256 digests of HF's `pixel_values` (fp32), of the raw
  padded patch tensor (int16, -1 padding, merge order, (py, px, c)) and of the vLLM-normalised bf16 patch tensor REXL3 feeds its tower
  (`gb_vision::inkling2`), and a reduced digest of HF's bf16 features: every token's L2 norm and its projections on 8 fixed
  pseudo-random directions (splitmix64, reproduced in the Rust test);
* `<out>/<image>.{hf_bf16,hf_f32,hf_vpix,hf_f32_vpix}.f32` (not committed): HF's full features `[tokens, 4608]` as little-endian f32 —
  the bf16 tower on HF's pixels, the fp32 tower on HF's pixels (HF's own bf16 error, for scale), and the bf16 and fp32 towers on the
  vLLM-normalised pixels (REXL3's input: the fp32 one is the reference closest to what REXL3 computes). The GPU test compares REXL3's features with them per token (`REXL3_INKLING2_VISION_REF`).

    python gen_vision_ref.py --pack /home/spark/models/Inkling-2-Small-EXL3-4bpw --out /tmp/inkling2-vision-ref

The fixture images are generated here (deterministically) when missing; they are committed.
"""

import argparse
import hashlib
import json
import os
import sys

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open

import transformers
from transformers.models.inkling2.configuration_inkling2 import Inkling2VisionConfig
from transformers.models.inkling2.image_processing_inkling2 import Inkling2ImageProcessor
from transformers.models.inkling2.modeling_inkling2 import Inkling2VisionModel

HERE = os.path.dirname(os.path.abspath(__file__))
CELL, PATCH = 40, 20
# vLLM `_CLIP_MEAN`, `_PROCESSOR_CLIP_STD`, `_CLIP_STD`
CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
PROC_CLIP_STD = np.array([0.26862954, 0.2613026, 0.2757771], np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)
OUT_HIDDEN = 4608
DIRS = 8


def make_images():
    """The fixture images: two RGB (one a multiple of 40, one not), an RGBA with transparent, opaque and partial regions, and a tall
    gray + alpha image."""
    def pattern(w, h, seed):
        y, x = np.mgrid[0:h, 0:w].astype(np.float64)
        r = 127.5 + 120 * np.sin(x / (17 + seed) + y / 41) * np.cos(y / (23 + seed))
        g = 255 * ((x // (24 + seed) + y // 32) % 2) * 0.6 + 60 * np.sin((x + y) / 11)
        b = 255 * np.clip(1 - np.hypot(x - w / 2, y - h / 2) / (0.5 * max(w, h)), 0, 1)
        return np.clip(np.stack([r, g, b], -1), 0, 255).astype(np.uint8)

    out = {}
    out["rgb_480x320.png"] = Image.fromarray(pattern(480, 320, 0), "RGB")
    out["rgb_333x517.png"] = Image.fromarray(pattern(333, 517, 5), "RGB")
    rgb = pattern(300, 220, 9)
    y, x = np.mgrid[0:220, 0:300]
    alpha = np.where(x < 60, 0, np.where(x > 240, 255, np.clip((x - 60) * 255 // 180 + (y % 7), 0, 255))).astype(np.uint8)
    out["rgba_300x220.png"] = Image.fromarray(np.dstack([rgb, alpha]), "RGBA")
    gray = pattern(150, 1000, 3)[..., 0]
    y, x = np.mgrid[0:1000, 0:150]
    a = np.clip(255 - np.abs(y - 500) // 2, 0, 255).astype(np.uint8)
    out["la_150x1000.png"] = Image.fromarray(np.dstack([gray, a]), "LA")
    for name, img in out.items():
        path = os.path.join(HERE, name)
        if not os.path.exists(path):
            img.save(path, optimize=True)
    return sorted(out)


def rgb_of(pil):
    """vLLM `_pil_to_rgb`: an image with transparency data is composited onto the 8-pixel 204/153 checkerboard."""
    if not pil.has_transparency_data:
        return np.array(pil.convert("RGB"), np.uint8)
    rgba = np.array(pil.convert("RGBA")).astype(np.uint16)
    h, w, _ = rgba.shape
    y, x = np.ogrid[:h, :w]
    bg = np.where((x // 8 + y // 8) % 2 == 0, 204, 153).astype(np.uint16)
    a = rgba[:, :, 3:4]
    return ((rgba[:, :, :3] * a + bg[:, :, None] * (255 - a) + 127) // 255).astype(np.uint8)


def raw_cells(rgb):
    """Raw values padded with -1 to whole cells: [rows * cols, 40, 40, 3] int16 (HF's pixel_values layout before normalisation)."""
    h, w, _ = rgb.shape
    rows, cols = -(-h // CELL), -(-w // CELL)
    pad = np.full((rows * CELL, cols * CELL, 3), -1, np.int16)
    pad[:h, :w] = rgb
    return pad.reshape(rows, CELL, cols, CELL, 3).transpose(0, 2, 1, 3, 4).reshape(rows * cols, CELL, CELL, 3), rows, cols


def native_patches(cells):
    """[cells, 40, 40, 3] -> [4 * cells, 1200]: each cell's 2 x 2 native patches in raster order, features (py, px, c)."""
    n = cells.shape[0]
    return cells.reshape(n, 2, PATCH, 2, PATCH, 3).transpose(0, 1, 3, 2, 4, 5).reshape(n * 4, PATCH * PATCH * 3)


def bf16_bits(x):
    b = np.ascontiguousarray(x, np.float32).view(np.uint32).astype(np.uint64)
    return ((b + 0x7FFF + ((b >> 16) & 1)) >> 16).astype(np.uint16)


def bf16_value(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def v_normalise(raw):
    """vLLM `_gather_patches_kernel`: fp32 without FMA, bf16 midpoint, bf16 out (as bits)."""
    v = raw.astype(np.float32)
    c = np.arange(raw.shape[-1]) % 3
    t = bf16_value(bf16_bits((v / np.float32(255.0) - CLIP_MEAN[c]) / PROC_CLIP_STD[c]))
    return bf16_bits(np.float32(2.0) * (t * CLIP_STD[c] + CLIP_MEAN[c]) - np.float32(1.0))


def splitmix_dirs(n):
    """DIRS x n directions in [-1, 1): splitmix64 of k * n + j, top 53 bits."""
    with np.errstate(over="ignore"):
        x = np.arange(DIRS * n, dtype=np.uint64) + np.uint64(0x9E3779B97F4A7C15)
        z = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    return ((z >> np.uint64(11)).astype(np.float64) / 2.0**53 * 2.0 - 1.0).reshape(DIRS, n)


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def load_tower(pack):
    cfg = json.load(open(os.path.join(pack, "config.json")))
    vc = dict(cfg["vision_config"])
    vc.pop("temporal_patch_size", None)
    vc["text_hidden_size"] = cfg["text_config"]["hidden_size"]
    vc["rope_parameters"] = {"rope_type": "axial", "rope_theta": 10000.0}
    config = Inkling2VisionConfig(**vc)
    config._attn_implementation = "sdpa"
    model = Inkling2VisionModel(config).to(torch.bfloat16).eval()
    index = json.load(open(os.path.join(pack, "model.safetensors.index.json")))["weight_map"]
    renames = [
        ("backbone.embeddings.position_embedding", "embeddings.position_embedding.weight"),
        ("backbone.embeddings.", "embeddings."),
        ("backbone.ln_pre.", "pre_layernorm."),
        ("backbone.layers.", "layers."),
        ("proj_in.", "merger.linear_1."),
        ("proj_out.", "merger.linear_2."),
        (".ln_1.", ".layernorm_before."),
        (".ln_2.", ".layernorm_after."),
        (".mlp.c_fc.", ".mlp.fc1."),
        (".mlp.c_proj.", ".mlp.fc2."),
        (".ls_1.gamma", ".lambda_1"),
        (".ls_2.gamma", ".lambda_2"),
    ]
    state = {}
    for name in sorted(k for k in index if k.startswith("model.visual.")):
        with safe_open(os.path.join(pack, index[name]), "pt") as f:
            t = f.get_tensor(name)
        key = name[len("model.visual."):]
        for a, b in renames:
            key = key.replace(a, b)
        state[key] = t
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [m for m in missing if "rotary_emb" not in m]
    if missing or unexpected:
        sys.exit(f"tower weights: missing {missing}, unexpected {unexpected}")
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    os.makedirs(args.out, exist_ok=True)
    names = make_images()
    proc = Inkling2ImageProcessor(**json.load(open(os.path.join(args.pack, "processor_config.json")))["image_processor"])
    model = load_tower(args.pack)
    model32 = load_tower(args.pack).float()
    dirs = splitmix_dirs(OUT_HIDDEN)
    images, formula = [], None
    for name in names:
        pil = Image.open(os.path.join(HERE, name))
        pil.load()
        batch = proc(images=[pil], return_tensors="pt")
        pv, grid = batch["pixel_values"], batch["image_grid_thw"]
        cells, rows, cols = raw_cells(rgb_of(pil))
        assert grid.tolist() == [[1, rows, cols]], (grid.tolist(), rows, cols)
        hf = pv.numpy().astype("<f4")
        # which float32 formula HF's processor applied to the raw values (it fuses rescale and normalise)
        raw32 = cells.astype(np.float32)
        candidates = {
            "(v-127.5)/127.5": (raw32 - np.float32(127.5)) / np.float32(127.5),
            "(v*(1/255)-0.5)/0.5": (raw32 * np.float32(1 / 255) - np.float32(0.5)) / np.float32(0.5),
        }
        hit = [k for k, v in candidates.items() if np.array_equal(v.view(np.uint32), hf.view(np.uint32))]
        if not hit:
            sys.exit(f"{name}: HF's pixel_values match no candidate formula of the raw padded image")
        if formula not in (None, hit[0]):
            sys.exit(f"{name}: HF's formula changed between images")
        formula = hit[0]
        patches = native_patches(cells)
        vbits = v_normalise(patches)
        with torch.no_grad():
            f_bf16 = model(pixel_values=pv, image_grid_thw=grid).pooler_output.float().numpy()
            f_f32 = model32(pixel_values=pv.float(), image_grid_thw=grid).pooler_output.float().numpy()
            vpix = torch.from_numpy(bf16_value(vbits.reshape(-1, 4, PATCH, PATCH, 3)).copy())
            vpix = vpix.reshape(-1, 2, 2, PATCH, PATCH, 3).permute(0, 1, 3, 2, 4, 5).reshape(-1, CELL, CELL, 3)
            f_vpix = model(pixel_values=vpix.to(torch.bfloat16), image_grid_thw=grid).pooler_output.float().numpy()
            f_f32_vpix = model32(pixel_values=vpix.float(), image_grid_thw=grid).pooler_output.float().numpy()
        tokens = rows * cols
        assert f_bf16.shape == (tokens, OUT_HIDDEN)
        stem = name.rsplit(".", 1)[0]
        for tag, f in (("hf_bf16", f_bf16), ("hf_f32", f_f32), ("hf_vpix", f_vpix), ("hf_f32_vpix", f_f32_vpix)):
            f.astype("<f4").tofile(os.path.join(args.out, f"{stem}.{tag}.f32"))
        cos = lambda a, b: (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)
        f64 = f_bf16.astype(np.float64)
        images.append(
            {
                "file": name,
                "mode": pil.mode,
                "width": pil.width,
                "height": pil.height,
                "rows": rows,
                "cols": cols,
                "tokens": tokens,
                "hf_pixel_sha256": sha(hf),
                "raw_sha256": sha(patches.astype("<i2")),
                "v_patches_sha256": sha(vbits.astype("<u2")),
                # HF's own bf16 error (its bf16 tower against its fp32 tower, same pixels): min and mean per-token cosine
                "hf_bf16_vs_f32_cos": [float(cos(f_bf16, f_f32).min()), float(cos(f_bf16, f_f32).mean())],
                "hf_vpix_bf16_vs_f32_cos": [float(cos(f_vpix, f_f32_vpix).min()), float(cos(f_vpix, f_f32_vpix).mean())],
                # what the two pixel normalisations change (both bf16 towers)
                "hf_vpix_vs_hf_pixels_cos": [float(cos(f_vpix, f_bf16).min()), float(cos(f_vpix, f_bf16).mean())],
                "norm": [round(float(v), 4) for v in np.linalg.norm(f64, axis=1)],
                "proj": [[round(float(v), 4) for v in row] for row in f64 @ dirs.T],
            }
        )
        e = images[-1]
        print(f"{name}: {rows} x {cols} = {tokens} tokens, HF bf16 vs fp32 cos min/mean {e['hf_bf16_vs_f32_cos']}, "
              f"on vLLM pixels {e['hf_vpix_bf16_vs_f32_cos']}, vLLM vs HF pixels {e['hf_vpix_vs_hf_pixels_cos']}", flush=True)
    meta = {
        "generator": "testdata/inkling2/vision/gen_vision_ref.py",
        "transformers": transformers.__version__,
        "transformers_commit": "fc00b5b3c9f9306c55908bb546fa3b033a4bfb1d",
        "torch": torch.__version__,
        "attn_implementation": "sdpa",
        "hf_pixel_formula": formula,
        "proj_dirs": f"splitmix64(k * {OUT_HIDDEN} + j) >> 11 / 2^53 * 2 - 1, k < {DIRS}",
        "images": images,
    }
    with open(os.path.join(HERE, "expected.json"), "w") as f:
        json.dump(meta, f, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main()
