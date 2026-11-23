#!/usr/bin/env python3
"""The Inkling 2 Mini vision references (`crates/vision/tests/inkling2_loop_preprocess.rs`, `crates/cuda/tests/inkling2_loop_vision.rs`).

Runs HF transformers' own Inkling2 image processor and vision tower (huggingface/transformers@be48e7a0, CPU, the pinned source of
PORT-SPEC section 5) on the Mini pack's real `model.visual.*` weights for the fixture images of `testdata/inkling2/vision`, and writes

* `expected.json` (committed): per image its size, LM grid and token count (HF's `image_grid_thw`), sha256 digests of HF's `pixel_values`
  (fp32), of the raw padded patch tensor (int16, -1 padding, merge order, (py, px, c)), of the vLLM-normalised bf16 patch tensor REXL3
  feeds its tower (`gb_vision::inkling2`) and of the committed reference features, HF's own bf16 error (its bf16 tower against its fp32
  tower, same weights and pixels) and the per-token norms;
* `processor_config.json` (committed): the pack's, which the processor above ran with;
* `expected.tsv` (committed): the same per-image numbers the GPU test reads, one line an image;
* `<image>.ref.f32` (committed, at most 1.1 MB each): the **fp32 tower on the vLLM-normalised pixels**, `[tokens, 2304]` little-endian
  f32 (the reference closest to what REXL3 computes: REXL3's tower is bf16 between ops).

The tower's weights are the pack's: the plain tensors as stored (BF16) and every EXL3 linear (6-bit, with its BF16 bias where it has
one) decoded to its effective float64 weight by the oracle's `exl3.decode_weight` (bit-identical to `gb_exl3::decode_weight`), then cast
to fp32 (bf16 towers: to bf16). Nothing is quantised or rounded beyond that.

    python fetch_vision_pack.py --out target/vision-ref/visionpack
    python gen_vision_ref.py --pack target/vision-ref/visionpack --oracle <recipe>/oracle [--dump DIR]

`--dump DIR` also writes (not committed) HF's bf16 and fp32 features on both pixel normalisations and the fp32 hidden state after
`ln_pre` and after every block of the smallest image, for debugging the GPU tower stage by stage.
"""

import argparse
import hashlib
import json
import os
import shutil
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
# vLLM `_CLIP_MEAN`, `_PROCESSOR_CLIP_STD`, `_CLIP_STD` (the engine's `gb_vision::inkling2` constants)
CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
PROC_CLIP_STD = np.array([0.26862954, 0.2613026, 0.2757771], np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)
OUT_HIDDEN = 2304
IMAGES = ["rgb_333x517.png", "rgb_480x320.png", "rgba_300x220.png", "la_150x1000.png"]

RENAMES = [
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


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def pack_state(pack, oracle):
    """The tower's state dict (float32 values, HF key names): plain tensors as stored, EXL3 groups decoded to their effective weights."""
    sys.path.insert(0, oracle)
    import exl3

    path = os.path.join(pack, "model-vision.safetensors")
    state = {}
    with safe_open(path, "pt") as f:
        names = sorted(f.keys())
        groups = {n[: -len(".trellis")] for n in names if n.endswith(".trellis")}
        plain = [n for n in names if n.rsplit(".", 1)[0] not in groups]

        def key_of(name):
            key = name[len("model.visual."):]
            for a, b in RENAMES:
                key = key.replace(a, b)
            return key

        for name in plain:
            state[key_of(name)] = f.get_tensor(name).float()
        for i, prefix in enumerate(sorted(groups)):
            trellis = f.get_tensor(prefix + ".trellis").numpy().astype(np.int16)
            suh = f.get_tensor(prefix + ".suh").float().numpy().astype(np.float64)
            svh = f.get_tensor(prefix + ".svh").float().numpy().astype(np.float64)
            marker = int(f.get_tensor(prefix + ".mul1").item())
            cb = exl3.codebook_from_marker("mul1", marker)
            w = exl3.decode_weight(trellis, cb, suh, svh)  # [K, N] float64, x @ w
            state[key_of(prefix + ".weight")] = torch.from_numpy(np.ascontiguousarray(w.T)).float()
            if prefix + ".bias" in names:
                state[key_of(prefix + ".bias")] = f.get_tensor(prefix + ".bias").float()
            print(f"  decoded {i + 1}/{len(groups)} {prefix} {tuple(w.shape)}", flush=True)
    return state


def build(pack, state, dtype):
    cfg = json.load(open(os.path.join(pack, "config.json")))
    vc = dict(cfg["vision_config"])
    vc.pop("temporal_patch_size", None)
    vc["text_hidden_size"] = cfg["text_config"]["hidden_size"]
    vc["rope_parameters"] = {"rope_type": "axial", "rope_theta": 10000.0}
    config = Inkling2VisionConfig(**vc)
    config._attn_implementation = "sdpa"
    model = Inkling2VisionModel(config).to(torch.float32).eval()
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [m for m in missing if "rotary_emb" not in m]
    if missing or unexpected:
        sys.exit(f"tower weights: missing {missing}, unexpected {unexpected}")
    return model.to(dtype)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True, help="directory with model-vision.safetensors, config.json, processor_config.json")
    ap.add_argument("--oracle", required=True, help="the recipe's oracle/ directory (exl3.py)")
    ap.add_argument("--images", default=os.path.join(HERE, "..", "..", "inkling2", "vision"))
    ap.add_argument("--out", default=HERE)
    ap.add_argument("--dump", default=None)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    state = pack_state(args.pack, args.oracle)
    os.makedirs(args.out, exist_ok=True)
    shutil.copyfile(os.path.join(args.pack, "processor_config.json"), os.path.join(args.out, "processor_config.json"))
    proc = Inkling2ImageProcessor(**json.load(open(os.path.join(args.pack, "processor_config.json")))["image_processor"])
    model32 = build(args.pack, state, torch.float32)
    model16 = build(args.pack, state, torch.bfloat16)
    images, formula = [], None
    for name in IMAGES:
        pil = Image.open(os.path.join(args.images, name))
        pil.load()
        batch = proc(images=[pil], return_tensors="pt")
        pv, grid = batch["pixel_values"], batch["image_grid_thw"]
        cells, rows, cols = raw_cells(rgb_of(pil))
        assert grid.tolist() == [[1, rows, cols]], (grid.tolist(), rows, cols)
        hf = pv.numpy().astype("<f4")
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
        vpix = torch.from_numpy(bf16_value(vbits.reshape(-1, 4, PATCH, PATCH, 3)).copy())
        vpix = vpix.reshape(-1, 2, 2, PATCH, PATCH, 3).permute(0, 1, 3, 2, 4, 5).reshape(-1, CELL, CELL, 3)
        stem = name.rsplit(".", 1)[0]
        with torch.no_grad():
            f_ref = model32(pixel_values=vpix.float(), image_grid_thw=grid).pooler_output.float().numpy()
            f_vpix16 = model16(pixel_values=vpix.to(torch.bfloat16), image_grid_thw=grid).pooler_output.float().numpy()
            f_hf32 = model32(pixel_values=pv.float(), image_grid_thw=grid).pooler_output.float().numpy()
            f_hf16 = model16(pixel_values=pv, image_grid_thw=grid).pooler_output.float().numpy()
            if args.dump and stem == "rgba_300x220":
                os.makedirs(args.dump, exist_ok=True)
                hs = model32(pixel_values=vpix.float(), image_grid_thw=grid, output_hidden_states=True).hidden_states
                for i, h in enumerate(hs):
                    h.float().numpy().astype("<f4").tofile(os.path.join(args.dump, f"{stem}.block{i}.f32"))
        tokens = rows * cols
        assert f_ref.shape == (tokens, OUT_HIDDEN)
        os.makedirs(args.out, exist_ok=True)
        f_ref.astype("<f4").tofile(os.path.join(args.out, f"{stem}.ref.f32"))
        if args.dump:
            os.makedirs(args.dump, exist_ok=True)
            for tag, f in (("hf_vpix_bf16", f_vpix16), ("hf_f32", f_hf32), ("hf_bf16", f_hf16)):
                f.astype("<f4").tofile(os.path.join(args.dump, f"{stem}.{tag}.f32"))
        cos = lambda a, b: (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)
        rel = lambda a, b: float((np.abs(a.astype(np.float64) - b).max(1) / np.sqrt((b.astype(np.float64) ** 2).mean(1))).max())
        f64 = f_ref.astype(np.float64)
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
                "ref_f32_sha256": sha(f_ref.astype("<f4")),
                # HF's own bf16 error on the vLLM pixels (its bf16 tower against the fp32 reference): min and mean per-token cosine
                "hf_bf16_vs_ref_cos": [float(cos(f_vpix16, f_ref).min()), float(cos(f_vpix16, f_ref).mean())],
                "hf_bf16_vs_ref_max_err_over_row_rms": rel(f_vpix16, f_ref),
                # what the two pixel normalisations change (both fp32 towers)
                "hf_pixels_vs_ref_cos": [float(cos(f_hf32, f_ref).min()), float(cos(f_hf32, f_ref).mean())],
                "hf_bf16_on_hf_pixels_vs_ref_cos": [float(cos(f_hf16, f_ref).min()), float(cos(f_hf16, f_ref).mean())],
                "row_rms_min_max": [float(np.sqrt((f64 ** 2).mean(1)).min()), float(np.sqrt((f64 ** 2).mean(1)).max())],
                "norm": [round(float(v), 4) for v in np.linalg.norm(f64, axis=1)],
            }
        )
        e = images[-1]
        print(f"{name}: {rows} x {cols} = {tokens} tokens, HF bf16 vs fp32 cos min/mean {e['hf_bf16_vs_ref_cos']}, "
              f"largest error over its row rms {e['hf_bf16_vs_ref_max_err_over_row_rms']:.3e}", flush=True)
    meta = {
        "generator": "testdata/inkling2_loop/vision/gen_vision_ref.py",
        "pack": "vcruz305/Inkling-2-Mini-SAGE-REXL3-4.23bpw@44c78c9d229b43dd45e41506071b9f5f939bed44",
        "transformers": transformers.__version__,
        "transformers_commit": "be48e7a0b63d2ff22ce1ebccbccbd0374c1592ef",
        "torch": torch.__version__,
        "attn_implementation": "sdpa",
        "hf_pixel_formula": formula,
        "out_hidden": OUT_HIDDEN,
        "reference": "fp32 tower on the vLLM-normalised pixels, EXL3 linears at their effective float64 weights cast to fp32",
        "images": images,
    }
    with open(os.path.join(args.out, "expected.json"), "w") as f:
        json.dump(meta, f, indent=1)
        f.write("\n")
    # the GPU test's compact view (no JSON reader in that crate): file, LM rows, cols, tokens, HF bf16 tower's cosine min and mean and
    # largest error over its row rms against the fp32 reference (the scale the engine is held to), sha256 of the reference features
    with open(os.path.join(args.out, "expected.tsv"), "w") as f:
        for e in images:
            f.write("\t".join([e["file"], str(e["rows"]), str(e["cols"]), str(e["tokens"]), repr(e["hf_bf16_vs_ref_cos"][0]),
                               repr(e["hf_bf16_vs_ref_cos"][1]), repr(e["hf_bf16_vs_ref_max_err_over_row_rms"]), e["ref_f32_sha256"]]) + "\n")


if __name__ == "__main__":
    main()
