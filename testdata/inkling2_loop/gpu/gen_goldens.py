"""Compact goldens for the dense Inkling 2 Mini GPU ops (crates/cuda/tests/inkling2_ops.rs), from the recipe's oracle and REAL tensors of the
pinned pack, read by HTTP range (public repository, no credentials, no file downloaded whole).

    RECIPE/oracle/.venv/bin/python gen_goldens.py --oracle RECIPE/oracle --out . [dense|controllers|msgmix]...

Inputs are never stored: a seeded recipe (`recipe_x`, mirrored by `inkling2_support::recipe_*` in the tests) makes them in both languages
from integer arithmetic and exact fp32 operations, so only outputs are committed (each file well under 2 MB).

  dense_<tag>.bin     a dense EXL3 linear on 8 input rows over a few 128-column strips of the real tensor (the strips are decoded from their own
                      trellis columns): y_exact = the oracle's float64 `x . W_eff` (bias in float64), y_emul = the same with the rotated input
                      rounded to fp16 and the bias to fp16, which is what the engine's kernels store (NUMERICS `exl3_fp16`), each also as
                      bf16 bits. Layout: b"I2LDENSE", u32 k n m ns has_bias, u32 strips[ns], f64 y_exact[m*ns*128], f64 y_emul[..],
                      u16 bf16(y_exact)[..], u16 bf16(y_emul)[..] (little endian; rows are inputs, columns the strips in order).
  controllers.bin     the oracle's `Inkling2LoopRef.blend` (the controllers of layers 6-17, all four streams, real weights) on recipe inputs
                      dest, msg (fp32), 2 rows, then the layer RMSNorm with a recipe gamma: b"I2LCTRL\\0", u32 h rows ncase, per case
                      u32 layer, u32 stream, f32 blend[rows*h], u16 out_bf16[rows*h].
  msgmix.bin          the oracle's message mix (`mix_raw` with `message_queries()`, real queries) of a 2-source bf16 bank, 4 queries a core layer:
                      b"I2LMSGMX", u32 h rows ncase, per case u32 layer, f32 m[4*rows*h].
"""

from __future__ import annotations

import argparse
import os
import struct
import sys

import numpy as np

GAMMA = np.uint64(0x9E3779B97F4A7C15)
M1 = np.uint64(0xBF58476D1CE4E5B9)
M2 = np.uint64(0x94D049BB133111EB)
ROWS_DENSE = 8
STREAMS = ("attn", "k", "v", "mlp")

# (tag, tensor prefix, k, n, bias)
LAYER = 11
DENSE = [
    ("attn_wq_du", f"model.llm.layers.{LAYER}.attn.wq_du", 2304, 3072, False),
    ("attn_wk_dv", f"model.llm.layers.{LAYER}.attn.wk_dv", 2304, 1024, False),
    ("attn_wv_dv", f"model.llm.layers.{LAYER}.attn.wv_dv", 2304, 1024, False),
    ("attn_wo_ud", f"model.llm.layers.{LAYER}.attn.wo_ud", 3072, 2304, False),
    ("attn_gate_attn", f"model.llm.layers.{LAYER}.attn.gate_attn", 2304, 3072, False),
    ("attn_wr_du", f"model.llm.layers.{LAYER}.attn.wr_du", 2304, 384, False),
    ("unembed", "model.llm.unembed", 2304, 201088, False),
    ("vis_q_proj", "model.visual.backbone.layers.0.self_attn.q_proj", 1024, 1024, True),
    ("vis_c_fc", "model.visual.backbone.layers.0.mlp.c_fc", 1024, 4096, True),
    ("vis_c_proj", "model.visual.backbone.layers.0.mlp.c_proj", 4096, 1024, True),
    ("vis_proj_in", "model.visual.proj_in", 4096, 4096, False),
    ("vis_proj_out", "model.visual.proj_out", 4096, 2304, False),
]


def fnv1a64(s: str) -> np.uint64:
    h = 0xCBF29CE484222325
    for b in s.encode():
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return np.uint64(h)


def recipe_u(name: str, n: int) -> np.ndarray:
    """n values in [-1, 1) as fp32, exact: splitmix64 of seed + (i + 1) * GAMMA, the top 24 bits."""
    seed = fnv1a64(name)
    with np.errstate(over="ignore"):
        z = seed + (np.arange(n, dtype=np.uint64) + np.uint64(1)) * GAMMA
        z = (z ^ (z >> np.uint64(30))) * M1
        z = (z ^ (z >> np.uint64(27))) * M2
        z = z ^ (z >> np.uint64(31))
    u = (z >> np.uint64(40)).astype(np.float32) / np.float32(16777216.0)
    return u * np.float32(2.0) - np.float32(1.0)


def np_bf16(x: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(x, dtype=np.float32)
    b = a.view(np.uint32).astype(np.uint64)
    b = (b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000
    return b.astype(np.uint32).view(np.float32)


def bf16_bits(x: np.ndarray) -> np.ndarray:
    return (np.ascontiguousarray(np_bf16(x)).view(np.uint32) >> 16).astype(np.uint16)


def recipe_bf16(name: str, n: int, amp: float) -> np.ndarray:
    """fp32 array holding bf16 values."""
    return np_bf16(recipe_u(name, n) * np.float32(amp))


def recipe_f32(name: str, n: int, amp: float) -> np.ndarray:
    return recipe_u(name, n) * np.float32(amp)


def recipe_gamma(name: str, n: int) -> np.ndarray:
    return np_bf16(np.float32(1.0) + recipe_u(name, n) * np.float32(0.25))


def np_f16(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=np.float64).astype(np.float32).astype(np.float16).astype(np.float64)


def pick_strips(tag: str, ns: int) -> list[int]:
    if ns <= 6:
        return list(range(ns))
    if tag == "unembed":  # 1562 holds token 200058 (the real-vocabulary edge), 1570 is the last strip (padding columns only)
        return [0, 500, 1000, 1562, 1570]
    return sorted({0, 1, ns // 3, 2 * ns // 3, ns - 2, ns - 1})


class Remote:
    def __init__(self, oracle: str):
        sys.path.insert(0, oracle)
        sys.path.insert(0, os.path.join(oracle, "tools"))
        import exl3  # noqa: E402
        import verify_exl3_real as v  # noqa: E402

        self.exl3, self.v = exl3, v
        self.headers = {fn: v.remote_header(fn) for fn in v.FILES[:2]}
        self.ver = v.Verifier("", self.headers)

    def plain_bf16(self, name: str) -> np.ndarray:
        fn, e = self.ver.where[name]
        return self.v.arr(fn, e)  # uint16 bf16 bits (or float for F32 via arr's NP table)

    def plain_f32(self, name: str) -> np.ndarray:
        fn, e = self.ver.where[name]
        assert e.dtype == "F32", e.dtype
        raw = self.v.get(fn, e.start, e.start + e.nbytes)
        return np.frombuffer(raw, dtype=np.float32)


def bf16_from_bits(b: np.ndarray) -> np.ndarray:
    return (b.astype(np.uint32) << 16).view(np.float32)


def gen_dense(r: Remote, out: str, only: set[str] | None) -> None:
    ex = r.exl3
    for tag, prefix, k, n, bias in DENSE:
        if only and tag not in only:
            continue
        nstrips = n // 128
        strips = pick_strips(tag, nstrips)
        x = recipe_bf16(f"dense_x_{tag}", ROWS_DENSE * k, 2.0).reshape(ROWS_DENSE, k).astype(np.float64)
        ye, ym = [], []
        full = None
        for s in strips:
            if tag == "unembed":
                g = r.ver.fetch_group(prefix, (s * 128, (s + 1) * 128))
                c0 = 0
            else:
                if full is None:
                    full = r.ver.fetch_group(prefix)
                g, c0 = full, s * 128
            tr, suh, svh = g["trellis"], g["suh"].astype(np.float64), g["svh"].astype(np.float64)
            assert tr.shape[0] * 16 == k, (tag, tr.shape, k)
            cb = ex.codebook_from_marker("mul1", int(g["mul1"].view(np.uint32)))
            assert ex.bits_from_trellis(tr) == 6.0
            tr_s = tr[:, c0 // 16:(c0 + 128) // 16]
            sv_s = svh[c0:c0 + 128] if svh.shape[0] == n else svh
            wq = ex.unpack(tr_s, cb).view(np.float16).astype(np.float64)
            y_exact = ex.forward(x, wq, suh, sv_s, None)
            y_emul = ex.forward(x, wq, suh, sv_s, np_f16)
            if bias:
                bits = r.plain_bf16(prefix + ".bias")[s * 128:(s + 1) * 128]
                b64 = bf16_from_bits(bits).astype(np.float64)
                y_exact = y_exact + b64[None, :]
                y_emul = y_emul + np_f16(b64)[None, :]
            ye.append(y_exact)
            ym.append(y_emul)
        ye, ym = np.concatenate(ye, axis=1), np.concatenate(ym, axis=1)
        path = os.path.join(out, f"dense_{tag}.bin")
        with open(path, "wb") as f:
            f.write(b"I2LDENSE")
            f.write(struct.pack("<5I", k, n, ROWS_DENSE, len(strips), int(bias)))
            f.write(np.asarray(strips, dtype="<u4").tobytes())
            f.write(ye.astype("<f8").tobytes())
            f.write(ym.astype("<f8").tobytes())
            f.write(bf16_bits(ye).astype("<u2").tobytes())
            f.write(bf16_bits(ym).astype("<u2").tobytes())
        print(f"{tag}: k={k} n={n} strips={strips} -> {path} ({os.path.getsize(path)} bytes); "
              f"max |exact-emul| / rms = {np.abs(ye - ym).max() / np.sqrt((ye ** 2).mean()):.3e}")


def gen_controllers(r: Remote, out: str, h: int = 2304, rows: int = 2) -> None:
    import torch

    sys.path.insert(0, os.path.dirname(os.path.dirname(r.v.__file__)))
    import inkling2_ref as ref  # noqa: E402

    F64 = torch.float64
    cases = []
    tensors: dict[str, torch.Tensor] = {}
    for layer in range(6, 18):
        for s in STREAMS:
            for part in ("down_weight", "gain_weight", "forget_weight"):
                name = f"model.llm.layers.{layer}.controllers.{s}.{part}"
                bits = r.plain_bf16(name)
                tensors[name] = torch.from_numpy(bf16_from_bits(bits).astype(np.float64))
    shapes = {"down_weight": (64, 2 * h), "gain_weight": (h, 64), "forget_weight": (h, 64)}
    for name in tensors:
        tensors[name] = tensors[name].reshape(shapes[name.rsplit(".", 1)[1]])
    model = ref.Inkling2LoopRef(ref.Inkling2LoopConfig(), ref.DictWeights(tensors), None)
    for layer in range(6, 18):
        for si, s in enumerate(STREAMS):
            tag = f"l{layer}_{s}"
            dest = recipe_f32(f"ctrl_dest_{tag}", rows * h, 3.0).reshape(rows, h).astype(np.float64)
            msg = recipe_f32(f"ctrl_msg_{tag}", rows * h, 1.0).reshape(rows, h).astype(np.float64)
            gamma = recipe_gamma("ctrl_gamma", h).astype(np.float64)
            blend = model.blend(layer, s, torch.from_numpy(dest), torch.from_numpy(msg))
            normed = ref.rmsnorm_w(blend, torch.from_numpy(gamma), 1e-6, model.r)
            cases.append((layer, si, blend.numpy().astype(np.float32), bf16_bits(normed.numpy())))
    path = os.path.join(out, "controllers.bin")
    with open(path, "wb") as f:
        f.write(b"I2LCTRL\0")
        f.write(struct.pack("<3I", h, rows, len(cases)))
        for layer, si, bl, nb in cases:
            f.write(struct.pack("<2I", layer, si))
            f.write(bl.astype("<f4").tobytes())
            f.write(nb.astype("<u2").tobytes())
    print(f"controllers: {len(cases)} cases -> {path} ({os.path.getsize(path)} bytes)")


def gen_msgmix(r: Remote, out: str, h: int = 2304, rows: int = 2) -> None:
    import torch

    sys.path.insert(0, os.path.dirname(os.path.dirname(r.v.__file__)))
    import inkling2_ref as ref  # noqa: E402

    tensors = {
        "model.llm.middle_cycle_cross_pass_queries": torch.from_numpy(r.plain_f32("model.llm.middle_cycle_cross_pass_queries").copy()),
        "model.llm.middle_cycle_cross_pass_kv_queries": torch.from_numpy(r.plain_f32("model.llm.middle_cycle_cross_pass_kv_queries").copy()),
    }
    model = ref.Inkling2LoopRef(ref.Inkling2LoopConfig(), ref.DictWeights(tensors), None)
    mq = model.message_queries()  # [12, 4, h] fp32, pre-scaled
    cases = []
    for layer in range(6, 18):
        j = layer - 6
        s0 = recipe_bf16(f"msg_src0_l{layer}", rows * h, 2.0).reshape(rows, h).astype(np.float64)
        s1 = recipe_bf16(f"msg_src1_l{layer}", rows * h, 1.5).reshape(rows, h).astype(np.float64)
        m = model.mix_raw([torch.from_numpy(s0)], torch.from_numpy(s1), mq[j])  # [4, rows, h] float64
        cases.append((layer, m.numpy().astype(np.float32)))
    path = os.path.join(out, "msgmix.bin")
    with open(path, "wb") as f:
        f.write(b"I2LMSGMX")
        f.write(struct.pack("<3I", h, rows, len(cases)))
        for layer, m in cases:
            f.write(struct.pack("<I", layer))
            f.write(m.astype("<f4").tobytes())
    print(f"msgmix: {len(cases)} cases -> {path} ({os.path.getsize(path)} bytes)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--oracle", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("what", nargs="*", help="dense[:tag,tag] controllers msgmix (default: all)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    r = Remote(a.oracle)
    what = a.what or ["dense", "controllers", "msgmix"]
    for w in what:
        if w.startswith("dense"):
            only = set(w.split(":", 1)[1].split(",")) if ":" in w else None
            gen_dense(r, a.out, only)
        elif w == "controllers":
            gen_controllers(r, a.out)
        elif w == "msgmix":
            gen_msgmix(r, a.out)
        else:
            raise SystemExit(f"unknown {w}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
