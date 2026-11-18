#!/usr/bin/env python3
"""Writes testdata/inkling2/attn_oracle_{local,global}.bin: outputs of the recipe oracle's attention (`Inkling2Ref.attention`,
float64 with bf16/fp32 storage points; docs/NUMERICS.md U5) for one tensor-parallel rank's geometry, which
crates/cuda/tests/inkling2_attn_oracle.rs compares with the CPU reference (`gb_cuda::inkling2_attn_ref`) and the kernels.

The oracle runs at tp = 1 with 12 query heads and 2 KV heads (one rank of the real model), and its projections are selection
matrices, so the attention sees exactly the bf16 inputs the Rust side generates: q, r, gate and sink are columns of x_q; k and the
dynamic K taps are columns of x_k (likewise V); `wo` is the identity on the 1,536 output columns. Inputs come from the splitmix64
stream of crates/cuda/tests/common (`Rng`), so nothing but the outputs is stored.

    oracle/.venv/bin/python tools/inkling2_attn_oracle.py --oracle <recipe>/oracle --out testdata/inkling2
"""
from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

import numpy as np

GOLDEN = np.uint64(0x9E3779B97F4A7C15)
NQ, NKV, D, DR, REL = 12, 2, 128, 16, 1024
QROW = NQ * D
XQ = QROW + NQ * DR + QROW + NQ  # q | r | gate | sink
XK = NKV * D + NKV * 4  # k raw | dynamic taps
DRAWS_PER_ROW = 1 + QROW + NQ * DR + QROW + NQ + 256 + 256 + 8 + 8
T = 1300
SEEDS = {"local": (101, 202), "global": (303, 404)}


def splitmix(seed: int, n: int) -> np.ndarray:
    """The first n outputs of common::Rng(seed).next_u64()."""
    with np.errstate(over="ignore"):
        z = np.uint64(seed) + GOLDEN * np.arange(1, n + 1, dtype=np.uint64)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def uniform(u: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """common::Rng::uniform in f32: lo + (hi - lo) * ((u >> 40) / 2^24), then rounded to bf16 (nearest even), as f64."""
    lo32, hi32 = np.float32(lo), np.float32(hi)
    x = lo32 + (hi32 - lo32) * ((u >> np.uint64(40)).astype(np.float32) / np.float32(16777216.0))
    b = x.astype(np.float32).view(np.uint32).astype(np.uint64)
    b = ((b + 0x7FFF + ((b >> np.uint64(16)) & np.uint64(1))) & np.uint64(0xFFFF0000)).astype(np.uint32)
    return b.view(np.float32).astype(np.float64)


class Stream:
    def __init__(self, seed: int, n: int):
        self.u = splitmix(seed, n)
        self.i = 0

    def take(self, n: int) -> np.ndarray:
        v = self.u[self.i:self.i + n]
        self.i += n
        return v


def weights(seed: int, glb: bool) -> dict[str, np.ndarray]:
    s = Stream(seed, QROW + NQ * DR + DR * REL + 2048)
    w = {
        "q_scale": uniform(s.take(QROW), 0.5, 1.5).reshape(NQ, D),
        "r_scale": uniform(s.take(NQ * DR), 0.5, 1.5).reshape(NQ, DR),
        "rel_proj": uniform(s.take(DR * REL), -1.0, 1.0).reshape(DR, REL),
        "k_conv": uniform(s.take(1024), -0.6, 0.6),
        "v_conv": uniform(s.take(1024), -0.6, 0.6),
    }
    for kv in ("k_conv", "v_conv"):
        # local: [256 channels][4 taps]; global: static_w [4 lags][256 channels]
        w[kv] = w[kv].reshape(4, 256) if glb else w[kv].reshape(256, 4)
    return w


def rows(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """x_q [T, XQ], x_k [T, XK], x_v [T, XK] of the stream, draws in this order per row: the amplitude pick, q, r, gate, sink,
    k, v, dyn_k, dyn_v."""
    s = Stream(seed, T * DRAWS_PER_ROW)
    xq, xk, xv = np.zeros((T, XQ)), np.zeros((T, XK)), np.zeros((T, XK))
    for t in range(T):
        amp = [0.4, 1.0, 3.0][int(s.take(1)[0] % np.uint64(3))]
        q = uniform(s.take(QROW), -amp, amp)
        r = uniform(s.take(NQ * DR), -2 * amp, 2 * amp)
        g = uniform(s.take(QROW), -3.0, 3.0)
        sk = uniform(s.take(NQ), -2.0, 8.0)
        k = uniform(s.take(256), -3.0, 3.0)
        v = uniform(s.take(256), -3.0, 3.0)
        dk = uniform(s.take(8), -0.5, 0.5)
        dv = uniform(s.take(8), -0.5, 0.5)
        xq[t] = np.concatenate([q, r, g, sk])
        xk[t] = np.concatenate([k, dk])
        xv[t] = np.concatenate([v, dv])
    return xq, xk, xv


def select(n_out: int, width: int, first_col: int):
    import torch

    m = torch.zeros(n_out, width, dtype=torch.float64)
    m[torch.arange(n_out), first_col + torch.arange(n_out)] = 1.0
    return m.to(torch.bfloat16)


def run(oracle: Path, kind: str) -> tuple[np.ndarray, np.ndarray]:
    sys.path.insert(0, str(oracle))
    import torch
    from inkling2_ref import DictWeights, Inkling2Config, Inkling2Ref

    glb = kind == "global"
    seed_w, seed_x = SEEDS[kind]
    w = weights(seed_w, glb)
    xq, xk, xv = rows(seed_x)
    h = XQ  # the oracle's hidden width: x_k and x_v are zero-padded to it
    cfg = Inkling2Config(hidden_size=h, num_layers=1, num_heads=NQ, num_kv_heads=NKV, head_dim=D, d_rel=DR, rel_extent=REL,
                         sliding_window=REL, local_layer_ids=() if glb else (0,))
    bf = lambda a: torch.tensor(a, dtype=torch.float64).to(torch.bfloat16)  # noqa: E731
    p = "model.llm.layers.0.attn."
    t = {
        p + "wq_du.weight": select(QROW, h, 0),
        p + "wr_du.weight": select(NQ * DR, h, QROW),
        p + "gate_attn.weight": select(QROW, h, QROW + NQ * DR),
        p + "attn_sink_proj.weight": select(NQ, h, 2 * QROW + NQ * DR),
        p + "wk_dv.weight": select(256, h, 0),
        p + "wv_dv.weight": select(256, h, 0),
        p + "wo_ud.weight": torch.eye(h, QROW, dtype=torch.float64).to(torch.bfloat16),
        p + "q_l2_clip.scale": bf(w["q_scale"]),
        p + "rel_l2_clip.scale": bf(w["r_scale"]),
        p + "rel_logits_proj.proj": bf(w["rel_proj"]),
    }
    for kv in ("k", "v"):
        if glb:
            t[p + f"{kv}_sconv.static_w"] = bf(w[f"{kv}_conv"])
            t[p + f"{kv}_sconv.weight_proj"] = select(NKV * 4, h, 256)
        else:
            t[p + f"{kv}_sconv.weight"] = bf(w[f"{kv}_conv"]).reshape(256, 1, 4)
    ref = Inkling2Ref(cfg, DictWeights(t), experts=None, tp=1)
    cache = ref.new_cache()
    pad = lambda x: torch.tensor(np.pad(x, ((0, 0), (0, h - x.shape[1]))), dtype=torch.float64)  # noqa: E731
    q64, k64, v64 = torch.tensor(xq), pad(xk), pad(xv)
    outs = []
    # chunks as a serving engine would cut them (the oracle's result does not depend on it)
    for a, b in ((0, 700), (700, 701), (701, 1031), (1031, T)):
        pos = torch.arange(a, b)
        outs.append(ref.attention(0, q64[a:b], k64[a:b], v64[a:b], pos, cache.layers[0])[:, :QROW])
    out = torch.cat(outs).to(torch.float32).numpy()
    keep = sorted(set(range(40)) | set(range(0, T, 37)) | set(range(T - 40, T)))
    bits = (out[keep].view(np.uint32) >> 16).astype(np.uint16)
    return np.array(keep, dtype=np.uint32), bits


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--oracle", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    for kind in ("local", "global"):
        pos, bits = run(a.oracle, kind)
        with open(a.out / f"attn_oracle_{kind}.bin", "wb") as f:
            f.write(b"I2AO" + struct.pack("<III", 1, T, len(pos)))
            for i, p in enumerate(pos):
                f.write(struct.pack("<I", int(p)))
                f.write(bits[i].astype("<u2").tobytes())
        print(f"{kind}: {len(pos)} rows of {T}")


if __name__ == "__main__":
    main()
