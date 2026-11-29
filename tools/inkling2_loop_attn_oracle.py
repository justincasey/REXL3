#!/usr/bin/env python3
"""Writes testdata/inkling2_loop/attn_oracle_{local,global}.bin: outputs of the recipe oracle's attention
(`Inkling2LoopRef.attention`, float64 with bf16/fp32 storage points; the global layer with the `kv8` emulation, the local one with
default Emulation; docs/NUMERICS.md) at the Mini
geometry (24 query heads, 8 KV heads, GQA 3, head dim 128), which the engine's attention kernel tests compare with the CPU
reference and the kernels.

The oracle runs one layer visit (layer 0 local, layer 5 global of the default 24-layer config), and its projections are
selection matrices, so the attention sees exactly the bf16 inputs the Rust side generates: q, r, gate and sink are columns of
x_q; k and the dynamic K taps are columns of x_k (likewise V); `wo` is the identity on the 3,072 output columns. Inputs come
from the splitmix64 stream of the Rust test `common::Rng`, so nothing but the outputs is stored.

File: magic `I2AO`, u32 version 1, u32 T, u32 n_kept, then per kept row u32 position + 3072 bf16 bits (little endian).

    oracle/.venv/bin/python tools/inkling2_loop_attn_oracle.py --oracle <recipe>/oracle --out testdata/inkling2_loop
"""
from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

import numpy as np

GOLDEN = np.uint64(0x9E3779B97F4A7C15)
NQ, NKV, D, DR, REL = 24, 8, 128, 16, 1024
KVD = NKV * D
QROW = NQ * D
XQ = QROW + NQ * DR + QROW + NQ  # q | r | gate | sink
XK = KVD + NKV * 4  # k raw | dynamic taps
DRAWS_PER_ROW = 1 + QROW + NQ * DR + QROW + NQ + KVD + KVD + 32 + 32
T = 1300
SEEDS = {"local": (1101, 1202), "global": (1303, 1404)}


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
    s = Stream(seed, QROW + NQ * DR + DR * REL + 2 * KVD * 4)
    w = {
        "q_scale": uniform(s.take(QROW), 0.5, 1.5).reshape(NQ, D),
        "r_scale": uniform(s.take(NQ * DR), 0.5, 1.5).reshape(NQ, DR),
        "rel_proj": uniform(s.take(DR * REL), -1.0, 1.0).reshape(DR, REL),
        "k_conv": uniform(s.take(4 * KVD), -0.6, 0.6),
        "v_conv": uniform(s.take(4 * KVD), -0.6, 0.6),
    }
    for kv in ("k_conv", "v_conv"):
        # local: [1024 channels][4 taps]; global: static_w [4 lags][1024 channels]
        w[kv] = w[kv].reshape(4, KVD) if glb else w[kv].reshape(KVD, 4)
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
        k = uniform(s.take(KVD), -3.0, 3.0)
        v = uniform(s.take(KVD), -3.0, 3.0)
        dk = uniform(s.take(32), -0.5, 0.5)
        dv = uniform(s.take(32), -0.5, 0.5)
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
    from inkling2_ref import DictWeights, Emulation, Inkling2LoopConfig, Inkling2LoopRef

    glb = kind == "global"
    seed_w, seed_x = SEEDS[kind]
    w = weights(seed_w, glb)
    xq, xk, xv = rows(seed_x)
    h = XQ  # the oracle's hidden width: x_k and x_v are zero-padded to it
    cfg = Inkling2LoopConfig(hidden_size=h, num_heads=NQ, num_kv_heads=NKV, head_dim=D, d_rel=DR, rel_extent=REL,
                             sliding_window=REL, log_scaling_n_floor=8192.0, log_scaling_alpha=0.1)
    layer = 5 if glb else 0
    visit = next(v for v in cfg.visits() if v.layer == layer)
    assert visit.is_global == glb
    bf = lambda a: torch.tensor(a, dtype=torch.float64).to(torch.bfloat16)  # noqa: E731
    p = f"model.llm.layers.{layer}.attn."
    t = {
        p + "wq_du.weight": select(QROW, h, 0),
        p + "wr_du.weight": select(NQ * DR, h, QROW),
        p + "gate_attn.weight": select(QROW, h, QROW + NQ * DR),
        p + "attn_sink_proj.weight": select(NQ, h, 2 * QROW + NQ * DR),
        p + "wk_dv.weight": select(KVD, h, 0),
        p + "wv_dv.weight": select(KVD, h, 0),
        p + "wo_ud.weight": torch.eye(h, QROW, dtype=torch.float64).to(torch.bfloat16),
        p + "q_l2_clip.scale": bf(w["q_scale"]),
        p + "rel_l2_clip.scale": bf(w["r_scale"]),
        p + "rel_logits_proj.proj": bf(w["rel_proj"]),
    }
    for kv in ("k", "v"):
        if glb:
            t[p + f"{kv}_sconv.static_w"] = bf(w[f"{kv}_conv"])
            t[p + f"{kv}_sconv.weight_proj"] = select(NKV * 4, h, KVD)
        else:
            t[p + f"{kv}_sconv.weight"] = bf(w[f"{kv}_conv"]).reshape(KVD, 1, 4)
    # global layers store K and V as int8 in the engine (the numerics notes `kv8`): the oracle reads them back from that store, so the
    # kernels are compared with the oracle's emulation of their storage, not with an exact bf16 cache; local layers stay bf16 and exact
    ref = Inkling2LoopRef(cfg, DictWeights(t), experts=None, emulate=Emulation(kv8=True) if glb else None)
    cache = ref.new_cache()
    pad = lambda x: torch.tensor(np.pad(x, ((0, 0), (0, h - x.shape[1]))), dtype=torch.float64)  # noqa: E731
    q64, k64, v64 = torch.tensor(xq), pad(xk), pad(xv)
    outs = []
    # chunks as a serving engine would cut them (the oracle's result does not depend on it)
    for a, b in ((0, 700), (700, 701), (701, 1031), (1031, T)):
        pos = torch.arange(a, b)
        outs.append(ref.attention(visit, q64[a:b], k64[a:b], v64[a:b], pos, cache.layers[visit.index])[:, :QROW])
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
