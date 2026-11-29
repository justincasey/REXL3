"""Oracle fixtures for the Inkling 2 op kernels (crates/cuda/tests/inkling2_*.rs), from the recipe's oracle over a pack folder.

    python oracle_ops_fixtures.py --oracle RECIPE/oracle --pack PACK --out DIR [--rank 3]

The pack may be one rank's share (experts with E mod 4 == rank plus every shared file): only that rank's experts are run. Every input is
a seeded random value already rounded to its storage dtype; every output is the oracle's own function (inkling2_ref.py) on it, so the
tests compare the GPU kernels with the oracle by tolerance and the Rust float64 references with it to float64 noise. Files are .npy:
float64 holding exactly representable bf16 / fp32 values, int32 indices.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--oracle", required=True)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rank", type=int, default=3)
    a = ap.parse_args()
    sys.path.insert(0, a.oracle)
    import inkling2_ref as ref  # noqa: E402
    from pack import PackExperts, PackIndex, PackWeights  # noqa: E402

    os.makedirs(a.out, exist_ok=True)
    F64 = torch.float64
    r = ref.Rounding()
    cfg = ref.Inkling2Config()
    ix = PackIndex(a.pack)
    w = PackWeights(ix)
    experts = PackExperts(ix)
    model = ref.Inkling2Ref(cfg, w, experts, tp=4)
    g = torch.Generator().manual_seed(20261117)
    H = cfg.hidden_size

    def save(name, t):
        t = t.detach().numpy() if isinstance(t, torch.Tensor) else np.asarray(t)
        np.save(os.path.join(a.out, name + ".npy"), t.astype(np.int32) if t.dtype.kind in "iu" else t.astype(np.float64))

    def randn_bf16(*shape, scale=1.0):
        return r.bf16(torch.randn(*shape, generator=g, dtype=F64) * scale)

    # ---- bf16 linear: rank r's rows of layer 0's wq_du
    x = randn_bf16(3, H)
    rows = slice(1536 * a.rank, 1536 * (a.rank + 1))
    wq = w.tensor("model.llm.layers.0.attn.wq_du.weight")[rows].to(F64)
    save("lin_x", x)
    save("lin_y", r.bf16(x @ wq.T))

    # ---- router of layers 0 and 47, and rank r's MoE partial on the real experts
    for layer in (0, 47):
        pre = f"model.llm.layers.{layer}."
        p = randn_bf16(4, H, scale=3.0)
        x = ref.rmsnorm_w(p, w.tensor(pre + "mlp_norm.weight").to(F64), cfg.eps, r)
        logits = r.f32(x @ w.tensor(pre + "mlp.gate.weight").to(F64).T)
        idx, wt, margin = ref.route(logits, w.tensor(pre + "mlp.gate.bias").to(F64), cfg.top_k, cfg.route_scale, r)
        save(f"moe_l{layer}_x", x)
        save(f"moe_l{layer}_logits", logits)
        save(f"moe_l{layer}_idx", idx)
        save(f"moe_l{layer}_w", wt)
        save(f"moe_l{layer}_margin", margin)
        mine = sorted({int(e) for e in idx.flatten().tolist() if int(e) % 4 == a.rank})
        acc = torch.zeros(x.shape, dtype=F64)
        jobs, rows_of = [], []
        for e in mine:
            tok, slot = torch.nonzero(idx == e, as_tuple=True)
            jobs.append((e, x.numpy()[tok.numpy()]))
            rows_of.append((tok, slot))
        outs = experts.ffn_many(layer, jobs, cfg.gate_softcap, cfg.up_softcap, r)
        for (tok, slot), y in zip(rows_of, outs):
            acc.index_add_(0, tok, torch.from_numpy(y) * wt[tok, slot][:, None])
        save(f"moe_l{layer}_partial{a.rank}", r.bf16(acc))

    # ---- AttnRes mix: layer 5 (global: q/k/v queries [3, H]) with an fp32 P + a partial; layer 7's MLP mix
    blocks = [randn_bf16(5, H, scale=s) for s in (1.0, 4.0)]
    p = randn_bf16(5, H, scale=6.0)
    ad = randn_bf16(5, H, scale=0.5)
    part = r.f32(p + ad)
    q = model.query("model.llm.attn_res.attn_queries.4")
    norms = [w.tensor(f"model.llm.layers.5.{n}_input_norm.weight").to(F64) for n in "qkv"]
    outs = model.mix(blocks, part, q, norms)
    save("mix_src", torch.stack(blocks + [p]))
    save("mix_addend", ad)
    save("mix_q", q)
    save("mix_gamma", torch.stack(norms))
    save("mix_out", torch.stack(outs))
    blocks = [randn_bf16(6, H, scale=s) for s in (1.0, 2.0, 8.0, 3.0)]
    p = randn_bf16(6, H, scale=5.0)
    q = model.query("model.llm.attn_res.mlp_queries.7")
    nrm = [w.tensor("model.llm.layers.7.mlp_norm.weight").to(F64)]
    save("mixm_src", torch.stack(blocks + [p]))
    save("mixm_q", q)
    save("mixm_gamma", torch.stack(nrm))
    save("mixm_out", torch.stack(model.mix(blocks, p, q, nrm)))

    # ---- static conv: layer 0's mlp_sconv over 9 rows from a nonzero state, and the fused residual
    cw = w.tensor("model.llm.layers.0.mlp_sconv.weight").to(F64)[:, 0, :]
    state = randn_bf16(3, H)
    xc = randn_bf16(9, H, scale=2.0)
    y, new_state = ref.static_conv(xc, cw, state, r)
    pr = randn_bf16(9, H, scale=4.0)
    ar = randn_bf16(9, H)
    save("conv_w", cw)
    save("conv_state", state)
    save("conv_x", xc)
    save("conv_y", y)
    save("conv_state_after", new_state)
    save("conv_p", pr)
    save("conv_a", ar)
    save("conv_p_out", r.bf16(r.f32(r.f32(pr + ar) + y)))

    # ---- unembed tail on rank r's vocabulary shard (the padding columns as -inf, the oracle's slice to 200058)
    base, n = 50256 * a.rank, 50256
    h = ref.rmsnorm_w(randn_bf16(2, H, scale=2.0), w.tensor("model.llm.norm.weight").to(F64), cfg.eps, r)
    u = w.row_range("model.llm.unembed.weight", base, base + n).to(F64)
    z = r.f32(h @ u.T)
    logits = r.f32(cfg.final_softcap * torch.tanh(z / cfg.final_softcap))
    logits[:, max(0, cfg.unpadded_vocab_size - base):] = float("-inf")
    save("unembed_h", h)
    save("unembed_logits", logits)
    save("unembed_base", np.array([base, n], dtype=np.int32))
    save("unembed_argmax", ref.greedy(logits) + base)
    print("wrote", len(os.listdir(a.out)), "fixtures to", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
