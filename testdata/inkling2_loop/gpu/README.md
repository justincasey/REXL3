# MoE GPU goldens (layers 12, 22 and 23)

Golden values for the GPU test of the engine's MoE kernels on REAL expert tensors of Inkling-2-Mini
(`vcruz305/Inkling-2-Mini-SAGE-REXL3-4.23bpw` @ `44c78c9d229b43dd45e41506071b9f5f939bed44`). SAGE is our own
mixed-precision quantization method for EXL3. The method is not published. The values come from the Python oracle
(an independent float64 CPU reference), not from the engine.

Files: `moe_layer12.safetensors`, `moe_layer22.safetensors`, `moe_layer23.safetensors` (same tensor set; each 593788 bytes).

| tensor | dtype | shape | meaning |
|---|---|---|---|
| `x` | BF16 | [16, 2304] | `mlp_in`-like activations: p = 3*N(0,1) (seeded numpy RNG, seed `[20261122, layer]`), x = bf16(p * rsqrt(mean(p^2)+1e-6) * gamma), gamma = the layer's real `mlp_norm.weight`; stored bf16-rounded |
| `pick` | I32 | [16, 8] | routed experts per row, router slot order (descending score for rows 0..11) |
| `wts` | F32 | [16, 8] | routing weights per slot (positive, sum 8.0 per row); the same numbers feed the oracle FFN and the engine |
| `ktab` | I32 | [128, 3] | K (bits) of (gate, up, down) per expert = trellis last dim / 16 |
| `out_exact` | F32 | [16, 2304] | rank partial: oracle default rounding (bf16 act, f32 g/u), bf16-rounded value stored as f32 |
| `out_fp16in` | F32 | [16, 2304] | same with fp16 GEMM inputs (`expert_ffn(..., fp16_in=True)`, the engine's fp16 inputs) |
| `y_rows` | I32 | [3] | = [0, 1, 12] |
| `y_exact` | F32 | [3, 8, 2304] | unweighted per-pair down output y (float64 oracle value cast to f32) for rows `y_rows`, slot order, `exact` variant |

Metadata strings in each file record the generator command, pack repo/revision, layer, seed, caps, rounding.

## Semantics

- Constants (from `config.json`): hidden 2304, expert inter 1152, 128 routed experts, top-8, route scale 8.0, gate cap 4.0,
  up cap 25.0.
- Expert FFN (oracle `expert_ffn`): g, u = EXL3 gate/up of x rounded to f32; act = softcap(g,4) * sigmoid(g) * softcap(u,25)
  (sigmoid on raw g) rounded to bf16; y = EXL3 down(act) in float64. `fp16in`: each EXL3 layer's rotated input is
  rounded to fp16 before the W_q product.
- Rows 0..11: real router of the layer (`mlp.gate.weight` bf16 [128,2304], `mlp.gate.bias` f32 [128]): logits rounded to
  f32, select by sigmoid(logit)+bias (stable sort, ties to the lower index), weights = 8 * sigmoid / sum of the selected
  sigmoids rounded to f32 (the oracle's `route`).
- Rows 12..15: FORCED routes (seeded RNG): 8 distinct experts, random positive weights summing to 8, sorted descending.
  Row 12 holds the whole smallest class of the layer.
- Rank partial (oracle `Inkling2LoopRef.combine`, TP1): float64 accumulation of w_j * y_j over experts in ASCENDING EXPERT
  ORDER, rounded to bf16 once (float64 -> f32 -> bf16). Accumulating in slot order instead gives identical bf16 values
  in all 16x2304 elements of both layers (checked).

## K classes and coverage (gate, up, down)

- Layer 12: (4,4,4) 107 experts, (4,4,5) 17, (5,5,5) 4. Coverage over the 16 rows: (5,5,5) 6 rows / 4 of 4 experts;
  (4,4,5) 8 rows / 12 of 17; (4,4,4) 16 rows / 61 of 107. 77 distinct experts touched.
- Layer 22: (4,4,4) 125 experts, (4,4,5) 2 (experts 123 and 36), (5,5,5) 1 (expert 89). Coverage: (5,5,5) 4 rows / 1 of 1
  (expert 89); (4,4,5) 3 rows / 2 of 2 (rows 13..15); (4,4,4) 16 rows / 74 of 125. 77 distinct experts touched.
- Layer 23: (4,4,4) 127 experts, (4,4,5) 1 (expert 0); there is NO all-5-bit class in this layer (the all-5-bit single-expert band is in layer 22). Coverage:
  (4,4,5) 5 rows / 1 of 1 (expert 0, rows 12..15 and the real rows that route to it); (4,4,4) 16 rows / 78 of 127.
  79 distinct experts touched.

## Self-checks (from `golden-gen.log` in the generator folder)

- (a) For 3 sampled experts per layer (layer 12: 1, 58, 122; layer 22: 0, 68, 126; layer 23: 0, 60, 127; all 9 projections each) the oracle's
  EXL3 float64 dense decode and W_q equal the Rust CPU decoder (`exl3dq dense` / `wq`) bit for bit: all equal.
- (b) `out_exact` vs `out_fp16in`: layer 12 cosine min 0.99999784, max|diff|/row-RMS max 1.37e-2, max|diff| 1.5625e-2;
  layer 22 cosine min 0.99999755, max|diff|/row-RMS max 1.64e-2, max|diff| 1.5625e-2; layer 23 cosine min 0.99999729, max|diff|/row-RMS max 1.71e-2, max|diff| 1.5625e-2 (row RMS about 0.9..1.4).
- (c) Real-router rows 0..11: `pick` equals a brute-force top-8 of sigmoid+bias (set and order) in all three layers
  (smallest top-8/9 margin 1.5e-3 in layer 12, 6.1e-4 in layer 22, 8.1e-4 in layer 23).

## Provenance and regeneration

The generator lives in the lab notes (a lab record), not in the
engine. Regenerate (from the lab notes repo, with its oracle checkout):

    oracle/.venv/bin/python a lab record

Tensors are fetched by unauthenticated HTTP range reads of the pinned revision (no credentials); a second run reproduced
all files byte for byte (adding layer 22 left layers 12 and 23 byte-identical).

sha256:

- `moe_layer12.safetensors` c710668e402527b0c6129a115c9d5c28d882f9de3352b85d6b5861ef86c61504
- `moe_layer22.safetensors` 4b728f2c0592855ae449df9604ae7b1c33c43bf463151b2c596fa81665c0dce0
- `moe_layer23.safetensors` 99839d8d68b7ca6d6be225cd9c7cb701342a12fb8c27529a3aab86fe8c371951
