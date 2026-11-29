# testdata/inkling2_loop

Fixtures of the Inkling 2 Mini family (`families::inkling2_loop`).

| File | What |
|---|---|
| `config.json` | The model's public `config.json`, byte for byte (sha256 `d8a196f4...f473`), from the pack `vcruz305/Inkling-2-Mini-SAGE-REXL3-4.23bpw` at revision `44c78c9d229b43dd45e41506071b9f5f939bed44` (file 4 of the pack manifest). Tests parse it as is. |
| `tensor_inventory.tsv` | A compact header fixture: tensor names, dtypes and shapes only, no weights (`PackInventory::from_table`'s format). |
| `gpu/` | Compact goldens of the dense GPU ops (`crates/cuda/tests/inkling2_ops.rs`, tests named `mini_*`), at most 130 KB each except `controllers.bin` (1.3 MB) and `msgmix.bin` (0.9 MB): the reference forward's values on REAL tensors of the pack (dense EXL3 over a few 128-column strips, the 48 loop controllers, the message mix) for inputs that a seeded recipe regenerates in the test. `gpu/gen_goldens.py` makes them (the pack by HTTP range reads; the oracle of the lab notes); its header documents the layouts. |
| `chat_template.jinja` | The pack's own chat template, byte for byte (sha256 `53a9035f...16dc`). |
| `chat/` | Goldens of that template rendered by Hugging Face's chat-template environment, their generator and how they were made (`chat/README.md`). |

## How `tensor_inventory.tsv` was derived

The pack's intake census (the pack's intake files of the lab notes: 10,075 modules of the two trunk shards, shapes and dtypes
from the safetensors headers, 4.5 MB) is **not** committed here. The fixture keeps what the host half of the bind needs to be tested
with mixed widths, and nothing else:

* **2 layers** standing for the pack's 24: fixture layer 0 is census layer 0 (sliding window, every expert 4-bit, no controllers) and
  fixture layer 1 is census layer 11 (global attention, in the looped core, so it carries controllers and `[3, 2304]` AttnRes queries;
  its experts are of every K class). Every non-expert tensor of those two layers is copied under its fixture layer number.
* **8 experts a layer** standing for 128 (the router's `[128, 2304]` weight and `[128]` bias become `[8, 2304]` and `[8]`): layer 0 takes census experts 0-7; layer 1 takes the first three of census layer 11's
  `(gate, up, down)` = (4, 4, 4) experts, the first three of its (4, 4, 5) experts and the first two of its (5, 5, 5) experts, in id order.
  All other per-tensor shapes are the pack's. K is the trellis' last dimension over 16 (`[144, 72, 64]` is 4 bits).
* The embedding, `embed_norm`, final norm, and the **unembed** (6-bit, `[144, 12568, 96]`, 201,088 padded rows) as in the census.
* The AttnRes queries of the two layers, and the two cross-pass query tensors reshaped from `[24, 2304]` (12 looped layers x 2
  streams) to `[2, 2304]` (the fixture loops one layer).
* **Vision**: the embeddings, `ln_pre`, block 0 and the projector (the pack has 23 blocks; the test config says 1).
* **The drafter**: `mtp.safetensors` is not indexed and not in the census; its 141 tensors' shapes are the header read recorded in
  the lab's the port spec A.11 (HTTP range read of the pinned revision's header, lane `spec`, commit `afee5ea`), kept whole
  (3 layers, 4-bit linears, the Markov head).

The test config is the real `config.json` edited in the test (`num_hidden_layers` 2, `local_layer_ids` [0],
`n_layers_per_attn_res_block` 2, `n_routed_experts` 8, `loop_config` core 1..2 with 3 passes, `mtp_config.target_layer_ids` [0, 1, 3, 4],
`vision_config.num_hidden_layers` 1). Nothing else differs.

The generator (Python 3, standard library only) printed this on the pinned census, and the tests assert the same counts:

```
K census ('attention', 6) 12
K census ('drafter', 4) 29
K census ('routed', 4) 39
K census ('routed', 5) 9
K census ('unembed', 6) 1
K census ('vision', 6) 8
expert classes {(4, 4, 4): 11, (4, 4, 5): 3, (5, 5, 5): 2}
rows 484
```

Regenerate with `python3 gen_fixture.py the pack's intake files the port spec > tensor_inventory.tsv` (paths in the lab notes):

```python
#!/usr/bin/env python3
"""Derives testdata/inkling2_loop/tensor_inventory.tsv from the Mini pack's intake census and the drafter's header shapes.

usage: gen_fixture.py CENSUS_JSON PORT_SPEC_MD > tensor_inventory.tsv   (stdlib only; counts go to stderr)
"""
import collections, json, re, sys

census = json.load(open(sys.argv[1]))["modules"]
spec = open(sys.argv[2]).read()

rows = []                        # (name, dtype, shape)
counts = collections.Counter()   # (group, K) -> tensors
classes = collections.Counter()  # (gate K, up K, down K) -> experts


def shape(s):
    return "-" if not s else ",".join(str(d) for d in s)


def key(module, tname):
    return module if tname == "tensor" else f"{module}.{tname}"


def emit(module, new_name, edits=None):
    for tname, t in census[module]["tensors"].items():
        sh = (edits or {}).get(tname, t["shape"])
        rows.append((key(new_name, tname), t["dtype"], sh))


def bits(module):
    return census[module]["tensors"]["trellis"]["shape"][-1] // 16


# --- layers: fixture layer 0 is census layer 0 (sliding, all experts 4-bit); fixture layer 1 is census layer 11 (global, looped, mixed K)
LAYER_MAP = {0: 0, 1: 11}
for fx, cx in LAYER_MAP.items():
    for module in census:
        if module.startswith(f"model.llm.layers.{cx}.") and ".mlp.experts." not in module:
            # the router has a row (and a bias entry) per expert: 8 here where the pack has 128
            edits = {"weight": [8, 2304], "bias": [8]} if module.endswith(".mlp.gate") else None
            emit(module, module.replace(f"model.llm.layers.{cx}.", f"model.llm.layers.{fx}.", 1), edits)
            if "trellis" in census[module]["tensors"]:
                group = "attention" if ".attn." in module else "?"
                counts[(group, bits(module))] += 1


def experts_of(cx):
    out = {}
    for module in census:
        m = re.match(rf"model\.llm\.layers\.{cx}\.mlp\.experts\.(\d+)\.(gate|up|down)_proj$", module)
        if m:
            out.setdefault(int(m[1]), {})[m[2]] = module
    return out


def klass(e):
    return tuple(bits(e[p]) for p in ("gate", "up", "down"))


# fixture expert ids 0-7: layer 0 takes census experts 0-7; layer 1 takes the first 3 of (4,4,4), 3 of (4,4,5) and 2 of (5,5,5) in id order
picks = {0: [experts_of(0)[i] for i in range(8)]}
by_class = collections.defaultdict(list)
for i, e in sorted(experts_of(11).items()):
    by_class[klass(e)].append(e)
picks[1] = by_class[(4, 4, 4)][:3] + by_class[(4, 4, 5)][:3] + by_class[(5, 5, 5)][:2]
for fx, exps in picks.items():
    for i, e in enumerate(exps):
        classes[klass(e)] += 1
        for p in ("gate", "up", "down"):
            emit(e[p], f"model.llm.layers.{fx}.mlp.experts.{i}.{p}_proj")
            counts[("routed", bits(e[p]))] += 1

# --- AttnRes queries: attn_queries.N belongs to layer N + 1 (fixture layer 1 is global: [3, 2304]); mlp_queries one a layer
emit("model.llm.attn_res.attn_queries.10", "model.llm.attn_res.attn_queries.0")
emit("model.llm.attn_res.mlp_queries.0", "model.llm.attn_res.mlp_queries.0")
emit("model.llm.attn_res.mlp_queries.11", "model.llm.attn_res.mlp_queries.1")
emit("model.llm.attn_res.output_query", "model.llm.attn_res.output_query")
# the cross-pass queries hold 2 streams a looped layer: the fixture loops one layer, so [2, 2304] where the pack has [24, 2304]
for m in ("model.llm.middle_cycle_cross_pass_queries", "model.llm.middle_cycle_cross_pass_kv_queries"):
    emit(m, m, {"tensor": [2, 2304]})
for m in ("model.llm.embed", "model.llm.embed_norm", "model.llm.norm", "model.llm.unembed"):
    emit(m, m)
counts[("unembed", bits("model.llm.unembed"))] += 1

# --- vision: the embeddings, ln_pre, block 0 and the projector (the pack has 23 blocks; the fixture config says 1)
for module in census:
    if not module.startswith("model.visual."):
        continue
    m = re.match(r"model\.visual\.backbone\.layers\.(\d+)\.", module)
    if m and m[1] != "0":
        continue
    emit(module, module)
    if "trellis" in census[module]["tensors"]:
        counts[("vision", bits(module))] += 1

# --- drafter: not in the census (mtp.safetensors is not indexed); its header shapes are the port spec A.11 (3 layers, kept whole)
block = spec.split("### A.11", 1)[1].split("```text", 1)[1].split("```", 1)[0]
for line in block.splitlines():
    m = re.match(r"(\d+) (\S+) (BF16|F16|F32|I16|I32) \[(.*)\]$", line)
    if not m:
        continue
    cnt, pattern, dtype, dims = m[1], m[2], m[3], m[4]
    dims = [int(d) for d in dims.split(",") if d.strip()]
    if ".N." in pattern:
        assert int(cnt) == 3, line
        for layer in range(3):
            rows.append((pattern.replace(".N.", f".{layer}."), dtype, dims))
    else:
        assert int(cnt) == 1, line
        rows.append((pattern, dtype, dims))
    if pattern.endswith(".trellis"):
        counts[("drafter", dims[-1] // 16)] += int(cnt)

print("# Inkling-2-Mini compact tensor inventory (shapes and dtypes only): 2 layers, 8 experts a layer, 1 vision block, the whole drafter")
print("# derived by testdata/inkling2_loop/README.md from the pack's intake files (vcruz305/Inkling-2-Mini-SAGE-REXL3-4.23bpw @ 44c78c9d)")
print("# columns: name, dtype, shape (- = scalar), layers (- = the name is literal)")
seen = set()
for name, dtype, dims in sorted(rows):
    assert name not in seen, name
    seen.add(name)
    print(f"{name}\t{dtype}\t{shape(dims)}\t-")

for k in sorted(counts):
    print("K census", k, counts[k], file=sys.stderr)
print("expert classes", dict(sorted(classes.items())), file=sys.stderr)
print("rows", len(rows), file=sys.stderr)
```
