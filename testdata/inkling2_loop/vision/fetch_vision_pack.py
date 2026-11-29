#!/usr/bin/env python3
"""Fetch the Mini pack's vision tower tensors (`model.visual.*`, 242,863,152 B) by HTTP range reads at the pinned revision and write them
as one local safetensors file (plus the pack's two small configs), so `gen_vision_ref.py` can run without the 14 GiB pack.

    python fetch_vision_pack.py --out target/vision-ref/visionpack

Only the shard header and the byte ranges of the `model.visual.` tensors are read; nothing else of the pack is downloaded.
"""

import argparse
import json
import os
import struct
import sys

import httpx

REPO = "vcruz305/Inkling-2-Mini-SAGE-REXL3-4.23bpw"
REV = "44c78c9d229b43dd45e41506071b9f5f939bed44"
PREFIX = "model.visual."
BASE = f"https://huggingface.co/{REPO}/resolve/{REV}/"


def get(client, name, start=None, end=None):
    headers = {} if start is None else {"Range": f"bytes={start}-{end}"}
    for attempt in range(5):
        try:
            r = client.get(BASE + name, headers=headers)
            r.raise_for_status()
            return r.content
        except httpx.HTTPError as e:
            print(f"retry {attempt}: {name} {start}-{end}: {e}", file=sys.stderr)
    sys.exit(f"cannot read {name} {start}-{end}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    with httpx.Client(follow_redirects=True, timeout=300) as client:
        for f in ("config.json", "processor_config.json"):
            with open(os.path.join(args.out, f), "wb") as fh:
                fh.write(get(client, f))
        index = json.loads(get(client, "model.safetensors.index.json"))["weight_map"]
        names = sorted(n for n in index if n.startswith(PREFIX))
        shards = {index[n] for n in names}
        assert len(shards) == 1, shards
        shard = shards.pop()
        (hlen,) = struct.unpack("<Q", get(client, shard, 0, 7))
        header = json.loads(get(client, shard, 8, 8 + hlen - 1))
        data0 = 8 + hlen
        out_header, blobs, pos = {}, [], 0
        # coalesce neighbours into runs of at most 64 MiB
        todo = sorted(names, key=lambda n: header[n]["data_offsets"][0])
        i = 0
        while i < len(todo):
            j, lo = i, header[todo[i]]["data_offsets"][0]
            hi = header[todo[i]]["data_offsets"][1]
            while j + 1 < len(todo) and header[todo[j + 1]]["data_offsets"][0] == hi and header[todo[j + 1]]["data_offsets"][1] - lo < 64 << 20:
                j += 1
                hi = header[todo[j]]["data_offsets"][1]
            blob = get(client, shard, data0 + lo, data0 + hi - 1)
            assert len(blob) == hi - lo
            for n in todo[i:j + 1]:
                a, b = header[n]["data_offsets"]
                out_header[n] = {"dtype": header[n]["dtype"], "shape": header[n]["shape"], "data_offsets": [pos, pos + b - a]}
                blobs.append(blob[a - lo:b - lo])
                pos += b - a
            i = j + 1
    raw = json.dumps(out_header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    with open(os.path.join(args.out, "model-vision.safetensors"), "wb") as fh:
        fh.write(struct.pack("<Q", len(raw)))
        fh.write(raw)
        for b in blobs:
            fh.write(b)
    print(f"{len(out_header)} tensors, {pos} bytes -> {args.out}/model-vision.safetensors")


if __name__ == "__main__":
    main()
