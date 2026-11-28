#!/usr/bin/env python3
"""The model's full-precision weights as a .safetensors file, and back.

model.bin (4-bit, for the device) is all you need to run the model. To fine-tune it
further, use these weights: safetensors is plain data, unlike a PyTorch checkpoint, which
is a Python pickle that can run code when loaded.

The safetensors format is written directly (an 8-byte header length, a JSON header
naming each tensor's type, shape and byte range, then the raw little-endian data), so no
extra package is needed. The model's shape is stored in the header's metadata.

    # a training checkpoint -> weights to publish
    $ESP32AI/.venv/bin/python training/weights.py export $ESP32AI/runs/ple-recipes-s0.pt weights/recipe-maker.safetensors

    # weights -> a checkpoint that train.py can start from (ESP32AI_INIT=...)
    $ESP32AI/.venv/bin/python training/weights.py checkpoint weights/recipe-maker.safetensors $ESP32AI/runs/recipe-maker-init.pt
"""
import json
import struct
import sys

import numpy as np

DTYPES = {np.dtype("float32"): "F32"}


def write_safetensors(path, tensors, metadata):
    header, offset = {"__metadata__": metadata}, 0
    blobs = []
    for name in sorted(tensors):
        a = np.ascontiguousarray(tensors[name], dtype=np.float32)
        b = a.astype("<f4").tobytes()
        header[name] = {"dtype": DTYPES[a.dtype], "shape": list(a.shape),
                        "data_offsets": [offset, offset + len(b)]}
        blobs.append(b)
        offset += len(b)
    h = json.dumps(header, separators=(",", ":")).encode()
    h += b" " * (-len(h) % 8)      # the spec allows padding the header with spaces
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        for b in blobs:
            f.write(b)


def read_safetensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        data = f.read()
    meta = header.pop("__metadata__", {})
    out = {}
    for name, info in header.items():
        assert info["dtype"] == "F32", f"{name}: only F32 is written by this script"
        a, b = info["data_offsets"]
        out[name] = np.frombuffer(data[a:b], dtype="<f4").reshape(info["shape"]).copy()
    return out, meta


def main():
    import torch
    cmd, src, dst = sys.argv[1], sys.argv[2], sys.argv[3]
    if cmd == "export":
        ck = torch.load(src, map_location="cpu", weights_only=False)
        state = {k: v.float().numpy() for k, v in ck["state"].items() if k != "head.weight"}
        meta = {"config": json.dumps(ck["cfg"]), "format": "esp32-recipe-maker",
                "tied": "head.weight is tok_emb.weight"}
        write_safetensors(dst, state, meta)
        back, _ = read_safetensors(dst)
        assert all(np.array_equal(back[k], state[k]) for k in state), "round trip changed weights"
        print(f"wrote {dst}: {len(state)} tensors, {sum(v.size for v in state.values()):,} numbers")
    elif cmd == "checkpoint":
        tensors, meta = read_safetensors(src)
        state = {k: torch.from_numpy(v) for k, v in tensors.items()}
        state["head.weight"] = state["tok_emb.weight"]   # tied: one tensor, two names
        torch.save({"cfg": json.loads(meta["config"]), "state": state}, dst)
        print(f"wrote {dst}: start a fine-tune with ESP32AI_INIT={dst}")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
