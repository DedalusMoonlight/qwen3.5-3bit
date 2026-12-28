"""Shared file layout and memory-mapped text tensors for Qwen3.5-4B."""

import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(ROOT / "vendor"))
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "3")
import numpy as np

OUT = ROOT / "results"
TEMP = ROOT / "temp"
PFX = "model.language_model."


def tensors():
    """Only materialize text weights. Order related projections together for factor reuse."""
    w = {}
    for entry in json.loads((ROOT / "upstream.json").read_text()):
        if not entry["rfilename"].endswith(".safetensors"):
            continue
        path = ROOT / entry["rfilename"]
        if path.stat().st_size != entry["size"]:
            raise ValueError(path.name)
        with path.open("rb") as f:
            n = int.from_bytes(f.read(8), "little")
            h = json.loads(f.read(n))
        for k, item in h.items():
            if not k.startswith(PFX):
                continue
            a, b = item["data_offsets"]
            dtype = {"F32": "<f4", "BF16": "<u2"}[item["dtype"]]
            name = k[len(PFX) :]
            assert name not in w
            w[name] = np.memmap(
                path, dtype, mode="r", offset=8 + n + a, shape=tuple(item["shape"])
            )
            assert w[name].nbytes == b - a
    if len(w) != 426 or sum(a.size for a in w.values()) != 4205751296:
        raise ValueError("Unexpected text architecture")

    def key(k):
        if k.startswith("embed"):
            return (32, "", k)
        if k.startswith("norm"):
            return (33, "", k)
        return (int(k.split(".")[1]), label(k), k)

    return {k: w[k] for k in sorted(w, key=key)}


def dense(arr):
    return (
        (arr.astype("u4") << 16).view("f4")
        if arr.dtype == np.uint16
        else np.array(arr, "f4", copy=True)
    )


def large(w):
    return w.ndim == 2 and min(w.shape) >= 256


def label(name):
    if name.startswith("embed"):
        return "head"
    layer = name.split(".")[1]
    sub = name.split(".")[-2]
    suffix = {
        "down_proj": "down",
        "gate_proj": "mlp",
        "up_proj": "mlp",
        "out_proj": "out",
        "o_proj": "out",
    }.get(sub, "att")
    return layer + "_" + suffix


def describe():
    w = tensors()
    a = {k: v for k, v in w.items() if large(v)}
    stats = dict(
        params=sum(x.size for x in w.values()),
        packed_params=sum(x.size for x in a.values()),
        bytes=sum(x.nbytes for x in w.values()),
        large=len(a),
        small_bytes=sum(x.nbytes for x in w.values() if not large(x)),
    )
    OUT.mkdir(exist_ok=True)
    (OUT / "reference.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats)


if __name__ == "__main__":
    describe()
