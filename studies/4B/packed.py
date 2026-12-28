"""Direct packed single-token inference for this Qwen text checkpoint on Apple silicon."""

import json
import sys
import hashlib
import time
from common import ROOT, TEMP, OUT, np, PFX, dense
from pathlib import Path
import gc
import platform
from functools import lru_cache
import mlx.core as mx
import mlx.nn as nn

sys.path.append(str(ROOT / "vendor" / "mlx_lm"))
from models.qwen3_5 import Model, ModelArgs
from tables import tables, center

# One SIMD group per output row. Every lane loads a complete 16-weight group.
header = """
    uint base=(row*(D/256)+g/16)*110;
    uint l=g%16, p=base+(7*l)/8;
    uint tag=((uint(b[p])|(uint(b[p+1])<<8))>>((7*l)&7))&127;
    uint off=base+14+l*6;
"""
mv = mx.fast.metal_kernel(
    name="tagged_mv",
    input_names=["b", "x", "t"],
    output_names=["y"],
    source="""
    uint gid=thread_position_in_grid.x, row=gid>>5, lane=gid&31;
    float acc=0;
    for(uint g=lane;g<D/16;g+=32){
    """
    + header
    + """
        for(uint k=0;k<2;k++){
            uint z=off+k*3;
            uint bits=uint(b[z])|(uint(b[z+1])<<8)|(uint(b[z+2])<<16);
            #pragma unroll
            for(uint j=0;j<8;j++){
                uint i=k*8+j;
                acc+=t[tag*8+((bits>>(j*3))&7)]*x[g*16+i];
            }
        }
    }
    float total=simd_sum(acc);
    if(lane==0)y[row]=total;
""",
)
embed = mx.fast.metal_kernel(
    name="tagged_embed",
    input_names=["b", "ids", "t"],
    output_names=["y"],
    source="""
    uint idx=thread_position_in_grid.x, row=uint(ids[0]), g=idx/16, i=idx%16;
    """
    + header
    + """
    uint z=off+(i/8)*3;
    uint bits=uint(b[z])|(uint(b[z+1])<<8)|(uint(b[z+2])<<16);
    y[idx]=t[tag*8+((bits>>((i%8)*3))&7)];
""",
)


@lru_cache(None)
def lut(c, mode):
    s, t = tables(c, mode)
    return mx.array((s[:, None] * t[:, 0, :]).reshape(-1))


class Packed(nn.Module):
    def __init__(self, name, typ, shape, a):
        super().__init__()
        self.rows, self.d = shape
        self.embedding = name.startswith("embed")
        self.bits = 0
        if typ.startswith("mlx-"):
            self.bits = int(typ.split("-")[1])
            nb = self.rows * self.d * self.bits // 8
            ns = self.rows * self.d * 2 // 64
            self.q = mx.array(a[:nb].view("u4").reshape(self.rows, -1))
            self.scale, self.bias = [
                mx.array(z.view("f2").reshape(self.rows, -1))
                for z in (a[nb : nb + ns], a[nb + ns :])
            ]
        else:
            assert typ in ("constant", "scale")
            self.b = mx.array(a)
            self.table = lut(center(name), typ)

    def as_linear(self, x):
        assert x.shape == (1, 1, self.d)
        if self.bits:
            return mx.quantized_matmul(
                x,
                self.q,
                self.scale,
                self.bias,
                transpose=True,
                group_size=64,
                bits=self.bits,
            )
        return mv(
            inputs=[self.b, x, self.table],
            template=[("D", self.d)],
            grid=(self.rows * 32, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(1, 1, self.rows)],
            output_dtypes=[mx.float32],
        )[0]

    def __call__(self, x):
        if not self.embedding:
            return self.as_linear(x)
        assert x.shape == (1, 1)
        if self.bits:
            return mx.dequantize(
                self.q[x], self.scale[x], self.bias[x], group_size=64, bits=self.bits
            ).astype(mx.float32)
        return embed(
            inputs=[self.b, x, self.table],
            template=[("D", self.d)],
            grid=(self.d, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(1, 1, self.d)],
            output_dtypes=[mx.float32],
        )[0]


def load_packed(mode, folder=None):
    if mode not in ("constant", "scale", "mlx-4-64", "mlx-3-64"):
        raise ValueError("Unsupported packed format")
    f = (TEMP if folder is None else Path(folder)) / (mode + ".bin")
    meta = json.loads(
        ((OUT if folder is None else Path(folder)) / (mode + ".json")).read_text()
    )
    if meta["mode"] != mode or f.stat().st_size != meta["bytes"]:
        raise ValueError("Wrong mode or truncated payload")
    with f.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != meta["sha256"]:
            raise ValueError("Payload hash mismatch")
    config = (
        ROOT / "config.json" if folder is None else Path(folder) / "qwen-config.json"
    )
    if (
        hashlib.sha256(config.read_bytes()).hexdigest()
        != "ddc63e1c717afa86c865bb5e01313d89d72bb53b97ad4a8a03ba8510c0621670"
    ):
        raise ValueError("Unrecognized model configuration")
    m = Model(ModelArgs.from_dict(json.loads(config.read_text())))
    small = {}
    replaced = 0
    expected = 0
    names = set()
    for name, typ, shape, start, n in meta["layout"]:
        if (
            start != expected
            or name in names
            or not name.startswith(("layers.", "embed_tokens.", "norm."))
        ):
            raise ValueError("Malformed tensor layout")
        expected += n
        names.add(name)
        a = np.memmap(f, mode="r", dtype="u1", offset=start, shape=(n,))
        if typ == "raw":
            dt = "<f4" if n == np.prod(shape) * 4 else "<u2"
            small[PFX + name] = mx.array(dense(a.view(dt).reshape(shape)))
        else:
            obj = m.model
            parts = name.removesuffix(".weight").split(".")
            for k in parts[:-1]:
                obj = obj[int(k)] if k.isdigit() else getattr(obj, k)
            assert tuple(getattr(obj, parts[-1]).weight.shape) == tuple(shape)
            unit = {"constant": 110, "scale": 110, "mlx-4-64": 144, "mlx-3-64": 112}[
                mode
            ]
            if typ != mode or n * 256 != unit * int(np.prod(shape)) or shape[-1] % 256:
                raise ValueError("Invalid packed dimensions")
            setattr(obj, parts[-1], Packed(name, typ, shape, a))
            replaced += 1
    if replaced != 201 or expected != meta["bytes"] or len(names) != 426:
        raise ValueError("Incomplete text weights")
    m.load_weights(list(m.sanitize(small).items()), strict=False)
    m.eval()
    mx.eval(m.parameters())
    return m


def benchmark(mode, repeats=5):
    m = load_packed(mode)
    gc.collect()
    mx.clear_cache()
    active = mx.get_active_memory()
    seq = np.load(TEMP / "tokens.npz")["dev"][:1, :80]

    def trial():
        cache = m.make_cache()
        for v in seq[0, :16]:
            logits = m(mx.array([[int(v)]]), cache=cache)
            mx.eval(logits)
        mx.reset_peak_memory()
        start = time.perf_counter()
        for v in seq[0, 16:]:
            logits = m(mx.array([[int(v)]]), cache=cache)
            mx.eval(logits)
        elapsed = time.perf_counter() - start
        return 64 / elapsed, mx.get_peak_memory()

    runs = []
    for _ in range(repeats):
        runs.append(trial())
        print(mode, runs[-1], flush=True)
    stats = dict(
        mode=mode,
        system=platform.mac_ver()[0],
        device=mx.device_info()["device_name"],
        active_bytes=active,
        steps=64,
        warmup=16,
        runs=runs,
        median=float(np.median([r[0] for r in runs])),
        max_peak=int(max(r[1] for r in runs)),
    )
    # Correctness is checked only after timing and memory collection.
    cache = m.make_cache()
    ys = []
    for v in seq[0, :32]:
        y = m(mx.array([[int(v)]]), cache=cache)
        mx.eval(y)
        ys.append(y[0, 0])
    ref = mx.array(np.load(TEMP / f"{mode}-logits.npy"))
    out = mx.stack(ys)
    err = mx.abs(out - ref)
    stats.update(
        max_error=float(mx.max(err)),
        mean_error=float(mx.mean(err)),
        matches=int(mx.sum(out.argmax(axis=-1) == ref.argmax(axis=-1))),
    )
    print(stats, flush=True)
    assert stats["matches"] >= 31 and stats["mean_error"] < 0.02
    (OUT / ("runtime-" + mode + ".json")).write_text(json.dumps(stats))


if __name__ == "__main__":
    benchmark(*sys.argv[1:2], *map(int, sys.argv[2:]))
