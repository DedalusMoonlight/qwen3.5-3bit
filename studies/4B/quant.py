"""Pack every large projection in the text path. Standard small weights stay intact."""

import json
import time
import sys
import hashlib
from common import ROOT, TEMP, OUT, np, tensors, dense, label, large
import ctypes as C
from concurrent.futures import ThreadPoolExecutor

P = C.c_void_p
I = C.c_int64
from functools import lru_cache

SIZES = {"q3_K": 110, "iq3_s": 110, "q4_K": 144, "q4_0": 144, "q8_0": 272}


@lru_cache(None)
def lib():
    g = C.CDLL(str(ROOT / "quants.so"))
    for t in SIZES:
        f = getattr(g, "quantize_" + t)
        f.argtypes = [P, P, I, I, P]
        f.restype = C.c_size_t
        d = getattr(g, "dequantize_row_" + t)
        d.argtypes = [P, P, I]
        d.restype = None
    return g


@lru_cache(None)
def iqinit():
    lib().iq3xs_init_impl(512)


def ptr(z):
    assert z.flags.c_contiguous
    return z.ctypes.data


def ggml_pack(pool, x, typ, diag):
    if typ == "iq3_s":
        iqinit()
    assert x.dtype == np.float32
    n, d = x.shape
    out = np.empty((n, d // 256 * SIZES[typ]), "u1")
    f = getattr(lib(), "quantize_" + typ)

    def part(i):
        u = x[i : i + 128]
        b = out[i : i + 128]
        n = f(ptr(u), ptr(b), len(u), d, ptr(diag) if diag is not None else None)
        assert n == b.nbytes

    list(pool.map(part, range(0, n, 128)))
    return out


def ggml_unpack(b, shape, typ):
    x = np.empty(shape, "f4")
    assert b.size == x.size // 256 * SIZES[typ]
    getattr(lib(), "dequantize_row_" + typ)(ptr(b), ptr(x), x.size)
    return x


def ggml_feedback(pool, x, typ, diag, gram, ridge=False):
    n, d = x.shape
    h = gram.copy()
    h[np.diag_indices(d)] += max(1e-10, 0.02 * np.diag(h).mean())
    if ridge:
        h[np.diag_indices(d)] += 0.15 * np.diag(h)
    u = np.linalg.cholesky(h[::-1, ::-1])[::-1, ::-1].copy()
    out = np.empty((n, d // 256 * SIZES[typ]), "u1")
    factors = []
    for j in range(0, d, 256):
        factors.append(
            np.ascontiguousarray(
                u[:j, j : j + 256] @ np.linalg.inv(u[j : j + 256, j : j + 256])
            )
        )
    for i in range(0, n, 16384):
        w = x[i : i + 16384]
        errors = np.zeros_like(w)
        for q, j in enumerate(range(0, d, 256)):
            raw = w[:, j : j + 256]
            target = np.ascontiguousarray(
                raw + errors[:, :j] @ factors[q] if j else raw
            )
            b = ggml_pack(pool, target, typ, diag[j : j + 256])
            errors[:, j : j + 256] = raw - ggml_unpack(b, raw.shape, typ)
            out[i : i + len(w), q * SIZES[typ] : (q + 1) * SIZES[typ]] = b
    return out


def code(mode):
    if mode.startswith("gg"):
        return mode.split("-")[1]
    if mode.startswith("mlx"):
        return mode
    return mode


def pack_model(mode):
    if mode not in {
        "constant",
        "scale",
        "gg-q3_K-reg",
        "gg-q4_K-reg",
        "mlx-4-64",
        "mlx-3-64",
        "gg-q3_K-im",
        "gg-q4_K-im",
    }:
        raise ValueError(mode)
    TEMP.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    p = tensors()
    start = time.perf_counter()
    meta = []
    fn = TEMP / (mode + ".bin")
    with ThreadPoolExecutor(max_workers=5) as pool, fn.open("wb") as f:
        for i, (name, raw) in enumerate(p.items()):
            typ = code(mode) if large(raw) else "raw"
            if typ == "raw":
                b = raw
            else:
                x = dense(raw)
                x[np.abs(x) < 1.0e-30] = 0.0
                gram = (
                    None
                    if typ.startswith("mlx")
                    else np.load(TEMP / (label(name) + ".npy"), mmap_mode="r")
                )
                if typ in SIZES:
                    diag = np.diag(gram).copy() if mode.endswith("-im") else None
                    if mode.endswith(("-fb", "-reg")):
                        b = ggml_feedback(
                            pool,
                            x,
                            typ,
                            np.diag(gram).copy(),
                            gram,
                            mode.endswith("-reg"),
                        )
                    else:
                        b = ggml_pack(pool, x, typ, diag)
                elif typ.startswith("mlx"):
                    import mlx.core as mx

                    b = mlx_pack(x, typ, mx)
                else:
                    from offset import encode

                    b = encode(x, gram, typ, name)
                del x, gram
            meta.append([name, typ, list(raw.shape), f.tell(), b.nbytes])
            f.write(memoryview(b))
            del b
            if i % 13 == 0:
                print(mode, i, round(time.perf_counter() - start, 1), flush=True)
    secs = time.perf_counter() - start
    with fn.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    result = dict(
        mode=mode, sha256=sha, bytes=fn.stat().st_size, seconds=secs, layout=meta
    )
    (OUT / (mode + ".json")).write_text(json.dumps(result))
    print(mode, fn.stat().st_size, round(secs, 2), sha, flush=True)


def reconstruct(mode, raw):
    f = TEMP / (mode + ".bin")
    r = json.loads((OUT / (mode + ".json")).read_text())
    assert f.stat().st_size == r["bytes"]
    with f.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == r["sha256"]
    for name, typ, shape, start, n in r["layout"]:
        b = np.memmap(f, mode="r", dtype="u1", offset=start, shape=(n,))
        if typ == "raw":
            a = dense(b.view(raw[name].dtype).reshape(shape))
        elif typ in SIZES:
            a = ggml_unpack(b, shape, typ)
        elif typ.startswith("mlx"):
            import mlx.core as mx

            a = mlx_unpack(b, shape, typ, mx)
        else:
            from offset import decode

            a = decode(b, shape, typ, name)
        assert np.isfinite(a).all()
        yield name, a
        del a, b


def mlx_pack(x, typ, mx):
    _, bits, group = typ.split("-")
    q, s, bias = mx.quantize(
        mx.array(x).astype(mx.float16), group_size=int(group), bits=int(bits)
    )
    return np.concatenate([np.asarray(u).view("u1").reshape(-1) for u in (q, s, bias)])


def mlx_unpack(b, shape, typ, mx):
    _, bits, group = typ.split("-")
    bits = int(bits)
    g = int(group)
    n, d = shape
    nb = n * d * bits // 8
    ns = n * d * 2 // g
    assert b.size == nb + 2 * ns
    q = mx.array(b[:nb].view("u4").reshape(n, -1))
    s, z = [
        mx.array(u.view("f2").reshape(n, d // g))
        for u in (b[nb : nb + ns], b[nb + ns :])
    ]
    return np.asarray(
        mx.dequantize(q, s, z, group_size=g, bits=bits).astype(mx.float32)
    )


if __name__ == "__main__":
    for name in sys.argv[1:]:
        pack_model(name)
