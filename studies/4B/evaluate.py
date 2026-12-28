"""MLX-LM FP32 text scoring, one-shot input calibration and logit checks."""

import sys
import json
import time
from common import ROOT, OUT, TEMP, PFX, tensors, dense, np, label, large
from quant import reconstruct
import mlx.core as mx
import mlx.nn as nn

sys.path.append(str(ROOT / "vendor" / "mlx_lm"))
from models.qwen3_5 import Model, ModelArgs


# Evaluation uses the same MLX-LM FP32 text forward for all methods.
def load_dense(mode):
    raw = tensors()
    m = Model(ModelArgs.from_dict(json.loads((ROOT / "config.json").read_text())))
    rows = (
        ((k, dense(v)) for k, v in raw.items())
        if mode == "ref"
        else reconstruct(mode, raw)
    )
    params = {}
    for k, v in rows:
        params[PFX + k] = mx.array(v)
        mx.eval(params[PFX + k])
    m.load_weights(list(m.sanitize(params).items()), strict=True)
    m.eval()
    mx.eval(m.parameters())
    return m


class Capture(nn.Module):
    """Record a single matrix input, then forward unchanged through the original projection."""

    def __init__(self, layer, name):
        super().__init__()
        self.layer = layer
        self.name = name

    def __call__(self, x):
        save_gram(x, self.name)
        return self.layer(x)


def save_gram(x, name):
    a = x.reshape(-1, x.shape[-1])
    assert a.dtype == mx.float32 and len(a) == 4096
    g = np.asarray((a.T @ a) / len(a))
    assert np.isfinite(g).all()
    np.save(TEMP / (name + ".npy"), g)


def attach(m):
    originals = []
    for i, layer in enumerate(m.model.layers):
        queries = (
            [
                (layer.linear_attn, "in_proj_qkv", "att"),
                (layer.linear_attn, "out_proj", "out"),
            ]
            if layer.is_linear
            else [
                (layer.self_attn, "q_proj", "att"),
                (layer.self_attn, "o_proj", "out"),
            ]
        )
        for module, attr, kind in queries + [
            (layer.mlp, "gate_proj", "mlp"),
            (layer.mlp, "down_proj", "down"),
        ]:
            obj = getattr(module, attr)
            originals.append((module, attr, obj))
            setattr(module, attr, Capture(obj, f"{i}_{kind}"))
    return originals


def collect(m, tok):
    originals = attach(m)
    y = m.model(mx.array(tok["cal"][:, :-1]))
    save_gram(y, "head")
    for module, attr, obj in originals:
        setattr(module, attr, obj)
    labels = {label(k) for k, v in tensors().items() if large(v)}
    assert len(labels) == 129 and all(
        (TEMP / (name + ".npy")).is_file() for name in labels
    )


def score(m, windows):
    x = mx.array(windows[:, :-1])
    t = windows.shape[1] - 1
    v = m.model(x).reshape(-1, 2560)
    mx.eval(v)
    y = mx.array(windows[:, 1:].reshape(-1))
    stats = []
    for i in range(0, len(v), 256):
        z = m.model.embed_tokens.as_linear(v[i : i + 256])
        targets = y[i : i + 256]
        nll = (
            mx.logsumexp(z, axis=-1)
            - mx.take_along_axis(z, targets[:, None], axis=-1)[:, 0]
        )
        right = mx.argmax(z, axis=-1) == targets
        stats.append(
            np.stack([np.asarray(nll), np.asarray(right).astype("f4")], axis=-1)
        )
    return np.concatenate(stats).reshape(len(windows), t, 2).sum(axis=1, dtype="f8")


def run(mode, sets):
    mx.set_cache_limit(1200 * 1024**2)
    start = time.perf_counter()
    m = load_dense(mode)
    print(
        "loaded",
        mode,
        round(time.perf_counter() - start, 1),
        mx.get_active_memory(),
        flush=True,
    )
    tok = np.load(TEMP / "tokens.npz")
    if "cal" in sets:
        assert mode == "ref"
        collect(m, tok)
        print("calibrated", round(time.perf_counter() - start, 1), flush=True)
    # Check the model wrapper versus the separated head used to bound logit memory.
    ids = mx.array(tok["dev"][:1, :32])
    ref = m(ids)
    alt = m.model.embed_tokens.as_linear(m.model(ids))
    assert float(mx.max(mx.abs(ref - alt))) < 0.001
    np.save(TEMP / f"{mode}-logits.npy", np.asarray(ref[0]))
    for s in sets:
        if s == "cal":
            continue
        x = tok[s]
        t = x.shape[1] - 1
        batch = 4096 // t
        chunks = []
        for i in range(0, len(x), batch):
            chunks.append(score(m, x[i : i + batch]))
            if len(chunks) % 4 == 0:
                print(
                    mode,
                    s,
                    i + batch,
                    round(time.perf_counter() - start, 1),
                    flush=True,
                )
        scores = np.concatenate(chunks)
        assert np.isfinite(scores).all()
        out = dict(
            mode=mode,
            split=s,
            loss=scores[:, 0].tolist(),
            hits=scores[:, 1].astype(int).tolist(),
            count=t * len(scores),
            ppl=float(np.exp(scores[:, 0].mean() / t)),
            acc=float(scores[:, 1].mean() / t * 100),
        )
        (OUT / f"{mode}-{s}.json").write_text(json.dumps(out))
        print(
            mode,
            s,
            round(out["ppl"], 4),
            round(out["acc"], 3),
            round(time.perf_counter() - start, 1),
            flush=True,
        )


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2:])
