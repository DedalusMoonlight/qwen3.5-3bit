"""Recompute the public tables with NumPy. No weight files or GPU are needed."""

import json, csv
from pathlib import Path
import numpy as np

BASE = Path(__file__).parent.resolve()
OUT = BASE / "results"
MODES = ["ref", "mlx-4-64", "gg-q4_K-reg", "gg-q3_K-reg", "scale", "constant"]


def read(name):
    return json.loads((OUT / (name + ".json")).read_text())


def main():
    splits = read("splits")["rows"]
    assert len(set(splits["main"])) == 128
    assert len(set(splits["cal"] + splits["short"] + splits["dev"])) == 176
    assert np.all(np.diff(np.array(splits["short"]).reshape(-1, 4), axis=1) == 1)
    summary = []
    for group, width, adjacent, seed in [
        ("main", 512, 1, 20270101),
        ("short", 128, 4, 20261229),
    ]:
        rng = np.random.default_rng(seed)
        u = 128 // adjacent
        sample = rng.integers(u, size=(10000, u))
        candidate = np.array(read("constant-" + group)["loss"]) / width
        for mode in MODES:
            z = read(mode + "-" + group)
            assert z["count"] == 128 * width and len(z["hits"]) == len(z["loss"]) == 128
            assert z["mode"] == mode and z["split"] == group
            loss = np.array(z["loss"]) / width
            assert abs(np.exp(loss.mean()) - z["ppl"]) < 1e-8
            assert abs(sum(z["hits"]) / z["count"] * 100 - z["acc"]) < 1e-8
            diff = (candidate - loss).reshape(-1, adjacent).mean(axis=1)
            change = float(np.expm1(diff.mean()) * 100)
            lo, hi = np.percentile(
                np.expm1(diff[sample].mean(axis=1)) * 100, [2.5, 97.5]
            )
            if mode == "ref":
                n = read("reference")["bytes"]
            else:
                meta = read(mode)
                n = meta["bytes"]
                assert n == sum(z[-1] for z in meta["layout"])
                assert sum(int(np.prod(z[2])) for z in meta["layout"]) == 4205751296
            row = dict(
                sample=group,
                mode=mode,
                targets=z["count"],
                payload_bytes=n,
                bits_per_text_parameter=8 * n / 4205751296,
                nll=float(loss.mean()),
                ppl=z["ppl"],
                hits=sum(z["hits"]),
                top1_pct=z["acc"],
                candidate="constant",
                relative_ppl_pct=change,
                ci_low=float(lo),
                ci_high=float(hi),
                paired_wins=int((diff < 0).sum()),
                n_units=u,
            )
            summary.append(row)
            print(
                f"{group:6s} {mode:15s} {n / 1e9:6.3f} GB  {z['ppl']:7.3f} PPL  {z['acc']:7.3f}%  {change:+6.2f}%  [{lo:+6.2f}, {hi:+6.2f}]"
            )
    with (OUT / "metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)
    runtime = []
    for mode in ("constant", "mlx-4-64"):
        a = read("runtime-" + mode)
        assert len(a["runs"]) == 5 and a["max_peak"] == max(q[1] for q in a["runs"])
        assert a["median"] == np.median([q[0] for q in a["runs"]])
        runtime.append(a)
    report = dict(
        topic="qwen35-3bit",
        base_model="Qwen/Qwen3.5-4B",
        revision="851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
        title="Three-bit weights for local Qwen3.5 inference at 4B",
        article="https://raw.githubusercontent.com/DedalusMoonlight/qwen3.5-3bit/main/PAPER.md",
        weights="https://huggingface.co/DedalusMoonlight/Qwen3.5-4B-3bit-Shift-Metal",
        protocol="https://github.com/DedalusMoonlight/qwen3.5-3bit/blob/ef7b27f/studies/4B/protocol.md",
        dataset="WikiText-2 (PyTorch examples preprocessing)",
        metric="100 * (PPL_constant / PPL_row - 1). Negative favors constant.",
        intervals="Paired percentile bootstrap, 10000 resamples. Short uses groups of four adjacent windows. Main uses individual windows.",
        primary_sample="main",
        primary_comparison="gg-q3_K-reg",
        payload_sha256=read("constant")["sha256"],
        scores=summary,
        packed_inference=runtime,
    )
    (OUT / "metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
