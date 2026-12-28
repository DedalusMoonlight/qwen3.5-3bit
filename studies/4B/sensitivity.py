"""Post hoc locality and top-1 checks. Primary analysis lives in summarize.py."""

from pathlib import Path
import json
import numpy as np

OUT = Path(__file__).parent.resolve() / "results"


def read(key):
    return json.loads((OUT / (key + ".json")).read_text())


def main():
    rows = np.array(read("splits")["rows"]["main"])
    x = read("constant-main")
    r = read("gg-q3_K-reg-main")
    d = (np.array(x["loss"]) - r["loss"]) / 512
    a = (np.array(x["hits"]) - r["hits"]) / 512
    assert len(set(rows)) == len(d) == 128
    out = []
    for size in (1, 4, 8, 16):
        # Contiguous bins in the source file, independent of the order of selection.
        # Draw nonempty bins with replacement. Preserve natural sample weights inside each bin.
        keys, group = np.unique(rows // size, return_inverse=True)
        n = len(keys)
        counts = np.bincount(group)
        draws = np.random.default_rng(
            20270101 if size == 1 else 20270101 + size
        ).integers(n, size=(10000, n))
        if size == 1:
            draws = group[draws]

        def resample(data):
            return np.bincount(group, weights=data)[draws].sum(axis=1) / counts[
                draws
            ].sum(axis=1)

        pp = 100 * np.expm1(resample(d))
        hits = 100 * resample(a)
        ci = np.percentile(pp, [2.5, 97.5])
        hitci = np.percentile(hits, [2.5, 97.5])
        # Drop a single bin and recompute the pooled relative difference.
        loo = 100 * np.expm1(
            (d.sum() - np.bincount(group, weights=d)) / (len(rows) - counts)
        )
        out.append(
            dict(
                consecutive_source_windows=size,
                nonempty_bins=n,
                ppl_change_pct=float(100 * np.expm1(d.mean())),
                ppl_ci_pct=ci.tolist(),
                top1_change_pp=float(100 * a.mean()),
                top1_ci_pp=hitci.tolist(),
                leave_one_bin_out_range_pct=[float(loo.min()), float(loo.max())],
            )
        )
    report = dict(
        kind="Post hoc robustness analysis on primary validation windows only",
        candidate="constant",
        comparison="gg-q3_K-reg",
        resamples=10000,
        targets=65536,
        description="Re-sample nonempty bins defined by integer division of the window index. Bins can cross article boundaries.",
        results=out,
    )
    print(json.dumps(out, indent=2))
    (OUT / "sensitivity.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
