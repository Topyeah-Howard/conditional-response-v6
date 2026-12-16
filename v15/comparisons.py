"""Paired differences on the 48 standard scenes. Resample scenes only."""

import csv
from collections import defaultdict

import numpy as np

from bench import save


def run():
    rows = defaultdict(list)
    with open("results/observations.csv") as f:
        for row in csv.DictReader(f):
            if row["mode"] == "standard":
                rows[(row["scene"], row["method"])].append(row)
    ids = sorted(set(i for i, m in rows))
    idx = np.random.default_rng(505).integers(0, len(ids), (10000, len(ids)))
    results = []
    for method in [
        "mean",
        "geometry",
        "no_motion",
        "uniform_time",
        "repeat",
        "untrained",
    ]:
        for metric in ["rgb_mae", "iou", "pair_f1"]:
            deltas = []
            for i in ids:
                a = rows[i, "decoder"]
                b = rows[i, method]
                if len(b) == 1 and b[0]["init"] == "71":
                    a = [r for r in a if r["init"] == "71"]
                deltas.append(
                    np.mean([float(r[metric]) for r in a])
                    - np.mean([float(r[metric]) for r in b])
                )
            lo, hi = np.percentile(np.mean(np.array(deltas)[idx], axis=1), [2.5, 97.5])
            results.append(
                dict(
                    compare_to=method,
                    metric=metric,
                    decoder_minus_other=np.mean(deltas),
                    low=lo,
                    high=hi,
                )
            )
    save("paired", results)


if __name__ == "__main__":
    run()
