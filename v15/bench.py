"""Paired evaluation with disjoint training, development and evaluation seeds."""

import csv
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from infer import predict
from metrics import score
from model import init, load
from scenes import sequence, unseen

BASE = Path("results")
MODES = [
    "standard",
    "vertical",
    "shape",
    "far",
    "interpolate",
    "coplanar",
    "close",
    "shift",
    "current",
]
SEEDS = (71, 72, 73)


def save(key, rows):
    with (BASE / (key + ".csv")).open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def summarize(rows):
    for key, keys in [
        ("summary", ["mode", "method"]),
        ("by_init", ["mode", "method", "init"]),
    ]:
        groups = defaultdict(list)
        for row in rows:
            groups[tuple(row[k] for k in keys)].append(row)
        results = []
        for group, g in groups.items():
            row = dict(zip(keys, group))
            row["scenes"] = len(set(a["scene"] for a in g))
            row["runs"] = len(g)
            for k in list(g[0])[4:]:
                vals = [z[k] for z in g if z[k] is not None]
                row[k] = np.mean(vals) if vals else None
            results.append(row)
        save(key, results)


def measure(result, target, truth, depth, hidden, observed):
    g = result.get("groups")
    m = score(truth, g) if g is not None else {}
    e = np.abs(255 * result["rgb"] - target).mean(2)
    return dict(
        rgb_mae=None if observed else e.mean(),
        hidden_fraction=hidden.mean() if not observed else None,
        hidden_mae=e[hidden].mean() if not observed and hidden.any() else None,
        seen_mae=e[~hidden].mean() if not observed and (~hidden).any() else None,
        response_mae=np.abs(result["response"] - depth).mean()
        if g is not None
        else None,
        iou=m.get("matched_iou"),
        pair_f1=m.get("pair_f1"),
        count=m.get("count"),
        expected=len(np.unique(truth)),
    )


def evaluate(modes=MODES):
    BASE.mkdir(exist_ok=True)
    weights = {
        (kind, seed): load(f"weights/{kind}{seed}.npz")
        for seed in SEEDS
        for kind in ["decoder", "mean"]
    }
    rows = []
    f, t, v, *_ = sequence(888)
    predict(f[:-1], t, v, weights["decoder", 71])
    for mode in modes:
        for scene in range(2000, 2000 + (48 if mode == "standard" else 24)):
            frames, t, v, labels, d = sequence(scene, mode)
            hidden = unseen(labels, t, v, d)
            observed = mode == "current"
            k = -2 if observed else -1
            if observed:
                t[-1] = t[-2]
            methods = list(weights.items()) + [(("geometry", 0), None)]
            if not observed:
                methods.append((("last", 0), None))
            if mode == "standard":
                methods.extend(
                    [
                        ((m, 71), weights["decoder", 71])
                        for m in ["uniform_time", "no_motion", "repeat"]
                    ]
                )
                methods.append((("untrained", 71), init()))
            for (name, seed), w in methods:
                start = time.perf_counter()
                result = predict(frames[:-1], t, v, w, name)
                ms = (time.perf_counter() - start) * 1000
                measurements = measure(
                    result, frames[k], labels[k], d[labels[k]], hidden, observed
                )
                rows.append(
                    dict(
                        mode=mode,
                        scene=scene,
                        method=name,
                        init=seed,
                        **measurements,
                        ms=ms,
                    )
                )
        save("observations", rows)
        summarize(rows)
        print(mode, len(rows), flush=True)


if __name__ == "__main__":
    evaluate()
