"""Estimate the vocabulary's operating range and decide when to request more evidence."""

import json
from pathlib import Path
import numpy as np
from signals import SCALES
from fit import combine, quality


def operating_points(y, sc):
    rate0 = float((sc[y == 0] <= 0).mean())
    rate1 = float((sc[y == 1] > 0).mean())
    return dict(
        bus_recall=rate0,
        van_recall=rate1,
        bus_intrusion=1 - rate1,
        van_intrusion=1 - rate0,
        accuracy=quality(sc, y),
        worst_recall=min(rate0, rate1),
    )


def bands(scales):
    out = []
    for s in SCALES:
        if s in scales:
            if not out or SCALES.index(s) != SCALES.index(out[-1][-1]) + 1:
                out.append([])
            out[-1].append(s)
    return out


def calibrate(n):
    path = Path("weights" + str(n))
    a = np.load(path / "oof.npz")
    y = a["y"]
    cfg = dict(samples=n, scales={}, weights={})

    def logit(key, cols):
        pred, w = combine(np.stack([a[k] for k in cols], 1), y)
        cfg["weights"][key] = dict(names=cols, coef=w)
        return pred

    for s in SCALES:
        score = logit("single" + str(s), ["fine", str(s)])
        cfg["scales"][s] = operating_points(y, score)
    best = max(q["accuracy"] for q in cfg["scales"].values())
    valid = [
        s
        for s, q in cfg["scales"].items()
        if q["worst_recall"] >= 0.70 and q["accuracy"] >= best - 0.04
    ]
    cfg["bands"] = bands(valid)
    if not valid:
        # Keep a forced answer available without asserting any class membership.
        valid = [max(SCALES, key=lambda s: cfg["scales"][s]["accuracy"])]
    # At most four scales. Gaps in the admissible grid stay excluded.
    chosen = [
        valid[i]
        for i in np.unique(np.rint(np.linspace(0, len(valid) - 1, 4)).astype(int))
    ]
    cols = ["coarse", "fine"]
    scores = []
    for s in chosen:
        cols = cols + [str(s)]
        scores.append(logit("stage" + str(s), cols))
    cfg["stages"] = chosen
    last = scores[-1]
    both = logit("with_geometry", cols + ["geom"])
    # Accept a coarse outline alone only with enough empirical support.
    coarse = a["coarse"] - 0.5
    cfg["coarse_gate"] = 1.0
    for t in (0.45, 0.4, 0.35, 0.3, 0.25, 0.2):
        keep = np.abs(coarse) >= t
        if keep.sum() >= max(20, n // 20) and quality(coarse[keep], y[keep]) >= 0.94:
            cfg["coarse_gate"] = t
    # Prefer the least expensive cascade within one point of the full training-fold score.
    rankings = []
    for threshold in [1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 1000.0]:
        active = np.abs(coarse) < cfg["coarse_gate"]
        final = coarse * 10.0
        counts = []
        for j, z in enumerate(scores):
            counts.append(int(active.sum()))
            final[active] = z[active]
            active = active & (np.abs(z) < threshold)
        paid = sum(c * s * s for c, s in zip(counts, chosen))
        if quality(final, y) >= quality(last, y) - 0.01:
            rankings.append((paid, threshold, counts, final))
    if not rankings:
        cfg["coarse_gate"] = 1.0
        rankings = [(0, 1000.0, [n] * len(chosen), last)]
    _, cfg["gate"], cfg["training_counts"], z = min(rankings, key=lambda x: x[:2])
    cfg["fold_accuracy"] = quality(z, y)
    # Allow a class to cover approximately 90% of its held-out training scores.
    # Positive scores favor Van. Both classes or neither may cover a score.
    cfg["bus_max"] = float(np.quantile(z[y == 0], 0.90))
    cfg["van_min"] = float(np.quantile(z[y == 1], 0.10))
    cfg["review"] = max(0.50, abs(cfg["bus_max"]), abs(cfg["van_min"]))
    use = (np.abs(z) <= cfg["review"]) & (z == last)
    better = int(np.sum(((last > 0) != y) & ((both > 0) == y) & use))
    worse = int(np.sum(((last > 0) == y) & ((both > 0) != y) & use))
    cfg["geometry_corrected"] = better
    cfg["geometry_harmed"] = worse
    cfg["geometry_vote"] = better > worse and quality(a["geom"] - 0.5, y) >= 0.55
    cfg["geometry_accuracy"] = quality(a["geom"] - 0.5, y)
    cfg["review"] = min(cfg["review"], cfg["gate"])
    (path / "policy.json").write_text(json.dumps(cfg, indent=2))
    print(n, {k: v for k, v in cfg.items() if k not in ["weights", "scales"]})


if __name__ == "__main__":
    for n in (200, 600):
        calibrate(n)
