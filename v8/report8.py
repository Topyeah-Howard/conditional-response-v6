"""Aggregate paired predictions, resource costs, and concrete tile use."""

import csv, json, numpy as np
from pathlib import Path
from scipy.stats import binomtest
from collections import Counter
from statistics import mean

NAMES = {
    "v7": "V7 adaptive",
    "v7_s8": "V7 fixed S=8",
    "global": "V8 whole thumbnail",
    "base": "V8 previews only",
    "fixed": "V8 fixed three",
    "rank3": "V8 ranked three",
    "rank6": "V8 ranked six",
    "all": "V8 all nine",
    "fast": "V8 fast",
    "adaptive": "V8 adaptive",
}
SPLITS = {
    "test": "Original test",
    "holdout": "Previous validation",
    "new": "Fresh test",
}


def read(split):
    with open("results/" + split + ".csv") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with open("results/" + path + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def measure(split, rows):
    table = {k: {r["id"]: r for r in rows if r["method"] == k} for k in NAMES}
    n = len(table["v7"])
    assert len(rows) == n * len(NAMES)
    output = []
    zone = []
    pairs = []
    for k, items in table.items():
        assert set(items) == set(table["v7"])
        hits = sum(r["label"] == r["pred"] for r in items.values())
        bus = sum(r["label"] == r["pred"] == "bus" for r in items.values())
        assert sum(r["label"] == "bus" for r in items.values()) == n // 2
        lo, hi = binomtest(hits, n).proportion_ci(method="wilson")
        v = list(items.values())
        selected = [r for r in v if int(r["count"]) > 0]
        single = [r for r in v if r["verdict"] in ("bus", "van")]
        latency = [float(r["ms"]) for r in v]
        counts = Counter(r["count"] for r in v)
        area = mean(float(r["area"]) for r in v) if not k.startswith("v7") else None
        output.append(
            dict(
                split=split,
                method=k,
                n=n,
                hits=hits,
                accuracy=hits / n,
                ci_low=lo,
                ci_high=hi,
                bus_recall=bus * 2 / n,
                van_recall=(hits - bus) * 2 / n,
                mean_ms=mean(latency),
                median_ms=float(np.median(latency)),
                p95_ms=float(np.percentile(latency, 95)),
                cpu_ms=mean(float(r["cpu_ms"]) for r in v),
                fps=1000 / mean(latency),
                no_segment=sum(r["segment"] == "0" for r in v),
                no_tiles=counts["0"],
                three=counts["3"],
                six=counts["6"],
                nine=counts["9"],
                tiles=mean(int(r["count"]) for r in v),
                area=area,
                area_when_used=mean(float(r["area"]) for r in selected)
                if selected
                else None,
                reviews=sum(int(r["review"]) for r in v),
                single=len(single),
                single_hits=sum(r["label"] == r["verdict"] for r in single),
                overlap=sum(r["verdict"] == "overlap" for r in v),
                unresolved=sum(r["verdict"] == "unresolved" for r in v),
            )
        )
        freq = Counter(int(s) for r in v for s in r["positions"].split())
        zone.append(
            dict(
                split=split,
                method=k,
                reviewed=len(selected),
                **{f"z{j}": freq[j] for j in range(9)},
            )
        )
    for k, ref in [
        ("adaptive", "v7"),
        ("fast", "v7"),
        ("adaptive", "base"),
        ("rank3", "fixed"),
        ("adaptive", "all"),
        ("fast", "v7_s8"),
    ]:
        a, b = table[k], table[ref]
        wins = losses = 0
        for i in a:
            label = a[i]["label"]
            assert label == b[i]["label"]
            wins += a[i]["pred"] == label and b[i]["pred"] != label
            losses += a[i]["pred"] != label and b[i]["pred"] == label
        p = binomtest(wins, wins + losses).pvalue if wins + losses else 1.0
        pairs.append(
            dict(
                split=split,
                method=k,
                reference=ref,
                corrected=wins,
                introduced=losses,
                delta_points=100 * (wins - losses) / n,
                p_value=p,
            )
        )
    return output, zone, pairs


def summarize():
    stats = []
    zones = []
    pairs = []
    for split in SPLITS:
        s, z, p = measure(split, read(split))
        stats += s
        zones += z
        pairs += p
    write("summary", stats)
    write("zones", zones)
    write("paired", pairs)
    return stats, zones, pairs


if __name__ == "__main__":
    summarize()
