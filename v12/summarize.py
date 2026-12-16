"""Tables recomputed entirely from saved per-observation records."""

from collections import defaultdict
from metrics import save
import numpy as np, csv, json
from pathlib import Path


def read(name):
    with open("results/" + name + ".csv") as f:
        return list(csv.DictReader(f))


def mean(rows, k):
    return float(np.mean([float(r[k]) for r in rows]))


def groups(rows, key):
    d = defaultdict(list)
    for r in rows:
        d[key(r)].append(r)
    return d


def ratio(rows, n, d):
    return sum(float(r[n]) for r in rows) / max(1, sum(float(r[d]) for r in rows))


def run(stills, clips):
    metrics = []
    pairs = []
    rng = np.random.default_rng(12)
    for group, rows in groups(stills, lambda r: r["group"]).items():
        methods = groups(rows, lambda r: r["method"])
        for k in ["v11", "coarse", "uniform", "adaptive", "dense", "oracle"]:
            if k not in methods:
                continue
            cases = methods[k]
            n = sum(int(r["n"]) for r in cases)
            hits = sum(int(r["hits"]) for r in cases)
            measured = k != "oracle"
            v12 = measured and k != "v11"
            metrics.append(
                dict(
                    group=group,
                    method=k,
                    images=len(cases),
                    iou=mean(cases, "iou"),
                    bf=mean(cases, "bf"),
                    hits=hits,
                    n=n,
                    rate=hits / n if n else "",
                    ms=mean(cases, "ms") if measured else "",
                    p95=np.percentile([float(r["ms"]) for r in cases], 95)
                    if measured
                    else "",
                    cpu=mean(cases, "cpu") if measured else "",
                    tiles=mean(cases, "count") if v12 else "",
                    render_routes=sum(float(r["rendered"]) > 0.5 for r in cases)
                    if v12
                    else "",
                )
            )
        for k in ["v11", "coarse", "uniform", "dense"]:
            ref = {r["key"]: r for r in methods[k]}
            for metric in ["iou", "bf"] + (["hits"] if "oracle" in methods else []):
                blocks = defaultdict(lambda: np.zeros(2))
                for r in methods["adaptive"]:
                    blocks[r["unit"] if "oracle" in methods else r["key"]] += [
                        float(r[metric]) - float(ref[r["key"]][metric]),
                        int(r["n"]) if metric == "hits" else 1,
                    ]
                vals = np.array(list(blocks.values()))
                samples = vals[rng.integers(len(vals), size=(3000, len(vals)))].sum(1)
                lo, hi = np.percentile(samples[:, 0] / samples[:, 1], [2.5, 97.5])
                pairs.append(
                    dict(
                        group=group,
                        reference=k,
                        metric=metric,
                        delta=vals[:, 0].sum() / vals[:, 1].sum(),
                        low=lo,
                        high=hi,
                        units=len(vals),
                    )
                )
    save("summary", metrics)
    save("paired", pairs)
    if not clips:
        return
    sequence = []
    for event, rows in [("all", clips), *groups(clips, lambda r: r["event"]).items()]:
        for k, cases in sorted(groups(rows, lambda r: r["mode"]).items()):
            sequence.append(
                dict(
                    event=event,
                    mode=k,
                    frames=len(cases),
                    iou=mean(cases, "iou"),
                    bf=mean(cases, "bf"),
                    boundary_coverage=mean(cases, "boundary_coverage"),
                    tiles=mean(cases, "count"),
                    cache=mean(cases, "cached"),
                    reuse=sum(r["reuse"] == "True" for r in cases),
                    ms=mean(cases, "ms"),
                    cpu=mean(cases, "cpu"),
                    p95=np.percentile([float(r["ms"]) for r in cases], 95),
                    stable_selected=ratio(cases, "stable_selected", "stable_target"),
                    ambiguous_selected=ratio(cases, "ambiguous_selected", "ambiguous"),
                    changed_selected=ratio(cases, "changed_selected", "changed"),
                )
            )
    save("events", sequence)


if __name__ == "__main__":
    run(read("still"), read("clips") if Path("results/clips.csv").exists() else [])
