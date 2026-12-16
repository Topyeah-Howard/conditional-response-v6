"""Reconstruct rate tables, paired exact tests and vehicle-level bootstrap intervals."""

from pathlib import Path
import json, csv, numpy as np
from scipy.stats import binomtest
from collections import defaultdict


def read(name):
    return list(
        csv.DictReader(Path("results/" + name + ".csv").read_text().splitlines())
    )


def write(name, rows):
    with open("results/" + name + ".csv", "w", newline="") as f:
        a = csv.DictWriter(f, fieldnames=list(rows[0]))
        a.writeheader()
        a.writerows(rows)


def photos(group):
    d = defaultdict(dict)
    with open("results/" + group + ".jsonl") as f:
        for line in f:
            r = json.loads(line)
            assert r["id"] not in d[r["method"]]
            d[r["method"]][r["id"]] = r
    return d


def hit(r):
    return int(r["label"] == r["top"])


def photo_stats():
    stats = []
    pairs = []
    for group in ["new11", "unseen"]:
        data = photos(group)
        for k in [
            "V9_adaptive",
            "V10_adaptive",
            "V10_economy",
            "V11_plain",
            "V11_cues",
            "V11_relations",
            "V11_adaptive",
        ]:
            if k not in data:
                continue
            d = data[k]
            assert len(d) == 400 and d.keys() == data["V11_adaptive"].keys()
            rows = list(d.values())
            ok = sum(map(hit, rows))
            ci = binomtest(ok, len(rows)).proportion_ci(method="wilson")
            clear = [r for r in rows if r["verdict"] in ("bus", "van")]
            recall = lambda lab: np.mean([hit(r) for r in rows if r["label"] == lab])
            ms = [r["ms"] for r in rows]
            out = dict(
                group=group,
                method=k,
                n=len(rows),
                correct=ok,
                accuracy=ok / len(rows),
                low=ci.low,
                high=ci.high,
                bus=recall("bus"),
                van=recall("van"),
                mean_ms=np.mean(ms),
                cpu_ms=np.mean([r["cpu"] for r in rows]),
                p95_ms=np.percentile(ms, 95),
                clear=len(clear),
                clear_accuracy=np.mean(list(map(hit, clear))),
                overlap=sum(r["verdict"] == "overlap" for r in rows),
                unresolved=sum(r["verdict"] == "unresolved" for r in rows),
                segmented=sum(r["roi"] is not None for r in rows),
                reviewed=sum(r["review"] for r in rows),
                upgraded=sum(r["upgraded"] for r in rows)
                if k.startswith("V11")
                else "",
                checked=sum(r.get("agreement") is not None for r in rows),
            )
            stats.append(out)
            print(
                group,
                k,
                ok,
                round(out["mean_ms"], 3),
                round(out["cpu_ms"], 3),
                out["upgraded"],
                out["checked"],
            )
        for a, b in [
            ("V10_adaptive", "V11_adaptive"),
            ("V9_adaptive", "V11_adaptive"),
            ("V10_economy", "V11_adaptive"),
            ("V11_plain", "V11_cues"),
            ("V11_cues", "V11_relations"),
            ("V11_relations", "V11_adaptive"),
            ("V11_plain", "V11_adaptive"),
        ]:
            if a not in data or b not in data:
                continue
            dif = np.array([hit(data[b][i]) - hit(r) for i, r in data[a].items()])
            w = int((dif > 0).sum())
            l = int((dif < 0).sum())
            pairs.append(
                dict(
                    group=group,
                    baseline=a,
                    challenger=b,
                    corrected=w,
                    regressed=l,
                    delta=dif.mean(),
                    p=binomtest(w, w + l).pvalue if w + l else 1.0,
                )
            )
    write("summary", stats)
    write("pairs", pairs)


def geo_stats():
    d = defaultdict(list)
    for r in read("geometry"):
        d[(r["condition"], r["method"])].append(r)
    stats = []
    pairs = []
    for condition in ["full", "removed", "gap"]:
        per = {}
        for k in ["V10", "outline", "cues", "relations", "fused", "misaligned"]:
            rows = d[condition, k]
            assert len(rows) == 1152
            valid = [r for r in rows if int(r["visible"])]
            e = np.array([float(r["err"]) for r in valid])
            sizes = [float(r["size_err"]) for r in valid if r["size_err"]]
            vis = np.array([int(r["visible"]) for r in rows])
            scores = np.array([float(r["score"]) for r in rows])
            stats.append(
                dict(
                    condition=condition,
                    method=k,
                    eligible=len(e),
                    hits=(e <= 0.10).sum(),
                    rate=np.mean(e <= 0.10),
                    strict=np.mean(e <= 0.05),
                    median_error=np.median(e),
                    mean_error=e.mean(),
                    azimuth_median=np.median([float(r["az_error"]) for r in rows]),
                    size_n=len(sizes),
                    size_mae=np.mean(sizes) if sizes else "",
                    visibility=np.mean((scores >= 0.5) == vis),
                    sensitivity=np.mean(scores[vis == 1] >= 0.5),
                    specificity=np.mean(scores[vis == 0] < 0.5),
                    brier=np.mean((scores - vis) ** 2),
                )
            )
            per[k] = np.array(
                [
                    [
                        sum(
                            int(float(r["err"]) <= 0.10)
                            for r in valid
                            if r["seed"] == seed
                        ),
                        sum(r["seed"] == seed for r in valid),
                    ]
                    for seed in sorted(set(r["seed"] for r in rows))
                ]
            )
        rng = np.random.default_rng(1110)
        # Resample complete bodies within each of the three equally sized design families.
        idx = np.hstack(
            [rng.choice(np.arange(c, 24, 3), size=(10000, 8)) for c in range(3)]
        )
        for a, b in [
            ("V10", "fused"),
            ("outline", "cues"),
            ("cues", "relations"),
            ("outline", "relations"),
            ("relations", "fused"),
            ("misaligned", "relations"),
        ]:
            diff = per[b][:, 0] - per[a][:, 0]
            n = per[a][:, 1]
            lo, hi = np.percentile(diff[idx].sum(1) / n[idx].sum(1), [2.5, 97.5])
            pairs.append(
                dict(
                    condition=condition,
                    baseline=a,
                    challenger=b,
                    delta=diff.sum() / n.sum(),
                    low=lo,
                    high=hi,
                    bodies_better=sum(diff > 0),
                    bodies_worse=sum(diff < 0),
                )
            )
    write("geometry_summary", stats)
    write("geometry_pairs", pairs)


if __name__ == "__main__":
    geo_stats()
    photo_stats()
