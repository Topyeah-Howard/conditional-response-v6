import collections, csv, json
from pathlib import Path
import numpy as np


def read(name):
    with open(name + ".csv") as f:
        return list(csv.DictReader(f))


def run():
    rows = read("runs") + read("reference")
    costs = read("cost")
    summary = []
    diff = []
    rng = np.random.default_rng(66)
    for part in ["vehicle", "diverse", "unseen"]:
        pool = collections.defaultdict(list)
        for r in rows:
            if r["part"] == part:
                pool[r["model"]].append(r)
        by_model = {}
        for name, rs in pool.items():
            seeds = sorted(set(r["seed"] for r in rs))
            arr = [[r for r in rs if r["seed"] == s] for s in seeds]
            assert all(
                [r["id"] for r in a] == [r["id"] for r in pool["position"]] for a in arr
            )
            m = np.array([[float(r["iou"]) for r in a] for a in arr])
            by_model[name] = m.mean(0)
            x = dict(
                group=part,
                model=name,
                n=m.shape[1],
                seed_count=len(seeds),
                mean_iou=float(m.mean()),
                seed0_iou=float(m[0].mean()),
                min_seed=float(m.mean(1).min()),
                max_seed=float(m.mean(1).max()),
                boundary_f=float(np.mean([float(r["bf"]) for r in rs])),
                iou50=float((m >= 0.5).mean()),
            )
            if part == "vehicle":
                x.update(
                    hits=sum(r["label"] == r["pred"] for r in arr[0]),
                    rejections=sum(not r["pred"] for r in arr[0]),
                )
                times = (
                    [r for r in costs if r["model"] == name]
                    if name != "U2NetP"
                    else [dict(ms=r["segment_ms"], cpu_ms=r["cpu_ms"]) for r in arr[0]]
                )
                if times:
                    t = np.array([float(r["ms"]) for r in times])
                    x.update(
                        mean_ms=float(np.mean(t)),
                        median_ms=float(np.median(t)),
                        p95_ms=float(np.percentile(t, 95)),
                        cpu_ms=float(np.mean([float(r["cpu_ms"]) for r in times])),
                        total_ms=float(
                            t.mean() + np.mean([float(r["head_ms"]) for r in arr[0]])
                        ),
                    )
            summary.append(x)
        for b, a in [
            ("vehicle400", "vehicle100"),
            ("mixed400", "vehicle400"),
            ("mixed800", "vehicle400"),
            ("mixed800", "position"),
            ("mixed800", "U2NetP"),
        ]:
            delta = by_model[b] - by_model[a]
            low, high = np.quantile(
                rng.choice(delta, (5000, len(delta))).mean(1), [0.025, 0.975]
            )
            diff.append(
                dict(
                    group=part,
                    later=b,
                    earlier=a,
                    mean=delta.mean(),
                    low=low,
                    high=high,
                )
            )
    for name, items in [("summary", summary), ("deltas", diff)]:
        with open(name + ".csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(
                f, fieldnames=list(dict.fromkeys(k for row in items for k in row))
            )
            w.writeheader()
            w.writerows(items)
    Path("results.json").write_text(
        json.dumps(dict(summary=summary, differences=diff), indent=2)
    )
    for row in summary:
        print(
            row["group"],
            row["model"],
            *(round(row[k], 4) for k in ["mean_iou", "seed0_iou", "boundary_f"]),
            row.get("hits"),
            round(row.get("mean_ms", 0), 2),
        )


if __name__ == "__main__":
    run()
