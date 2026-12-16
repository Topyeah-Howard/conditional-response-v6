"""Paired synthetic comparison, recording errors on the same eligible side-view pairs."""

from simulate10 import pairs
from geometry10 import Completion
from signals import geo, Inverse, features
from mirrors import Mirrors
import numpy as np, cv2, csv
from pathlib import Path


def obstruct(removed, seed, i):
    # A vertical foreground gap at an independent, seeded position.
    x, y, w, h = cv2.boundingRect(removed)
    left = x + int(np.random.default_rng(seed * 100 + i).uniform(0.08, 0.77) * w)
    obs = removed.copy()
    obs[:, left : left + round(0.15 * w)] = 0
    return obs


def run():
    model = Completion()
    v9 = Mirrors()
    inv = Inverse()
    records = []
    for group, start, n in [("previous", 927000, 18), ("unseen", 1086000, 24)]:
        for seed, i, p, full, hidden, xy, vis in pairs(start, n, 24):
            if i == 0 and seed % 6 == 0:
                print(group, seed, flush=True)
            x, y, w, h = cv2.boundingRect(full)
            for label, m in [
                ("full", full),
                ("removed", hidden),
                ("gap", obstruct(hidden, seed, i)),
            ]:
                _, info = geo(inv, features(m))
                old = dict(
                    mirrors=v9.hypotheses(info["params"], cv2.boundingRect(m)),
                    parameters=info["params"],
                    relative_weight=1.0,
                )
                for k in ("v9", "coarse", "fine", "adaptive"):
                    pred = (
                        dict(candidates=[old], profile_s=0)
                        if k == "v9"
                        else model.infer(m, k)
                    )
                    best = pred["candidates"][0]
                    for side in range(2):
                        a = best["mirrors"][side]

                        def err(c):
                            return np.linalg.norm(
                                (np.array(c["mirrors"][side]["xy"]) - xy[side]) / [w, h]
                            )

                        actual = vis[side]
                        records.append(
                            dict(
                                group=group,
                                seed=seed,
                                view=i,
                                azimuth=p[6],
                                elevation=p[7],
                                q=p[8],
                                condition=label,
                                method=k,
                                side=2 * side - 1,
                                visible=actual,
                                truth_x=xy[side, 0] if actual else "",
                                truth_y=xy[side, 1] if actual else "",
                                x=a["xy"][0],
                                y=a["xy"][1],
                                visibility_score=a["visibility_score"],
                                error=err(best) if actual else "",
                                oracle_error=min(map(err, pred["candidates"]))
                                if actual
                                else "",
                                candidates=len(pred["candidates"]),
                                profile=pred["profile_s"],
                                weight=best["relative_weight"],
                                az_error=abs(
                                    (best["parameters"][6] - p[6] + 180) % 360 - 180
                                ),
                            )
                        )
    with open("results/geometry.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    summarize(records)


def summarize(rows):
    stats = []
    for group in ("unseen", "previous"):
        for condition in ("full", "removed", "gap"):
            for k in ("v9", "coarse", "fine", "adaptive"):
                r = [
                    z
                    for z in rows
                    if z["group"] == group
                    and z["condition"] == condition
                    and z["method"] == k
                ]
                v = [z for z in r if int(z["visible"])]
                e = np.array([float(z["error"]) for z in v])
                out = dict(
                    group=group,
                    condition=condition,
                    method=k,
                    eligible=len(e),
                    hits=int(sum(e <= 0.1)),
                    hit_rate=np.mean(e <= 0.1),
                    strict=np.mean(e <= 0.05),
                    median=np.median(e),
                    mean=e.mean(),
                    oracle=np.mean([float(z["oracle_error"]) <= 0.1 for z in v]),
                    az_median=np.median([float(z["az_error"]) for z in r]),
                    fine=np.mean([int(z["profile"]) == 48 for z in r]),
                    visibility_acc=np.mean(
                        [
                            (float(z["visibility_score"]) >= 0.5) == int(z["visible"])
                            for z in r
                        ]
                    ),
                )
                stats.append(out)
                print(
                    group,
                    condition,
                    k,
                    len(e),
                    out["hits"],
                    round(out["hit_rate"], 3),
                    round(out["median"], 4),
                    round(out["az_median"], 2),
                    round(out["fine"], 3),
                )
    with open("results/geometry_summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(stats[0]))
        writer.writeheader()
        writer.writerows(stats)


if __name__ == "__main__":
    run()
