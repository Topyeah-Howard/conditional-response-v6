"""Replay frozen policies on both splits. Timed runs never reuse masks."""

import os

if hasattr(os, "sched_setaffinity"):
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
from model import Engine
from signals import SCALES
from extract import read
from pathlib import Path
import numpy as np, json, csv, time, sys, resource
from PIL import Image


def run(split):
    models = {n: Engine(n) for n in [200, 600]}
    data = [r for r in json.load(open("manifest.json")) if r["part"] == split]
    rng = np.random.default_rng(710)
    methods = [
        ("v6", 600),
        ("adaptive", 200),
        ("shape", 600),
        ("full", 600),
        ("visual", 600),
        ("adaptive", 600),
    ]
    warm = np.asarray(Image.open("warm.png").convert("RGB"))
    for net in models.values():
        for _ in range(3):
            net.predict(warm, views=True)
    cost = []
    sweep = []
    for i, r in enumerate(data):
        rgb = read(r)
        for j in rng.permutation(len(methods)):
            mode, n = methods[j]
            net = models[n]
            t = time.perf_counter_ns()
            c = time.process_time_ns()
            ans = net.predict(rgb, mode)
            cpu = time.process_time_ns() - c
            wall = time.perf_counter_ns() - t
            cost.append(
                dict(
                    id=r["id"],
                    label=r["label"],
                    method=(mode + str(n) if mode != "v6" else mode),
                    pred=ans["top"],
                    verdict=ans["verdict"],
                    stage=ans["stage"],
                    review=int(ans["review"]),
                    forced=ans.get("alternative", ans["top"]),
                    geometry=ans["geometry"],
                    projections=ans.get("n", 0),
                    iou=ans.get("fit", ""),
                    ms=wall / 1e6,
                    cpu_ms=cpu / 1e6,
                )
            )
        # Isolated accuracy sweep. The shared mask here is never used in the timings.
        m = net.seg(rgb)
        for n, net in models.items():
            for mode in ["coarse", "shape"] + ["s_" + str(s) for s in SCALES]:
                out = net.predict(rgb, mode, mask=m)
                sweep.append(
                    dict(id=r["id"], label=r["label"], n=n, level=mode, pred=out["top"])
                )
        if i % 50 == 0:
            print(split, i, flush=True)
    for table, key in [(cost, "predictions"), (sweep, "sweep")]:
        with open("results/" + split + "_" + key + ".csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)
    for name in dict.fromkeys(r["method"] for r in cost):
        sample = [r for r in cost if r["method"] == name]
        print(
            split,
            name,
            len(sample),
            sum(a["label"] == a["pred"] for a in sample),
            np.mean([a["ms"] for a in sample]),
            sum(a["review"] for a in sample),
            flush=True,
        )


if __name__ == "__main__":
    for split in sys.argv[1:] or ("test", "holdout"):
        run(split)
