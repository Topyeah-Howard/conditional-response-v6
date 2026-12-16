"""Cold data access is outside the timer. Each randomized pipeline starts from RGB."""

import os

if hasattr(os, "sched_setaffinity"):
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
import csv, json, time
from pathlib import Path
import numpy as np
from PIL import Image
from engine8 import LocalEngine, MODES
from model import Engine
from train_local import read


def run():
    data = json.loads(Path("manifest.json").read_text())
    methods = ["v7", "v7_s8", *MODES]
    rng = np.random.default_rng(801)
    current = LocalEngine()
    old = Engine()

    def predict(rgb, k, views=False):
        if k in ("v7", "v7_s8"):
            return old.predict(rgb, "adaptive" if k == "v7" else "s_8", views)
        return current.classify(rgb, k, views)

    with Image.open("warm.png") as a:
        warm = np.asarray(a.convert("RGB"))
    for _ in range(3):
        for k in methods:
            predict(warm, k, k in ("adaptive", "v7"))
    Path("results").mkdir(exist_ok=True)
    for split in ["test", "holdout", "new"]:
        items = [r for r in data if r["part"] == split]
        rows = []
        for i, r in enumerate(items):
            rgb = read(r)
            for k in rng.permutation(methods):
                start = time.perf_counter_ns()
                c = time.process_time_ns()
                a = predict(rgb, k)
                cpu = time.process_time_ns() - c
                wall = time.perf_counter_ns() - start
                chosen = a.get("selected", [])
                rows.append(
                    dict(
                        id=r["id"],
                        label=r["label"],
                        method=k,
                        pred=a["top"],
                        verdict=a["verdict"],
                        ms=wall / 1e6,
                        cpu_ms=cpu / 1e6,
                        margin=a.get("margin", a.get("margin2d", "")),
                        segment=int(k.startswith("v7") or a.get("roi") is not None),
                        count=len(chosen),
                        positions=" ".join(str(z["index"]) for z in chosen),
                        area=a.get("area", ""),
                        review=int(a["review"]),
                        fit=a.get("fit", ""),
                        status=a["geometry"],
                        stage=a.get("stage", ""),
                    )
                )
            if i % 50 == 0:
                print(split, i, flush=True)
        with open("results/" + split + ".csv", "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        for k in methods:
            q = [a for a in rows if a["method"] == k]
            print(
                split,
                k,
                sum(a["pred"] == a["label"] for a in q),
                round(np.mean([a["ms"] for a in q]), 3),
                round(np.mean([a["count"] for a in q]), 3),
                flush=True,
            )


if __name__ == "__main__":
    run()
