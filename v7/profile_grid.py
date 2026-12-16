"""Additional latency sweep with complete fresh image-to-label runs."""

import os

if hasattr(os, "sched_setaffinity"):
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
import csv, json, time
import numpy as np
from extract import read
from model import Engine, SCALES
from PIL import Image


def run():
    rng = np.random.default_rng(2311)
    methods = ["coarse", "shape"] + ["s_" + str(s) for s in SCALES]
    net = Engine()
    warm = np.asarray(Image.open("warm.png").convert("RGB"))
    for mode in methods:
        net.predict(warm, mode)
    for split in ["test", "holdout"]:
        with open("results/" + split + "_sweep.csv") as f:
            frozen = {
                (r["id"], r["level"]): r["pred"]
                for r in csv.DictReader(f)
                if r["n"] == "600"
            }
        with open("results/" + split + "_timings.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "level", "ms", "cpu_ms"])
            for r in json.load(open("manifest.json")):
                if r["part"] != split:
                    continue
                rgb = read(r)
                for mode in rng.permutation(methods):
                    start = time.perf_counter_ns()
                    c = time.process_time_ns()
                    result = net.predict(rgb, mode)
                    cpu = time.process_time_ns() - c
                    elapsed = time.perf_counter_ns() - start
                    assert result["top"] == frozen[r["id"], mode]
                    w.writerow([r["id"], mode, elapsed / 1e6, cpu / 1e6])
        print(split, "checked", len(frozen), flush=True)


if __name__ == "__main__":
    run()
