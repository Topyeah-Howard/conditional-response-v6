"""Time independent single-image predictions. No reference boxes enter this program."""

import os

for k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[k] = "1"
if hasattr(os, "sched_setaffinity"):
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
import json, time, sys, platform, hashlib
from pathlib import Path
import numpy as np, cv2
from PIL import Image
from train_local import read
from engine8 import LocalEngine
from engine9 import StructuralEngine, MODES


def run(replication=False):
    data = json.load(open("manifest.json"))
    test = [r for r in data if r["split"] != "train"]
    assert len(test) == 500 and len({r["sha"] for r in data}) == 1100
    dest = "traces"
    if replication:
        test = json.load(open("replication.json"))
        for key in ("sha", "png", "id"):
            assert len(set(r[key] for r in data + test)) == len(data) + len(test)
        dest = "replication"
    files = [
        "policy9.json",
        "parts9.npz",
        "mirror9.npz",
        "detectors.npz",
        "local_weights.npz",
        "vehicle400_0.npz",
        "inverse.npz",
        "policy8.json",
        "manifest.json",
    ]
    if replication:
        files.append("replication.json")
    meta = dict(
        python=sys.version,
        numpy=np.__version__,
        opencv=cv2.__version__,
        platform=platform.platform(),
        cpu=next(
            (
                x.split(":")[-1].strip()
                for x in Path("/proc/cpuinfo").read_text().splitlines()
                if x.startswith("model name")
            ),
            "unknown",
        )
        if Path("/proc/cpuinfo").exists()
        else "unknown",
        sha256={k: hashlib.sha256(Path(k).read_bytes()).hexdigest() for k in files},
    )
    meta_path = Path(
        "results/" + ("replication_" if replication else "") + "environment.json"
    )
    if replication:
        assert json.load(open("results/environment.json"))["sha256"] == {
            k: v for k, v in meta["sha256"].items() if k != "replication.json"
        }
    meta_path.write_text(json.dumps(meta, indent=2))
    engines = {"v8": LocalEngine(), "v9": StructuralEngine()}
    methods = ["v8_" + k for k in ("rank3", "rank6", "adaptive", "fast", "all")] + [
        "v9_" + k for k in MODES
    ]

    def predict(rgb, k, views=False):
        v, mode = k.split("_")
        return engines[v].classify(rgb, mode, views)

    rng = np.random.default_rng(1909)
    warm = np.asarray(Image.open("warm.png").convert("RGB"))
    for j in range(3):
        for k in methods:
            predict(warm, k, True)
    with open("results/" + dest + ".jsonl", "w") as f:
        for j, item in enumerate(test):
            path = Path("fresh_rgb" if replication else "rgb", item["id"] + ".png")
            assert hashlib.sha256(path.read_bytes()).hexdigest() == item["png"]
            rgb = np.asarray(Image.open(path).convert("RGB"))
            for k in rng.permutation(methods):
                start = time.perf_counter_ns()
                cpu = time.process_time_ns()
                res = predict(rgb, k)
                cpu = (time.process_time_ns() - cpu) / 1e6
                ms = (time.perf_counter_ns() - start) / 1e6
                row = dict(
                    id=item["id"],
                    label=item["label"],
                    group=item["part"],
                    method=k,
                    ms=ms,
                    cpu_ms=cpu,
                    width=rgb.shape[1],
                    height=rgb.shape[0],
                    **res,
                )
                f.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
            if j % 50 == 0:
                print(j, flush=True)


if __name__ == "__main__":
    run("--replication" in sys.argv)
