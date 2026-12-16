"""Time independent batch-one pipelines on the same decoded images."""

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
import hashlib, time, json, platform, sys
from pathlib import Path
import cv2, numpy as np
from PIL import Image
from engine8 import LocalEngine
from engine9 import StructuralEngine
from engine10 import Engine, MODES


def run(exploratory=False):
    data = sum(
        (
            json.loads(Path(k + ".json").read_text())
            for k in ("manifest", "replication", "unseen")
        ),
        [],
    )
    assert len(data) == 1700
    for key in ("id", "sha", "png"):
        assert len(set(r[key] for r in data)) == 1700
    frozen = [
        "completion.npz",
        "local_weights.npz",
        "inverse.npz",
        "detectors.npz",
        "mirror9.npz",
        "parts9.npz",
        "vehicle400_0.npz",
        "policy8.json",
        "policy9.json",
        "policy10.json",
        "scene10.npz",
        "experts.npz",
        "manifest.json",
        "replication.json",
        "unseen.json",
    ]
    if exploratory:
        frozen.append("economy.json")
    meta = dict(
        cpu=next(
            (
                l.split(":")[-1].strip()
                for l in Path("/proc/cpuinfo").read_text().splitlines()
                if l.startswith("model name")
            ),
            "unknown",
        )
        if Path("/proc/cpuinfo").exists()
        else "unknown",
        python=sys.version,
        platform=platform.platform(),
        opencv=cv2.__version__,
        numpy=np.__version__,
        sha256={k: hashlib.sha256(Path(k).read_bytes()).hexdigest() for k in frozen},
    )
    Path(
        "results/economy_environment.json"
        if exploratory
        else "results/environment.json"
    ).write_text(json.dumps(meta, indent=2))
    e = {"v8": LocalEngine(), "v9": StructuralEngine(), "v10": Engine()}
    old = ["v8_adaptive", "v9_adaptive", "v10_adaptive", "v10_fast"]
    allmethods = ["v8_adaptive", "v8_fast", "v9_adaptive"] + [
        "v10_" + k for k in MODES if k != "economy"
    ]
    if exploratory:
        allmethods = ["v10_adaptive", "v9_adaptive", "v10_economy"]

    def predict(rgb, k, views=False):
        a, b = k.split("_")
        return e[a].classify(rgb, b, views)

    warm = np.asarray(Image.open("warm.png").convert("RGB"))
    for j in range(3):
        for k in allmethods:
            predict(warm, k, True)
    rng = np.random.default_rng(17293)
    for group in ["unseen"] if exploratory else ["unseen", "replication", "previous"]:
        rows = [
            r
            for r in data
            if (
                r["part"] in ("new", "holdout", "test")
                if group == "previous"
                else r["part"] == group
            )
        ]
        rng.shuffle(rows)
        methods = allmethods if group == "unseen" else old
        with open(
            "results/" + ("economy" if exploratory else group) + ".jsonl", "w"
        ) as f:
            for i, r in enumerate(rows):
                if i % 50 == 0:
                    print(group, i, flush=True)
                path = Path(
                    dict(unseen="unseen_rgb", replication="fresh_rgb", previous="rgb")[
                        group
                    ],
                    r["id"] + ".png",
                )
                assert hashlib.sha256(path.read_bytes()).hexdigest() == r["png"]
                with Image.open(path) as im:
                    rgb = np.asarray(im.convert("RGB"))
                for k in rng.permutation(methods):
                    start = time.perf_counter_ns()
                    cpu = time.process_time_ns()
                    ans = predict(rgb, k)
                    elapsed_cpu = (time.process_time_ns() - cpu) / 1e6
                    elapsed = (time.perf_counter_ns() - start) / 1e6
                    rec = dict(
                        id=r["id"],
                        label=r["label"],
                        method=k,
                        ms=elapsed,
                        cpu=elapsed_cpu,
                        **ans,
                    )
                    f.write(
                        json.dumps(rec, allow_nan=False, separators=(",", ":")) + "\n"
                    )


if __name__ == "__main__":
    run("--economy" in sys.argv)
