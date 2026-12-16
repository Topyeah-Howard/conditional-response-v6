"""Frozen model, randomized same-image, one logical CPU comparison."""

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
from pathlib import Path
import numpy as np, json, time, sys, cv2, hashlib
from PIL import Image
from engine9 import StructuralEngine
from engine10 import Engine as E10
from engine11 import Engine, MODES


def run():
    data = sum(
        [
            json.load(open(k + ".json"))
            for k in ["manifest", "replication", "unseen", "new11"]
        ],
        [],
    )
    for key in ("id", "sha", "png"):
        assert len({r[key] for r in data}) == len(data) == 2100
    frozen = sorted([*Path().glob("*.json"), *Path().glob("*.npz")])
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
        numpy=np.__version__,
        cv2=cv2.__version__,
        sha256={
            str(k): hashlib.sha256(k.read_bytes()).hexdigest()
            for k in frozen
            if str(k) not in ("training11.npz", "quality10.npz", "parts9_unused.npz")
        },
    )
    Path("results/environment.json").write_text(json.dumps(meta, indent=2))
    rng = np.random.default_rng(91149)
    engines = {"V9": StructuralEngine(), "V10": E10(), "V11": Engine()}

    def infer(im, k, views=False):
        a, b = k.split("_")
        return engines[a].classify(im, b, views)

    methods = ["V9_adaptive", "V10_adaptive", "V10_economy"] + [
        "V11_" + k for k in MODES
    ]
    sample = np.asarray(Image.open("warm.png").convert("RGB"))
    for i in range(3):
        for k in methods:
            infer(sample, k, True)
    for group, folder in [("new11", "new_rgb"), ("unseen", "unseen_rgb")]:
        photos = [r for r in data if r["part"] == group]
        assert len(photos) == 400
        rng.shuffle(photos)
        keys = (
            methods
            if group == "new11"
            else ["V10_adaptive", "V11_adaptive", "V11_cues", "V11_relations"]
        )
        with open("results/" + group + ".jsonl", "w") as f:
            for i, r in enumerate(photos):
                if i % 50 == 0:
                    print(group, i, flush=True)
                path = Path(folder, r["id"] + ".png")
                assert hashlib.sha256(path.read_bytes()).hexdigest() == r["png"]
                with Image.open(path) as im:
                    rgb = np.asarray(im.convert("RGB"))
                for k in rng.permutation(keys):
                    t = time.perf_counter_ns()
                    c = time.process_time_ns()
                    result = infer(rgb, k)
                    cpu = (time.process_time_ns() - c) / 1e6
                    dt = (time.perf_counter_ns() - t) / 1e6
                    f.write(
                        json.dumps(
                            dict(
                                id=r["id"],
                                label=r["label"],
                                method=k,
                                ms=dt,
                                cpu=cpu,
                                **result,
                            ),
                            allow_nan=False,
                            separators=(",", ":"),
                        )
                        + "\n"
                    )


if __name__ == "__main__":
    run()
