"""Predeclared scenarios and measurements. All targets stay outside inference."""

import csv
import json
import platform
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import scipy
import skimage

from memory import correspond, propose_complete, remember, retrieve, transfer
from metrics import score
from partition import build, cold
from scenes import observe

CASES = ["normal", "islands", "colour", "coplanar", "hidden_edge", "twin"]


def save(key, rows):
    Path("results").mkdir(exist_ok=True)
    with open("results/" + key + ".csv", "w") as fp:
        w = csv.DictWriter(fp, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def read(key):
    with open("results/" + key + ".csv") as f:
        return list(csv.DictReader(f))


def avg(rows, key):
    a = [float(d[key]) for d in rows if d[key] not in ("", None)]
    return float(np.mean(a)) if a else None


def summarize():
    rows = read("observations")
    for key, selected in [("summary", rows), ("by_case", rows)]:
        d = defaultdict(list)
        for r in selected:
            d[
                (r["case"] if key == "by_case" else "all", r["stage"], r["method"])
            ].append(r)
        out = []
        for (case, stage, method), items in d.items():
            out.append(
                dict(
                    case=case,
                    stage=stage,
                    method=method,
                    n=len(items),
                    **{k: avg(items, k) for k in list(rows[0])[4:]},
                )
            )
        save(key, out)


def obstruction(q, seed):
    rng = np.random.default_rng(seed + 417)
    patch = rng.integers(0, 256, (44, 41, 3), np.uint8)
    dst = q.copy()
    area = np.zeros(q.shape[:2], bool)
    x, y = rng.integers(45, 175), rng.integers(15, 105)
    area[y : y + 92, x : x + 90] = True
    dst[y : y + 92, x : x + 90] = cv2.resize(patch, (90, 92))
    return dst, area


def measure(fn, *args):
    t = time.perf_counter()
    r = fn(*args)
    return r, (time.perf_counter() - t) * 1e3


def evaluate(seeds=range(31000, 31018)):
    rows = []
    controls = []
    pairs = []
    # Warm the inference path separately from the scored sequences.
    data = observe(61, "islands")
    state = build(*data[:3])
    cold(data[4])
    retrieve(remember(state), data[4])
    for seed in seeds:
        hidden = None
        for case in CASES:
            frames, t, m, gt, q, truth = observe(seed, case)
            empty = np.full(gt.shape, -1, "i")

            def log(stage, key, mask, ms, target):
                a = score(target, mask)
                rows.append(
                    dict(seed=seed, case=case, stage=stage, method=key, **a, ms=ms)
                )

            s, ms = measure(build, frames, t, m)
            single, cs = measure(cold, frames[0])
            log("reference", "cold", single, cs, gt)
            for k in ["sparse", "raw", "layer", "region"]:
                log("reference", k, s.get(k, empty), ms if k == "region" else None, gt)
            if case == "hidden_edge":
                hidden = (frames[0], gt, single, s.get("region", empty))
            if case == "twin":
                assert np.array_equal(hidden[0], frames[0]) and np.array_equal(
                    hidden[2], single
                )
                pairs.append(
                    dict(
                        seed=seed,
                        shared_input=1,
                        truth_agreement=score(hidden[1], gt)["pair_f1"],
                    )
                )

            b, build_ms = measure(remember, s)
            single, cs = measure(cold, q)
            log("query", "cold", single, cs, truth)
            log("query", "reuse", s.get("region", empty), None, truth)

            def planar():
                if b is None:
                    return empty
                return transfer(b, q, correspond(b, q))

            flat, fms = measure(planar)
            log("query", "global_warp", flat, fms, truth)
            r, rms = measure(retrieve, b, q)
            log("query", "projected", r["unchecked"], None, truth)
            log("query", "verified", r["region"], rms, truth)
            filled, extra = measure(propose_complete, r["region"], r["unchecked"])
            log("query", "forced", filled, rms + extra, truth)
            other = observe(seed + 10000, case)[4]
            negative = retrieve(b, other)
            image, area = obstruction(q, seed)
            altered = retrieve(b, image)
            controls.append(
                dict(
                    seed=seed,
                    case=case,
                    build_ms=ms,
                    prepare_ms=build_ms,
                    registered=int(r["status"] == "REGISTERED"),
                    wrong_registered=int(negative["status"] == "REGISTERED"),
                    wrong_coverage=(negative["region"] >= 0).mean(),
                    obstructed_registered=int(altered["status"] == "REGISTERED"),
                    covered_before=(r["region"][area] >= 0).mean(),
                    patch_unchecked=(altered["unchecked"][area] >= 0).mean(),
                    patch_verified=(altered["region"][area] >= 0).mean(),
                    outside=(altered["region"][~area] >= 0).mean(),
                    outside_before=(r["region"][~area] >= 0).mean(),
                )
            )
        print(seed, flush=True)
    save("observations", rows)
    save("controls", controls)
    save("twins", pairs)
    summarize()
    Path("results/environment.json").write_text(
        json.dumps(
            dict(
                python=sys.version,
                numpy=np.__version__,
                cv2=cv2.__version__,
                scipy=scipy.__version__,
                skimage=skimage.__version__,
                platform=platform.platform(),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    evaluate()
