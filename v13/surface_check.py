"""Evaluate disconnected fragments against source identity and common plane identity."""

from simulate import T, scene, render, motion_stream
from spatial import infer
from evaluate import labels, save
from surfaces import shared_surfaces, consensus
import numpy as np
from time import perf_counter
import cv2


def group_score(gt, label):
    i, j = np.triu_indices(len(gt), 1)
    same = gt[i] == gt[j]
    guess = (label[i] == label[j]) & (label[i] >= 0)
    return 2 * (same & guess).sum() / max(1, same.sum() + guess.sum())


def geometry(seed, case):
    mode = "mixed" if case == "original" else "alternate"
    K, planes = scene(seed, mode)
    if case == "coplanar":
        # The first two separate panels share one plane, move rigidly together and never touch.
        a, m, _, s = planes[2]
        planes[2] = a, m, planes[1][2].copy(), s
    if case != "original":
        # Change all target footprints, positions and surface normals.
        rng = np.random.default_rng(seed + 4124)
        for i, (a, mask, n, s) in enumerate(planes):
            if i:
                mask[:] = 0
                x, y = [(81, 75), (227, 68), (116, 158), (244, 164)][i - 1]
                x, y = np.array([x, y]) + rng.integers(-12, 13, 2)
                cv2.ellipse(
                    mask,
                    (int(x), int(y)),
                    (56, 38),
                    int(rng.integers(-18, 18)),
                    0,
                    360,
                    1,
                    -1,
                )
            n[:2] *= 1.8
    return (K, planes), mode


def sample(seed, case):
    (K, planes), mode = geometry(seed, case)
    obs = [render((K, planes), t, mode) for t in T]
    s = infer([o[0] for o in obs], T, motion_stream(mode))
    if "domain" not in s:
        raise RuntimeError(s["status"])
    ref = labels(s["reference"], obs[0][1])
    start = perf_counter()
    merged, _ = shared_surfaces(s)
    ms = 1000 * (perf_counter() - start)
    physical = ref.copy()
    if case == "coplanar":
        physical[physical == 2] = 1
    start = perf_counter()
    global_fit, _ = consensus(s)
    extra = 1000 * (perf_counter() - start)
    rows = []
    for policy, lab in [
        ("local", s["domain"]),
        ("joint", merged),
        ("consensus", global_fit),
    ]:
        rows.append(
            dict(
                seed=seed,
                case=case,
                policy=policy,
                tracks=len(lab),
                supported=int((lab >= 0).sum()),
                count=len(np.unique(lab[lab >= 0])),
                surfaces=len(planes) - int(case == "coplanar"),
                panels=len(planes),
                surface_f1=group_score(physical, lab),
                panel_f1=group_score(ref, lab),
                extra_ms=ms
                if policy == "joint"
                else extra
                if policy == "consensus"
                else 0,
            )
        )
    return rows


def run():
    rows = []
    for case in ["original", "ellipses", "coplanar", "fresh"]:
        for seed in (
            range(13001, 13025)
            if case == "original"
            else range(26001, 26025)
            if case == "fresh"
            else range(23001, 23025)
        ):
            rows.extend(sample(seed, case))
        for policy in ["local", "joint", "consensus"]:
            d = [r for r in rows if r["case"] == case and r["policy"] == policy]
            print(
                case,
                policy,
                [
                    round(np.mean([r[k] for r in d]), 4)
                    for k in ["count", "surfaces", "surface_f1", "panel_f1", "extra_ms"]
                ],
                sum(r["count"] == r["surfaces"] for r in d),
                flush=True,
            )
    save("surfaces", rows)


if __name__ == "__main__":
    run()
