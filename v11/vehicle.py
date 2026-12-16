"""Mask -> coarse signal -> optional verification -> bounded 3D projection."""

from drawing import ROOT, normalize, coarse, njit
import numpy as np, cv2, json, math
from features import features, frame, cut


def bins(y, g):
    return int(g) * 12 + int(((y[6] + 15) % 360) // 30)


def examples(split):
    rng = np.random.default_rng({"train": 645, "cal": 440, "test": 470}[split])
    with np.load(ROOT / (split + ".npz")) as a:
        for i, (ms, y, (seed, g)) in enumerate(zip(a["masks"], a["y"], a["meta"])):
            src = frame(ms[0])
            for name, m in [("full", ms[0]), ("partial", cut(src, rng))]:
                yield i, int(seed), bins(y, g), name, m, y, ms[1:]


def outline(mask):
    lines = cv2.findContours(
        (mask > 0).astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )[0]
    if not lines:
        raise ValueError("NO_SIGNAL")
    pts = cv2.approxPolyDP(max(lines, key=cv2.contourArea), 2.5, True)[:, 0].astype(
        np.float64
    )
    if len(pts) < 2:
        raise ValueError("NO_SIGNAL")
    return coarse(normalize(np.c_[pts, np.roll(pts, -1, axis=0)]))


def detailed(x, code):
    return np.r_[np.rint(x * 128), code].astype("int32")


@njit(cache=True)
def posterior(x, roots, rules, stats):
    out = np.zeros((8, 10), np.float32)
    for node in roots:
        while rules[node, 0] >= 0:
            s = rules[node]
            node = int(s[2] if x[int(s[0])] <= s[1] else s[3])
        out += stats[int(rules[node, 4])]
    return out / np.float32(len(roots))
