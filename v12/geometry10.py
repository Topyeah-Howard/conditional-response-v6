"""Multi-hypothesis geometry using normalized silhouette profiles at two resolutions."""

import cv2, numpy as np
from pathlib import Path
from mirrors import basis
from numba import njit

ROOT = Path(__file__).resolve().parent


def profile(mask, s):
    x, y, w, h = cv2.boundingRect(mask)
    if min(w, h) < 4:
        raise ValueError("UNRESOLVED")
    a = mask[y : y + h, x : x + w]
    v = []
    for t in (a, a.T):
        n = t.shape[0]
        b = np.stack(
            [t.argmax(0) / n, t[::-1].argmax(0) / n, t.mean(0), t.any(0)]
        ).astype("f")
        v.append(cv2.resize(b, (s, 4), interpolation=cv2.INTER_AREA).ravel())
    return np.r_[w / h, v[0], v[1]].astype("f")


@njit(cache=True)
def walk(x, roots, rules, leaves):
    out = np.empty((len(roots), leaves.shape[1]), np.float32)
    for j in range(len(roots)):
        i = roots[j]
        while rules[i, 0] >= 0:
            i = int(rules[i, 2] if x[int(rules[i, 0])] <= rules[i, 1] else rules[i, 3])
        out[j] = leaves[int(rules[i, 1])]
    return out


def fourier(p, side, S):
    return (
        basis(p, side).reshape(25, 5)[[0, *range(1, S + 1), *range(13, 13 + S)]].ravel()
    )


class Completion:
    def __init__(self):
        self.data = dict(np.load(ROOT / "completion.npz"))
