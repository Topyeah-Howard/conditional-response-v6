"""Progressive line response. Zero-length drawings stay undecidable."""

import json, math
from pathlib import Path
import numpy as np
from numba import njit


ROOT = Path(__file__).resolve().parent


@njit(cache=True)
def tree(x, roots, rules, prob):
    p = np.zeros(prob.shape[1])
    for node in roots:
        while rules[node, 4] < 0:
            f, b, le, ri, _ = rules[node]
            node = le if x[f] <= b else ri
        p += prob[rules[node, 4]]
    return p / len(roots)


def scores(model, x):
    return tree(x, model.roots, model.rules, model.prob)


def lines(drawing):
    return np.asarray(
        [
            (x0, y0, x1, y1)
            for x, y in drawing
            for x0, y0, x1, y1 in zip(x, y, x[1:], y[1:])
        ],
        dtype=np.float64,
    ).reshape(-1, 4)


@njit(cache=True)
def normalize(q):
    a = np.empty((len(q), 5))
    xmin = ymin = 1e30
    xmax = ymax = -1e30
    total = 0.0
    for j in range(len(q)):
        x, y, u, v = q[j]
        xmin = min(xmin, x, u)
        ymin = min(ymin, y, v)
        xmax = max(xmax, x, u)
        ymax = max(ymax, y, v)
        a[j, 4] = math.hypot(u - x, v - y)
        total += a[j, 4]
    if total <= 0:
        return a[:0]
    size = max(xmax - xmin, ymax - ymin)
    for j in range(len(q)):
        x, y, u, v = q[j]
        a[j, 0] = (x + u - xmin - xmax) / (2 * size)
        a[j, 1] = (y + v - ymin - ymax) / (2 * size)
        a[j, 2] = (u - x) / size
        a[j, 3] = (v - y) / size
        a[j, 4] /= total
    return a


@njit(cache=True)
def coarse(a):
    code = np.empty(16, np.uint8)
    for j in range(4):
        x = np.pi * math.cos(j * np.pi / 4)
        y = np.pi * math.sin(j * np.pi / 4)
        r = i = r2 = i2 = 0.0
        for k in range(len(a)):
            u, v, dx, dy, w = a[k]
            t = x * dx + y * dy
            ph = 2 * (x * u + y * v)
            z = w * (math.sin(t) / t if abs(t) > 1e-12 else 1.0)
            s = math.sin(ph)
            c = math.cos(ph)
            r += z * c
            i += z * s
            z *= math.cos(t)
            r2 += z * (c * c - s * s)
            i2 += z * 2 * c * s
        for l, vv in enumerate((r, i, r2, i2)):
            code[j * 4 + l] = round(7 * vv) + 7
    return code
