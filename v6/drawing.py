"""Progressive line response. Zero-length drawings stay undecidable."""

import json, math
from pathlib import Path
import numpy as np
from numba import njit
from ink import Index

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


@njit(cache=True)
def local(a, x):
    # Triangular spatial windows, soft axial orientation bins, line integral by midpoints.
    f = np.zeros(212, np.float32)
    for i in range(16):
        f[i] = (float(x[i]) - 7.0) * 0.35
    for j in range(len(a)):
        mx, my, u, v, w = a[j]
        if w <= 0:
            continue
        theta = (math.atan2(v, u) * 4 / math.pi) % 4
        k = int(theta)
        frac = theta - k
        n = max(1, int(math.ceil(18 * math.hypot(u, v))))
        for s in range(n):
            dt = (s + 0.5) / n - 0.5
            xx = 3 + 6 * (mx + u * dt)
            yy = 3 + 6 * (my + v * dt)
            for b in range(int(yy), min(7, int(yy) + 2)):
                for c in range(int(xx), min(7, int(xx) + 2)):
                    wt = w / n * (1 - abs(yy - b)) * (1 - abs(xx - c))
                    pos = 16 + 4 * (b * 7 + c)
                    f[pos + k % 4] += wt * (1 - frac)
                    f[pos + (k + 1) % 4] += wt * frac
    for j in range(16, 212):
        f[j] = math.sqrt(max(0.0, f[j])) * 12
    return f


def mlp(x, params):
    for w, b in zip(params[::2], params[1::2]):
        x = x @ w + b
        if x.shape[-1] != 20:
            np.maximum(x, 0, out=x)
    p = np.exp(x - x.max(axis=-1, keepdims=True))
    return p / p.sum(axis=-1, keepdims=True)


class Sketch:
    def __init__(self):
        self.index = Index(ROOT / "index_8B.npz")
        self.cfg = json.loads((ROOT / "gate.json").read_text())
        self.names = json.loads((ROOT / "spec.json").read_text())["names"]
        with np.load(ROOT / "fine.npz") as z:
            self.models = [
                [z[f"m{m}_{k}"] for k in range(6)] for m in range(self.cfg["networks"])
            ]
        with np.load(ROOT / "early.npz") as z:
            self.early = [z[f"arr_{i}"] for i in range(6)]

    def predict(self, drawing, mode="adaptive", unfinished=False):
        if mode not in ["coarse", "adaptive", "fine"]:
            raise ValueError(mode)
        a = normalize(lines(drawing))
        if not len(a):
            return {"stage": "NO_SIGNAL", "top": []}
        x = coarse(a)
        p = scores(self.index, x)
        if unfinished and len(drawing) == 1 and mode == "adaptive":
            p = mlp(local(a, x), self.early)
            return dict(
                stage="first",
                top=np.argsort(-p, kind="stable")[:3].tolist(),
                scores=p,
                code=x,
            )
        t = np.argsort(-p, kind="stable")
        refine = mode == "fine" or (
            mode == "adaptive" and p[t[0]] - p[t[1]] < self.cfg["margin"]
        )
        if refine:
            f = local(a, x)
            p = sum(mlp(f, m) for m in self.models) / len(self.models)
            t = np.argsort(-p, kind="stable")
        return dict(
            stage="fine" if refine else "coarse", top=t[:3].tolist(), scores=p, code=x
        )
