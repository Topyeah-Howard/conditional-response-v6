"""No training examples, mesh library, taxonomy or pose input at inference."""

from pathlib import Path
import numpy as np
import cv2
from features import features, frame, SIDE


def rings(xs, ys, zs):
    return np.array([[x, y, z] for z in zs for x in xs for y in ys])


def geometry(p):
    L, W, F, B, T, D = p[:6]
    body = rings([-0.5 * L, 0.5 * L], [-0.5 * W, 0.5 * W], [0.12, T, 1.0])
    x = body[-4:, 0]
    x += np.tan(np.deg2rad([B, B, -F, -F])) * (1 - T)
    parts = [
        body,
        rings([-0.4 * L, 0.4 * L], [-0.4 * W, 0.4 * W], [0.06, 0.22]),
        rings([-0.27 * L, 0.09 * L], [-0.34 * W, 0.34 * W], [0.99, 1 + D]),
    ]
    for a in (-0.30, 0.30):
        for b in (-0.45, 0.45):
            parts.append(
                rings(
                    [a * L - 0.12, a * L + 0.12],
                    [(b - 0.067) * W, (b + 0.067) * W],
                    [0, 0.28],
                )
            )
    return np.vstack(parts) - [0, 0, 0.5 * (1 + D)]


def rays(p, delta=0.0, elevation=0.0, distance_ratio=1.0):
    """Normalized pinhole coordinates, no pixel normalization here."""
    a, e = np.deg2rad([p[6] + delta, p[7] + elevation])
    c, s = np.cos(a), np.sin(a)
    u, v = np.cos(e), np.sin(e)
    z = geometry(p) @ np.array([[-s, c, 0], [v * c, v * s, -u], [-u * c, -u * s, -v]]).T
    z[:, 2] += p[0] * p[8] * distance_ratio
    if z[:, 2].min() <= 0:
        raise ValueError("Camera intersects hull")
    return z[:, :2] / z[:, 2:]


def response(p, delta=0.0, elevation=0.0, distance_ratio=1.0, n=32):
    """Continuous support of projected envelope in n directions, in focal-length units."""
    theta = np.arange(n) * 2 * np.pi / n
    return (
        rays(p, delta, elevation, distance_ratio)
        @ np.array([np.cos(theta), np.sin(theta)])
    ).max(0)


def project(p, delta=0.0):
    z = rays(p, delta)
    z = (z - (z.max(0) + z.min(0)) / 2) * (82 / np.ptp(z, axis=0).max()) + 47.5
    im = np.zeros((96, 96), np.uint8)
    for points in np.split(np.rint(z * 16).astype("int32"), [12, 20, 28, 36, 44, 52]):
        cv2.fillConvexPoly(im, cv2.convexHull(points), 1, shift=4)
    return frame(im)


def iou(a, b, v=1):
    return float(np.sum(a * b * v) / max(1, np.sum((a | b) * v)))


def width_est(h):
    w = np.array([r["weight"] for r in h])
    l = np.array([r["p"][0] for r in h])
    mu = w @ l
    return float(mu), float(0.13 + np.sqrt(w @ ((l - mu) ** 2)))


class Inverse:
    def __init__(self, filename=Path(__file__).with_name("inverse.npz")):
        with np.load(filename) as d:
            self.roots = d["roots"]
            self.rules = d["rules"]
            self.moments = d["moments"]

    def predict(self, silhouette):
        x, m, v = features(silhouette)
        nd = self.roots.copy()
        for _ in range(19):
            s = self.rules[nd]
            nx = np.where(x[s[:, 0].astype(int)] <= s[:, 1], s[:, 2], s[:, 3])
            nd = np.where(s[:, 0] < 0, nd, nx).astype(int)
        nodes = self.rules[nd]
        assert (nodes[:, 0] < 0).all()
        out = self.moments[nodes[:, 4].astype(int)].mean(0).astype(float)
        h = []
        for k, (mass, *t) in enumerate(out):
            if mass < 1e-5:
                continue
            p = np.array(t) / mass
            p[6] = (1 if k & 2 else -1) * (180 - p[6] if k & 1 else p[6])
            overlap = iou(project(p), m, v)
            h.append(
                dict(
                    mode=k,
                    p=p,
                    visible=overlap,
                    prior=mass,
                    weight=mass * np.exp(10 * (overlap - 1)),
                )
            )
        total = sum(r["weight"] for r in h)
        for r in h:
            r["weight"] /= total
        return sorted(h, key=lambda r: -r["weight"]), m, v
