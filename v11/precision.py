"""Estimate geometric anchors, local evidence quality and directional responses at precision S."""

import numpy as np, cv2
from local import crop, locate, contrast, oriented
from signals import hog, unit
from pathlib import Path
from geometry10 import Completion
from structure import Locator

ROOT = Path(__file__).resolve().parent
SCALES = (6, 12, 18)
ROLES = (
    "body",
    "glazing_band",
    "lower_band",
    "left_end",
    "right_end",
    "wheel",
    "mirror",
)


def descriptor(tile, s):
    # A grid of S x S gradient cells. Preserve oriented correlations at multiple spatial extents.
    a = cv2.resize(tile, (8 * s, 8 * s), interpolation=cv2.INTER_AREA)
    v = oriented(a, s, True)
    gray = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    e = cv2.Canny(gray, 60, 145)
    edges = cv2.resize(e, (12, 12), interpolation=cv2.INTER_AREA).astype("f")
    return np.concatenate(
        v + [0.48 * contrast(a), 0.35 * unit(edges + edges[:, ::-1]).ravel()]
    )


def centered(rect, X, Y, dw, dh):
    l, t, r, b = rect
    W, H = r - l, b - t
    w = max(1, min(W, round(dw * W)))
    h = max(1, min(H, round(dh * H)))
    x = max(l, min(r - w, round(X - w / 2)))
    y = max(t, min(b - h, round(Y - h / 2)))
    return (x, y, x + w, y + h)


def evidence(im, mask, b):
    a = cv2.resize(crop(im, b), (32, 32), interpolation=cv2.INTER_AREA)
    contrast = float(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).std())
    fraction = float(cv2.mean(crop(mask, b))[0])
    return min(1.0, fraction / 0.55) * min(1.0, contrast / 32)


class Proposals:
    def __init__(self):
        self.loc = Locator(dict(np.load(ROOT / "detectors.npz")))
        self.inverse = Completion()

    @staticmethod
    def body(im, mask, rect):
        l, t, r, b = rect
        w, h = r - l, b - t
        # Two end hypotheses are deliberately kept unordered in 3D.
        obj = crop(mask, rect)
        band = obj[round(0.18 * h) : round(0.84 * h)]
        y, x = np.nonzero(band)
        left, right = np.quantile(x, [0.015, 0.985]) if x.size else (0, w)
        bb = [
            rect,
            centered(rect, l + 0.5 * w, t + 0.36 * h, 0.86, 0.48),
            centered(rect, l + 0.50 * w, t + 0.73 * h, 0.80, 0.47),
            centered(rect, l + left + 0.19 * w, t + 0.51 * h, 0.44, 0.88),
            centered(rect, l + right - 0.19 * w, t + 0.51 * h, 0.44, 0.88),
        ]
        return [(box, evidence(im, mask, box)) for box in bb]

    def detail(self, im, mask, rect, wheel=None):
        x, y, u, v = rect
        if wheel is None:
            gray = cv2.cvtColor(crop(im, rect), cv2.COLOR_RGB2GRAY)
            a = self.loc.candidates(gray, "wheel")
            wheel = a[a[:, 0].argmax()]
        b = centered(rect, x + (u - x) * wheel[1], y + (v - y) * wheel[2], 0.37, 0.42)
        qw = min(1.0, max(0.0, float(wheel[0] - 0.8) / 1.45)) * evidence(im, mask, b)
        try:
            info = self.inverse.infer(mask)
            best = info["candidates"][0]
            point = max(
                best["mirrors"], key=lambda z: z["visibility_score"] - z["dispersion"]
            )
            mx, my = point["xy"]
            box = centered(rect, mx, my, 0.30, 0.38)
            qm = float(
                best["relative_weight"]
                * point["visibility_score"]
                * max(0.0, 1.0 - 3 * point["dispersion"])
                * evidence(im, mask, box)
            )
        except ValueError:
            info = None
            box = centered(rect, x, y, 0.3, 0.38)
            qm = 0.0
        return [(b, qw), (box, qm)], info


def select_scales(role, quality, short, policy, mode):
    if mode.startswith("s"):
        return [int(mode[1:])]
    cfg = policy["roles"][role]
    if mode != "ungated" and quality < cfg["minimum"]:
        return []
    # Use available pixels and evidence strength to cap the effective spatial resolution.
    limit = (
        18 if short >= 104 and quality >= cfg["strong"] else 12 if short >= 60 else 6
    )
    choices = [s for s in cfg["accepted"] if s <= limit]
    s = max(choices) if choices else min(limit, min(cfg["accepted"]))
    return [6, s] if s > 6 and role in ("body", "left_end", "right_end") else [s]


def flatten(g, z):
    # Symmetric end hypotheses share a decision weight.
    return np.concatenate(
        (np.asarray(g), z[0], z[1], z[2], 0.5 * (z[3] + z[4]), z[5], z[6])
    )
