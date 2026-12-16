"""Continuous, periodic response of each side mirror to viewing conditions."""

from pathlib import Path
import numpy as np


def basis(p, side):
    L, W, a, e, q = p[0], p[1], p[6], p[7], p[8]
    phase = np.deg2rad(a * side) * np.arange(1, 13)
    angles = np.r_[1, np.cos(phase), np.sin(phase)]
    context = np.array([1, (L - 3), W - 0.8, np.deg2rad(e) * 3, 1 / max(q, 0.6) - 0.45])
    return np.outer(angles, context).ravel()


class Mirrors:
    def __init__(self):
        self.w = dict(np.load(Path(__file__).with_name("mirror9.npz")))

    def at(self, p, side):
        x = basis(p, side)
        xy = np.clip(x @ self.w["position"], 0, 1)
        return np.array(
            [
                xy[0] if side > 0 else 1 - xy[0],
                xy[1],
                np.clip(x @ self.w["visible"], 0, 1),
            ]
        )

    def hypotheses(self, p, frame):
        x, y, w, h = frame
        out = []
        for side in [-1, 1]:
            a, b, v = self.at(p, side)
            out.append(
                dict(
                    side=side,
                    xy=[float(x + w * a), float(y + h * b)],
                    visibility_score=float(v),
                    source="projected_prior",
                )
            )
        return out
