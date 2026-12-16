"""Continuous, periodic response of each side mirror to viewing conditions."""

from pathlib import Path
import numpy as np


def basis(p, side):
    L, W, a, e, q = p[0], p[1], p[6], p[7], p[8]
    phase = np.deg2rad(a * side) * np.arange(1, 13)
    angles = np.r_[1, np.cos(phase), np.sin(phase)]
    context = np.array([1, (L - 3), W - 0.8, np.deg2rad(e) * 3, 1 / max(q, 0.6) - 0.45])
    return np.outer(angles, context).ravel()
