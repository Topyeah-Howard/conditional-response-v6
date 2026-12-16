"""Registered lateral-view measurements. The scorer alone knows the cause of a drift."""

from dataclasses import dataclass

import cv2
import numpy as np

from attention import Reading, projection
from model import softmax
from response import GRID

cv2.setNumThreads(1)
N, H, W = 9, 10, 29
V = 0.82
TIMES = np.array([0.0, 0.18, 0.45, 0.63, 0.92, 1.16])


def measure(r):
    """V17's RGB consistency estimator for a batch of independent registered crops."""
    if not r.valid.all():
        raise ValueError("Incomplete scan")
    _, c, y = projection(r, np.arange(len(r.valid)))
    costs = np.abs(c - y[:, :, None, :]).mean((1, 3))
    return softmax(-100 * costs) @ GRID


@dataclass
class Scene:
    seed: int

    def __post_init__(self):
        rng = np.random.default_rng(self.seed)
        self.base = rng.uniform(5, 9, N)
        self.order = rng.permutation(np.arange(1, N))
        self.a = self.order[:3]
        self.b = self.order[3:6]
        self.shift = rng.choice([-1, 1]) * rng.uniform(1.8, 3.25)
        self.tex = np.stack(
            [
                cv2.GaussianBlur(
                    rng.normal(0, 1, (H, W + 40, 3)).astype("f"), (5, 5), 0.76
                )
                for _ in range(N)
            ]
        )
        self.tex = np.clip(128 + self.tex * 110, 0, 255)

    def scan(self, depth, stamp, drift=None, reverse=False):
        # Forward displacement v * depth + drift. Reversing the camera flips only v.
        drift = np.zeros(N) if drift is None else drift
        signed = (-V if reverse else V) * depth + drift
        rng = np.random.default_rng([self.seed, 500 + stamp, int(reverse)])
        x, y = np.meshgrid(np.arange(W, dtype="f") + 20, np.arange(N * H, dtype="f"))
        frames = []
        for t in TIMES:
            coords = x + np.repeat(signed * t, H).astype("f")[:, None]
            rgb = cv2.remap(
                self.tex.reshape(N * H, W + 40, 3), coords, y, cv2.INTER_LINEAR
            )
            rgb = np.clip(rgb + rng.normal(0, 4, rgb.shape), 0, 255).astype("uint8")
            # V17 assumes positive projected motion. Mirror the sensor axis for a reverse pass.
            if reverse:
                rgb = rgb[:, ::-1].copy()
            frames.append(rgb.reshape(N, H, W, 3))
        return Reading(
            str(self.seed),
            float(stamp),
            TIMES.copy(),
            V,
            np.stack(frames, axis=1),
            np.ones(N, bool),
        )

    def history(self, length=16):
        """Earlier episodes of simultaneous motion. No semantic or cause labels."""
        rng = np.random.default_rng([self.seed, 414])
        rows = []
        for j in range(length):
            d = rng.uniform(-2.7, 2.7, N)
            d[self.a] = d[0]
            d[self.b] = d[self.b[0]]
            d += rng.normal(0, 0.12, N)
            rows.append(measure(self.scan(self.base + d, -100 + j)))
        return np.stack(rows)

    def event(self, case, stamp, reverse=False):
        # Several causes are intentionally observationally equivalent in forward scans.
        d = self.base.copy()
        bias = np.zeros(N)
        if case == "joint":
            d[np.r_[0, self.a]] += self.shift
        elif case == "local_fault":
            d[self.b] += self.shift
            bias[0] = V * self.shift
        elif case == "independent":
            d[np.r_[0, self.b]] += self.shift
        elif case == "shared_fault":
            bias[np.r_[0, self.a]] = V * self.shift
        else:
            raise ValueError(case)
        return self.scan(d, stamp, bias, reverse)
