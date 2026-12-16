"""Attention before plasticity. Registered, independent regions with lateral camera motion."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from model import forward, load, softmax
from response import GRID, tokens


@dataclass(frozen=True)
class Reading:
    scene: str
    stamp: float
    times: np.ndarray
    velocity: float
    frames: np.ndarray  # (N,6,H,W,3), positive horizontal camera motion
    valid: np.ndarray  # Whole-region sensor availability across all six exposures


def validate(r, scene, n):
    if not isinstance(r, Reading):
        raise TypeError("A sensor Reading is required")
    if r.scene != scene:
        raise ValueError("Unregistered scene")
    if (
        r.frames.ndim != 5
        or r.frames.shape[:2] != (n, 6)
        or r.frames.shape[-1] != 3
        or r.frames.dtype != np.uint8
        or r.valid.shape != (n,)
        or r.valid.dtype != bool
    ):
        raise ValueError("Bad sensor format")
    if (
        r.times.shape != (6,)
        or not np.all(np.diff(r.times) > 0)
        or not np.isfinite(np.r_[r.times, r.velocity, r.stamp]).all()
        or r.velocity <= 0
    ):
        raise ValueError("Bad exposure times or motion")
    if r.frames.shape[2] < 8 or r.frames.shape[3] < 13 + 13 * r.velocity * (
        r.times[-1] - r.times[0]
    ):
        raise ValueError("Insufficient margin for the response grid")


def projection(r, ids):
    """Evaluate only the attended patches. No vertical motion. Crop away tile seams."""
    n = len(ids)
    a = r.frames[ids]
    _, _, h, w, _ = a.shape
    frames = a[:, :5].transpose(1, 0, 2, 3, 4).reshape(5, n * h, w, 3)
    x, c = tokens(frames, r.times, np.array([r.velocity, 0.0]))
    x = x.reshape(n, h, w, 5, -1)[:, 2:-2, 2:12].reshape(n, -1, 5, x.shape[-1])
    c = c.reshape(n, h, w, len(GRID), 3)[:, 2:-2, 2:12].reshape(n, -1, len(GRID), 3)
    y = a[:, 5, 2:-2, 2:12].reshape(n, -1, 3).astype("f") / 255
    return x, c, y


def preview(r, ids, d):
    # Compare six target samples with two earlier exposures at the active response.
    ys = np.array([2, 2, 4, 5, 6, 7])
    xs = np.array([2, 9, 6, 10, 4, 8])
    target = r.frames[ids[:, None], 5, ys, xs].astype("f")
    score = np.zeros(len(ids))
    for i in (0, 2):
        u = xs + d[:, None] * r.velocity * (r.times[-1] - r.times[i])
        k = np.floor(u).astype(int)
        frac = (u - k)[..., None]
        a = r.frames[ids[:, None], i, ys, k]
        b = r.frames[ids[:, None], i, ys, k + 1]
        score += np.abs(target - (a * (1 - frac) + b * frac)).mean((1, 2)) / 2
    return score


class Memory:
    def __init__(self, scene, n=24, backbone=None):
        self.scene = scene
        self.n = n
        self.backbone = (
            load(Path(__file__).parent / "weights/decoder71.npz")
            if backbone is None
            else backbone
        )
        for w in self.backbone:
            w.flags.writeable = False
        self.bias = np.zeros((n, len(GRID)), "f")
        self.strength = np.zeros(n, "i")
        self.pending = np.zeros_like(self.bias)
        self.votes = np.zeros(n, np.int32)
        self.last = np.full(n, -np.inf)
        self.generation = np.zeros(n, "i")
        self.fields = ("bias", "strength", "pending", "votes", "last", "generation")

    def digest(self, i=None):
        a = hashlib.sha256()
        for key in self.fields:
            v = getattr(self, key)
            a.update((v if i is None else v[i]).tobytes())
        return a.hexdigest()

    def save(self, path):
        np.savez_compressed(
            path, scene=self.scene, **{k: getattr(self, k) for k in self.fields}
        )

    @classmethod
    def restore(cls, path):
        with np.load(path, allow_pickle=False) as f:
            m = cls(str(f["scene"]), len(f["bias"]))
            for k in m.fields:
                setattr(m, k, f[k])
        return m

    def recall(self):
        # The response of a registered region without current visual input.
        return np.where(self.strength > 0, softmax(self.bias) @ GRID, np.nan)

    def expect(self, frames, times, velocity, scene, *, guard=True):
        # Five observed source frames, one specified future time, no target RGB.
        if frames.shape[:2] != (self.n, 5):
            raise ValueError("Need five source frames")
        padded = np.concatenate([frames, np.zeros_like(frames[:, :1])], axis=1)
        r = Reading(scene, 0, times, velocity, padded, np.ones(self.n, bool))
        validate(r, self.scene, self.n)
        x, c, _ = projection(r, np.arange(self.n))
        z = forward(x.reshape(-1, *x.shape[2:]), self.backbone)[0].reshape(
            self.n, x.shape[1], -1
        )

        def render(logits):
            p = softmax(logits)
            return (p[..., None] * c).sum(2) * 255

        bias = self.bias
        if guard:
            # Read-only conflict check. It never edits the remembered response.
            estimate = np.median(softmax(z) @ GRID, axis=1)
            agree = np.abs(estimate - self.recall()) < 0.9
            bias = bias * agree[:, None]
        return render(z + bias[:, None, :]), render(z)

    def observe(
        self, r, budget, *, focus=None, mode="priority", confirm=2, min_gap=0.0
    ):
        validate(r, self.scene, self.n)
        if not isinstance(budget, (int, np.integer)) or not 0 <= budget <= self.n:
            raise ValueError("Invalid budget")
        if not isinstance(confirm, int) or confirm < 1:
            raise ValueError("Invalid confirmation count")
        if mode not in ("priority", "round"):
            raise ValueError("Unknown schedule")
        if focus is None:
            focus = np.ones(self.n, bool)
        if focus.shape != (self.n,) or focus.dtype != bool:
            raise ValueError("Invalid attention mask")
        if not np.isfinite(min_gap) or min_gap < 0:
            raise ValueError("Invalid revisit interval")
        ready = (self.votes == 0) | ((r.stamp - self.last) >= min_gap)
        seen = np.flatnonzero(r.valid & focus & ready & (self.last.max() < r.stamp))
        score = np.full(self.n, np.nan)
        outcome = np.full(self.n, "unattended", dtype="<U16")
        outcome[~r.valid] = "missing"
        attended = np.zeros(self.n, bool)
        if budget and len(seen):
            d = self.recall()[seen]
            gap = np.minimum(12, r.stamp - self.last[seen])
            if mode == "priority":
                raw = preview(r, seen, np.nan_to_num(d, nan=7))
                score[seen] = (
                    raw + 8 * (self.votes[seen] > 0) + 1.2 * gap + 50 * np.isnan(d)
                )
            else:
                score[seen] = gap
            ids = seen[np.argsort(-score[seen], kind="stable")[:budget]]
            attended[ids] = True
            _, c, y = projection(r, ids)
            # For a one-hot region input, the learned readout is a row of 13 logits.
            # Mirror descent on expected photometric error from measured rays.
            cost = np.abs(c - y[:, :, None, :]).mean((1, 3))
            evidence = -100 * cost
            evidence -= evidence.max(1, keepdims=True)
            for i, b in zip(ids, evidence):
                self.last[i] = r.stamp
                outcome[i] = self._review(i, b, confirm)
        return dict(look=attended, score=score, event=outcome)

    def _review(self, i, b, confirm):
        def centre(z):
            return float(softmax(z) @ GRID)

        if np.ptp(b) < 2.0:
            return "inconclusive"
        old = self.bias[i]
        if not self.strength[i]:
            self.bias[i] = b
            self.strength[i] = 1
            return "acquired"
        if abs(centre(old) - centre(b)) < 0.85:
            self.pending[i] = 0
            self.votes[i] = 0
            if self.strength[i] < 2:
                self.bias[i] = (old + b) / 2
                self.strength[i] = 2
                return "confirmed"
            return "stable"
        n = self.votes[i]
        if n and abs(centre(self.pending[i]) - centre(b)) < 0.85:
            b = (self.pending[i] * n + b) / (n + 1)
            n += 1
        else:
            n = 1
        if n < confirm:
            self.pending[i] = b
            self.votes[i] = n
            return "pending"
        event = "revised" if self.strength[i] == 1 else "superseded"
        self.bias[i] = b
        self.strength[i] = 1 if confirm == 1 else 2
        self.generation[i] += 1
        self.pending[i] = 0
        self.votes[i] = 0
        return event
