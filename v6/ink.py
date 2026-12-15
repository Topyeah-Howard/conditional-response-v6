"""Continuous response of line mass to directional sinusoidal probes."""

import numpy as np
from functools import lru_cache
from pathlib import Path

# tag, number of directions, number of frequencies
LEVELS = [("2B", 2, 1), ("8B", 4, 2), ("32B", 8, 4), ("128B", 16, 8)]


@lru_cache(maxsize=None)
def probes(d, f):
    angles = np.arange(d) * np.pi / d
    return (
        np.array([np.cos(angles), np.sin(angles)])[:, :, None]
        * np.arange(1, f + 1)[None, None, :]
    ).reshape(2, -1)


def segments(drawing):
    pairs = [np.array(s, dtype=float).T for s in drawing if len(s[0]) > 1]
    if not pairs:
        return None
    start = np.vstack([v[:-1] for v in pairs])
    end = np.vstack([v[1:] for v in pairs])
    lengths = np.hypot(*(end - start).T)
    if not lengths.sum():
        return None
    high = np.maximum(start.max(0), end.max(0))
    low = np.minimum(start.min(0), end.min(0))
    extent = high - low
    scale = max(extent)
    return (
        (start + end - (high + low)) / (2 * scale),
        (end - start) / scale,
        lengths / lengths.sum(),
        extent / scale,
    )


def response(seg, q):
    m, v, w, _ = seg
    phase = 2 * np.pi * (m @ q)
    weight = np.sinc(v @ q) * w[:, None]
    return np.stack(
        [(weight * np.cos(phase)).sum(0), (weight * np.sin(phase)).sum(0)], axis=-1
    )


def quant(r):
    return np.clip(np.rint(7 * r) + 7, 0, 14).astype("uint8")


def code(seg, d, f):
    if seg is None:
        return None
    z = quant(response(seg, probes(d, f)))
    return (16 * z[:, 0] + z[:, 1]).astype("uint8")


def unpack(packed):
    return np.stack([packed >> 4, packed & 15], axis=-1).reshape(*packed.shape[:-1], -1)


def index_model(model, path):
    # Store only split rules and class histograms; no example vectors.
    roots = []
    branches = []
    probs = []
    offset = 0
    count = 0
    for tree in model.estimators_:
        z = tree.tree_
        roots.append(offset)
        leaf = z.children_left < 0
        ix = np.full(len(leaf), -1)
        ix[leaf] = np.arange(leaf.sum()) + count
        branches.append(
            np.c_[
                z.feature,
                np.floor(z.threshold),
                z.children_left + offset,
                z.children_right + offset,
                ix,
            ].astype("int32")
        )
        p = z.value[leaf, 0]
        probs.append((p / p.sum(1, keepdims=True)).astype("float32"))
        offset += len(leaf)
        count += leaf.sum()
    np.savez_compressed(
        path,
        roots=roots,
        rules=np.vstack(branches),
        prob=np.vstack(probs),
        depth=model.max_depth,
    )


class Index:
    def __init__(self, path=Path(__file__).with_name("index_8B.npz")):
        with np.load(path) as d:
            self.roots = d["roots"]
            self.rules = d["rules"]
            self.prob = d["prob"]
            self.depth = int(d["depth"])

    def search(self, packed):
        x = unpack(packed)
        n = self.roots.copy()
        for _ in range(self.depth):
            a, b, left, right, ids = self.rules[n].T
            n = np.where(ids >= 0, n, np.where(x[a] <= b, left, right))
        idx = self.rules[n, 4]
        assert (idx >= 0).all()
        return self.prob[idx].mean(0, dtype="float64")
