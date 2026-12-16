"""Fit a separate linear response for each part and scale without reading evaluation pixels."""

import numpy as np
from fit import linear, folds, quality
from precision import SCALES, ROLES


def train():
    x = np.load("features10.npy", mmap_mode="r")
    data = np.load("quality10.npz")
    y = data["y"]
    q = data["q"]
    f = np.load("folds8.npz")
    assert np.array_equal(y, f["y"])
    z = np.zeros(x.shape[:3])
    weights = {}
    for j, name in enumerate(ROLES):
        for k, s in enumerate(SCALES):
            key = name + str(s)
            X = x[:, j, k].copy()
            # Both ends share a classifier trained on the per-image mean.
            if j in (3, 4):
                mean = (x[:, 3, k] + x[:, 4, k]) * 0.5
                for tr, va in folds(y):
                    _, w, b = fit_single(mean[tr], y[tr])
                    z[va, j, k] = X[va] @ w + b
                _, weights[key + "w"], weights[key + "b"] = fit_single(mean, y)
            else:
                z[:, j, k], weights[key + "w"], weights[key + "b"] = linear(X, y)
        print(
            name,
            "accuracy",
            ((z[:, j] > 0) == y[:, None]).mean(0),
            "quality",
            np.percentile(q[:, j], [10, 25, 50, 75]),
            "size",
            np.percentile(data["sizes"][:, j], [10, 50, 90]),
            flush=True,
        )
    np.savez_compressed("experts.npz", **weights)
    np.savez("folds10.npz", z=z, q=q, y=y, sizes=data["sizes"])


def fit_single(x, y):
    mean = x.mean(0)
    x = x - mean
    K = (x @ x.T).astype(float)
    lam = 0.3 * np.trace(K) / len(x)
    alpha = np.linalg.solve(K + np.eye(len(x)) * lam, 2 * (y - y.mean()))
    w = alpha.astype("f") @ x
    return None, w, float(2 * y.mean() - 1 - mean @ w)


if __name__ == "__main__":
    train()
