"""Relational attention fitted to measured motion responses with a masked central feature."""

import numpy as np

from model import reverse_softmax, softmax


def describe(history):
    # Scale-free summaries of previous co-variation. Input [batch, time, 9].
    if history.shape[1] == 0:
        return np.zeros((len(history), 8, 4))
    d = history - history.mean(axis=1, keepdims=True)
    a = d[:, :, :1]
    b = d[:, :, 1:]
    cross = (a * b).mean(1)
    energy = np.sqrt((a * a).mean(1) * (b * b).mean(1) + 0.002)
    return np.stack(
        [
            cross / energy,
            np.mean(np.abs(a - b), 1) / 2,
            np.mean((a - b) ** 2, 1) / 6,
            np.ones_like(cross),
        ],
        axis=-1,
    ).astype("d")


def attend(w, z):
    h = np.tanh(z @ w[0])
    p = softmax(h @ w[1])

    def grad(g):
        q = reverse_softmax(p, g)
        right = h.reshape(-1, h.shape[-1]).T @ q.ravel()
        left = z.reshape(-1, z.shape[-1]).T @ (
            q[..., None] * w[1] * (1 - h * h)
        ).reshape(-1, len(w[1]))
        return [left, right]

    return p, grad


def objective(w, z, others, actual):
    p, grad = attend(w, z)
    diff = (p * others).sum(1) - actual
    return np.mean(diff * diff), grad(2 * diff[:, None] * others / len(diff))


def fit(histories, seed=4, checkpoints=None):
    rng = np.random.default_rng(seed)
    weights = [rng.normal(0, 0.22, (4, 8)), rng.normal(0, 0.22, 8)]
    curve = []
    h = np.array(histories, dtype="d")
    for step in range(800):
        if checkpoints is not None and step in (0, 4, 32):
            checkpoints[step] = [a.copy() for a in weights]
        batch = h[rng.integers(0, len(h), 64)]
        length = int(rng.choice([2, 4, 8, 16]))
        order = rng.permutation(h.shape[1])
        evidence = batch[:, order[:length]]
        probe = batch[:, order[length : length + 2]]
        delta = probe[:, 1] - probe[:, 0]
        loss, grads = objective(weights, describe(evidence), delta[:, 1:], delta[:, 0])
        for w, g in zip(weights, grads):
            w -= 0.07 * g
        curve.append(loss)
    return weights, np.array(curve)
