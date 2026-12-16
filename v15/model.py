"""A small causal decoder with NumPy forward and reverse mode derivatives."""

import numpy as np

from response import GRID, D


def softmax(a):
    z = np.exp(a - a.max(-1, keepdims=True))
    return z / z.sum(-1, keepdims=True)


def reverse_softmax(p, g):
    return p * (g - (p * g).sum(-1, keepdims=True))


def norm(x):
    r = 1 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-5)
    y = x * r
    return y, lambda g: r * (g - y * (g * y).mean(-1, keepdims=True))


def linear(x, w):
    def back(g):
        return g @ w.T, x.reshape(-1, w.shape[0]).T @ g.reshape(-1, w.shape[1])

    return x @ w, back


def attention(qkv):
    q, k, v = np.split(qkv, 3, axis=-1)
    scale = q.shape[-1] ** (-0.5)
    a = (q @ k.swapaxes(1, 2)) * scale
    a[:, np.triu_indices(a.shape[1], 1)[0], np.triu_indices(a.shape[1], 1)[1]] = -1e6
    p = softmax(a)

    def back(g):
        gv = p.swapaxes(1, 2) @ g
        ga = reverse_softmax(p, g @ v.swapaxes(1, 2)) * scale
        return np.concatenate((ga @ k, ga.swapaxes(1, 2) @ q, gv), axis=-1)

    return p @ v, back


def block(x, w):
    a, na = norm(x)
    qkv, proj = linear(a, w[0])
    uniform = w[0].shape[1] == x.shape[-1]
    if uniform:
        # Replace dot-product attention with a fixed causal running mean.
        z = (
            np.cumsum(qkv, axis=1)
            / np.arange(1, qkv.shape[1] + 1, dtype=qkv.dtype)[None, :, None]
        )

        def att(g):
            scaled = g / np.arange(1, g.shape[1] + 1, dtype=g.dtype)[None, :, None]
            return np.cumsum(scaled[:, ::-1], axis=1)[:, ::-1]
    else:
        z, att = attention(qkv)
    y, out = linear(z, w[1])
    x = x + y
    b, nb = norm(x)
    h, l1 = linear(b, w[2])
    r = np.maximum(h, 0)
    f, l2 = linear(r, w[3])

    def back(g):
        u, d = l2(g)
        v, c = l1(u * (h > 0))
        g = g + nb(v)
        z, b = out(g)
        u, a = proj(att(z))
        return g + na(u), [a, b, c, d]

    return x + f, back


def init(kind="decoder", seed=71):
    rng = np.random.default_rng(seed)

    def weight(n, m, k=1.0):
        return (rng.standard_normal((n, m)) * k / np.sqrt(n)).astype("f")

    h = 32
    if kind not in ("decoder", "mean"):
        raise ValueError(kind)
    w = [weight(4 * D + 4, h)]
    for _ in range(2):
        w.extend(
            [
                weight(h, 3 * h, 0.8),
                weight(h, h, 0.5),
                weight(h, h * 2),
                weight(2 * h, h, 0.6),
            ]
        )
    if kind == "mean":
        for i in (1, 5):
            w[i] = w[i][:, 2 * h :].copy()
    return w + [weight(h, D, 0.3)]


def forward(x, w):
    h, start = linear(x, w[0])
    h, b1 = block(h, w[1:5])
    h, b2 = block(h, w[5:9])
    z, n = norm(h[:, -1])
    logits, read = linear(z, w[-1])

    def backward(g):
        dz, last = read(g)
        dh = np.zeros_like(h)
        dh[:, -1] = n(dz)
        dh, db = b2(dh)
        dh, da = b1(dh)
        _, first = start(dh)
        return [first] + da + db + [last]

    return logits, backward


def loss(x, c, target, w):
    logits, back = forward(x, w)
    weights = softmax(logits)
    error = (weights[:, :, None] * c).sum(1) - target
    # Smooth absolute photometric error. There is no depth or mask loss.
    a = np.sqrt(error**2 + 1.0e-5)
    g = (error / a)[:, None, :] * c / error.size
    return float(a.mean()), back(reverse_softmax(weights, g.sum(2)))


def decode(logits, c):
    p = softmax(logits)
    return (p[:, :, None] * c).sum(1), p @ GRID


def load(path):
    with np.load(path, allow_pickle=False) as f:
        return [f[f"arr_{i}"] for i in range(len(f.files))]
