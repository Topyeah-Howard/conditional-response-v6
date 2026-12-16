"""Condition responses at low resolution and sparse fine probes."""

import numpy as np, cv2
from numba import njit
from segment import features, forward, blur, resize, ROOT

N = 224
T = 14
GRID = N // T


def load(name):
    with np.load(ROOT / name) as d:
        return dict(d)


def scene_signature(im):
    # Estimate the domain from observed colour repetition and local gradients.
    a = im.astype("int16")
    diff = np.abs(a[1:, 1:] - a[:-1, :-1]).max(-1)
    small = cv2.resize(im, (96, 96), interpolation=cv2.INTER_AREA)
    z = small.reshape(-1, 3).astype("int32") @ np.array([1, 256, 65536], np.int32)
    counts = np.bincount(np.unique(z, return_inverse=True)[1])
    return np.array(
        [np.mean(diff <= t) for t in [0, 2, 6, 12, 35, 80]]
        + [
            len(counts) / z.size,
            counts.max() / z.size,
            counts[counts > 30].sum() / z.size,
        ],
        np.float32,
    )


def sense(rgb):
    im = resize(rgb, N)
    x, _ = features(rgb)
    a = im.astype("float32")
    hi = cv2.absdiff(a, blur(a, 3)).max(2)
    d = np.abs(a[1:, 1:] - a[:-1, :-1]).max(-1)
    channels = []
    for e in [
        hi,
        d,
        (hi < 0.4).astype("f"),
        (d < 1.0).astype("f"),
        (d > 12).astype("f"),
    ]:
        m = resize(e, 48)
        channels.extend([m, blur(m, 3), blur(m, 9)])
    return (
        im,
        x,
        np.column_stack([x, np.stack(channels, 2).reshape(len(x), -1)]),
        scene_signature(im),
    )


@njit(cache=True)
def probes(im, p, idx, domain):
    # Evaluate relative colour, directional contrast and support at five baselines.
    out = np.empty((len(idx), 39), np.float32)
    for j in range(len(idx)):
        y = idx[j] // N
        x = idx[j] % N
        out[j, 0] = p[y, x]
        out[j, 1] = abs(x - 111.5) / 112
        out[j, 2] = abs(y - 111.5) / 112
        out[j, 3] = domain
        k = 4
        for r in (1, 3, 7, 16, 36):
            lo = 1000.0
            hi = 0.0
            avg = 0.0
            f = b = 0.0
            sp = 0.0
            close = 0.0
            for dy, dx in (
                (1, 0),
                (-1, 0),
                (0, 1),
                (0, -1),
                (1, 1),
                (-1, -1),
                (1, -1),
                (-1, 1),
            ):
                u = min(N - 1, max(0, y + dy * r))
                v = min(N - 1, max(0, x + dx * r))
                diff = 0.0
                for c in range(3):
                    diff += abs(float(im[y, x, c]) - float(im[u, v, c]))
                lo = min(lo, diff)
                hi = max(hi, diff)
                avg += diff
                q = p[u, v]
                sp += q
                weight = 1.0 / (1.0 + diff * diff / 625.0)
                f += q * weight
                b += weight
                close += int(diff < 3)
            out[j, k] = lo
            out[j, k + 1] = hi
            out[j, k + 2] = avg * 0.125
            out[j, k + 3] = f / b
            out[j, k + 4] = b
            out[j, k + 5] = sp * 0.125
            out[j, k + 6] = close
            k += 7
    return out


def coarse(ob, weights):
    im, x, xx, sig = ob
    rendered, vehicle, mixed, gate = weights
    dom = float(1 / (1 + np.exp(-np.clip(sig @ gate["w"] + gate["b"], -20, 20))))
    if dom > 0.5:
        a = forward(xx, rendered)
        b = a
        c = a
    else:
        a = forward(x, vehicle)
        b = forward(x, mixed)
        c = a * 0.35 + b * 0.65
    p = cv2.resize(c.reshape(48, 48), (N, N))
    conflict = cv2.resize(
        np.abs(a - b).reshape(48, 48), (GRID, GRID), interpolation=cv2.INTER_AREA
    )
    return im, p, conflict, dom


def weights():
    return tuple(
        load(f)
        for f in ("render.npz", "vehicle400_0.npz", "mixed800_0.npz", "gate.npz")
    )
