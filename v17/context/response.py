"""Inference uses observed colours, motion and timestamps only."""

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter1d
from scipy.signal import find_peaks

GRID = np.arange(1, 14, dtype="f")
D = len(GRID)
T = 5
cv2.setNumThreads(1)


def tokens(rgb, times, v, masks=None):
    if (
        rgb.ndim != 4
        or rgb.shape[0] != T
        or rgb.shape[-1] != 3
        or rgb.dtype != np.uint8
    ):
        raise ValueError("Expected five uint8 RGB observations")
    t = np.asarray(times)
    v = np.asarray(v)
    if (
        t.shape != (T + 1,)
        or v.shape != (2,)
        or not np.isfinite(np.r_[t, v]).all()
        or (np.diff(t[:-1]) <= 0).any()
    ):
        raise ValueError("Invalid times or motion")
    _, h, w, _ = rgb.shape
    if masks is None:
        masks = np.ones((T, h, w), bool)
    if masks.shape != (T, h, w) or masks.dtype != bool:
        raise ValueError("Invalid sensor mask")
    rgb = np.where(masks[..., None], rgb, 0)
    y, x = np.indices((h, w), dtype="f")
    dt = t[-1] - t[:-1]

    # Stack hypotheses vertically for one warp per frame.
    def warp(im, lag, mask):
        u = (x + GRID[:, None, None] * np.float32(v[0] * lag)).reshape(-1, w)
        z = (y + GRID[:, None, None] * np.float32(v[1] * lag)).reshape(-1, w)
        ok = (u >= 0) & (z >= 0) & (u <= w - 1) & (z <= h - 1)
        a = cv2.remap(
            im.astype("f") / 255,
            u,
            z,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        if not mask.all():
            footprint = cv2.remap(mask.astype("f"), u, z, cv2.INTER_LINEAR)
            ok &= footprint == 1.0
        return a, ok.astype("f")

    views = [warp(frame, lag, m) for frame, lag, m in zip(rgb, dt, masks)]
    features = []

    def blur(a):
        # Filter independently in each candidate plane.
        return (
            cv2.blur(a.reshape(D, h, w).transpose(1, 2, 0), (3, 3))
            .transpose(2, 0, 1)
            .reshape(-1, w)
        )

    for i, (a, valid) in enumerate(views):
        cost = np.zeros_like(valid)
        count = np.zeros_like(valid)
        for b, prev in views[:i]:
            ok = prev * valid
            cost += np.abs(a - b).mean(2) * ok
            count += ok
        raw = cost / np.maximum(count, 1)
        smooth = blur(cost) / np.maximum(blur(count), 0.01)
        parts = [raw * 6, smooth * 6, count / 4, valid]
        extra = np.broadcast_to(
            np.array([dt[i], dt[i] * v[0], dt[i] * v[1], i / 4], dtype="f"), (h * w, 4)
        )
        features.append(np.column_stack([f.reshape(D, -1).T for f in parts] + [extra]))
    # No-support candidates receive a colour computed only from measured inputs.
    count = sum(m for _, m in views)
    colours = sum(a * m[:, :, None] for a, m in views) / np.maximum(
        count[:, :, None], 1
    )
    missing = (count == 0).reshape(D, h, w)
    valid_counts = np.sum(masks, axis=0)
    temporal = rgb.sum(0).astype("f") / 255 / np.maximum(valid_counts[:, :, None], 1)
    # A totally unobserved location falls back to the observed scene mean for display.
    temporal[valid_counts == 0] = rgb.sum((0, 1, 2)) / max(1, masks.sum()) / 255
    colours = colours.reshape(D, h, w, 3)
    counts = count.reshape(D, h, w)
    rows, cols = np.indices((h, w))
    fallback = colours[counts.argmax(0), rows, cols]
    none = missing.all(0)
    fallback[none] = temporal[none]
    colours[missing] = np.broadcast_to(fallback, colours.shape)[missing]
    return np.stack(features, axis=1), colours.reshape(D, -1, 3).transpose(
        1, 0, 2
    ).copy()


def analytic(x):
    n = x[:, :, 2 * D : 3 * D]
    cost = (x[:, :, D : 2 * D] * n).sum(1) / np.maximum(n.sum(1), 0.001)
    cost += np.where(n.sum(1) < 0.2, 5.0, 0.0)
    return -cost


def partition(d):
    # Use only predicted response, never the number of objects.
    depth = cv2.medianBlur(d.astype("f"), 5)
    hist, edges = np.histogram(depth, bins=52, range=(0.5, 13.5))
    dens = gaussian_filter1d(hist.astype(float), 1.6)
    p = find_peaks(np.r_[0, dens, 0], distance=7, prominence=d.size * 0.0035)[0] - 1
    centers = edges[p] + 0.125 if len(p) else np.array([np.median(depth)])
    labels = np.abs(depth[..., None] - centers).argmin(2).astype("uint8")
    labels = cv2.medianBlur(labels, 5)
    parts = np.full(d.shape, -1, dtype="i")
    group = 0
    for i in range(len(centers)):
        n, c, stats, _ = cv2.connectedComponentsWithStats(
            (labels == i).astype("uint8"), connectivity=8
        )
        for j in range(1, n):
            if stats[j, 4] >= 0.018 * d.size:
                parts[c == j] = group
                group += 1
    if group == 0:
        return np.zeros_like(parts)
    idx = distance_transform_edt(parts < 0, return_distances=False, return_indices=True)
    return parts[tuple(idx)]
