"""Synthetic camera translation over static, fronto-parallel textured cutouts."""

import cv2
import numpy as np

cv2.setNumThreads(1)
H, W, T = 48, 72, 5


def sequence(seed, mode="standard", extra=0):
    rng = np.random.default_rng(seed)
    # Motion in focal-scaled lateral camera units per second. Angular rate is zero.
    angle = rng.uniform(-0.45, 0.45) + rng.integers(2) * np.pi
    if mode == "vertical":
        angle += np.pi / 2
    v = rng.uniform(0.87, 1.20) * np.array([np.cos(angle), np.sin(angle)])
    times = np.r_[
        0.0, np.sort(rng.uniform(0.1, 0.9, T - 2)), 1.0, rng.uniform(1.07, 1.27)
    ]
    if mode == "far":
        times[-1] = 1.66
    if mode == "interpolate":
        times[-1] = 0.46
    n = 3 + int(rng.integers(2))
    depths = np.linspace(2, 11.8, n) + rng.uniform(-0.8, 0.8, n)
    if mode == "shift":
        depths = np.linspace(4.0, 9.7, n) + rng.uniform(-0.25, 0.25, n)
    if mode == "between":
        depths = 0.5 * (depths + np.linspace(4.0, 9.7, n))
    if mode == "coplanar":
        depths[-1] = depths[-2]
    if mode == "close":
        depths[-1] = depths[-2] + 0.65
    # Source texture extends beyond the frame so no black border reveals the motion.
    pad = 35
    shape = (H + 2 * pad, W + 2 * pad)
    planes = []
    for i, d in enumerate(depths):
        noise = rng.standard_normal((*shape, 3)).astype("f")
        tex = cv2.GaussianBlur(noise, (5, 5), 0.72) * 0.42
        tex += (
            cv2.resize(rng.standard_normal((9, 12, 3)).astype("f"), shape[::-1]) * 0.12
        )
        tex = np.clip(0.5 + tex, 0.01, 0.99)
        m = np.zeros(shape, np.uint8)
        if i == 0:
            m[:] = 1
        else:
            center = np.array([(22, 17), (54, 24), (35, 34)][i - 1]) + rng.integers(
                -7, 8, 2
            )
            if mode == "coplanar":
                center = np.array(
                    [(36, 38), (16, 15), (56, 15)][i - 1]
                    if n == 4
                    else [(16, 15), (56, 15)][i - 1]
                )
            c = tuple(center + pad)
            axes = tuple(rng.integers([10, 8], [18, 14]))
            if mode == "shape":
                a = np.arange(10) * np.pi / 5
                r = np.tile([1, 0.52], 5)[:, None]
                poly = np.column_stack((np.cos(a), np.sin(a))) * r * axes + c
                cv2.fillPoly(m, [np.rint(poly).astype("i")], 1)
            elif rng.random() < 0.5:
                cv2.ellipse(m, c, axes, float(rng.uniform(-35, 35)), 0, 360, 1, -1)
            else:
                poly = cv2.boxPoints(
                    (
                        tuple(map(float, c)),
                        tuple(float(1.8 * k) for k in axes),
                        rng.uniform(-30, 30),
                    )
                )
                cv2.fillConvexPoly(m, poly.astype("i"), 1)
        planes.append((tex, m, d))
    if extra:
        times = np.r_[times, times[-1] + np.cumsum(rng.uniform(0.16, 0.30, extra))]
        if np.max(np.abs(v)) * times.max() * depths.max() >= pad - 1:
            raise ValueError("Insufficient texture border")
    images = []
    labels = []
    for t in times:
        rgb = np.empty((H, W, 3), "f")
        mask = np.zeros((H, W), "i")
        for i, (tex, m, d) in enumerate(planes):
            M = np.eye(2, 3)
            M[:, 2] = pad + v * t * d
            xy = (W, H)
            hit = (
                cv2.warpAffine(m, M, xy, flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
                > 0
            )
            image = cv2.warpAffine(
                tex, M, xy, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
            )
            rgb[hit] = image[hit]
            mask[hit] = i
        images.append(np.rint(rgb * 255).astype("uint8"))
        labels.append(mask)
    return np.stack(images), times, v, np.stack(labels), depths


def unseen(labels, times, v, depths):
    y, x = np.indices((H, W), dtype="f")
    target = labels[-1]
    d = depths[target]
    hits = []
    for src, t in zip(labels[:-1], times[:-1]):
        u = x + v[0] * (times[-1] - t) * d
        w = y + v[1] * (times[-1] - t) * d
        seen = cv2.remap(
            src.astype("f"),
            u.astype("f"),
            w.astype("f"),
            cv2.INTER_NEAREST,
            borderValue=-1,
        )
        hits.append(seen == target)
    return ~np.stack(hits).any(0)
