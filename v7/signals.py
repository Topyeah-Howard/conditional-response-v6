"""Conditional image and geometric signals. All functions take measurements without labels."""

import numpy as np
import cv2
from functools import lru_cache
from features import features, frame
from vehicle import outline, detailed, posterior
from inverse import Inverse, project, response, iou

SCALES = (4, 6, 8, 12, 16, 24, 32)


def regions(rgb, mask):
    x, y, w, h = cv2.boundingRect(mask)
    if min(w, h) < 4:
        raise ValueError("NO_REGION")
    # Slightly expand the mask box so a missed roof or wheel can still contribute.
    dx, dy = max(1, int(w * 0.06)), max(1, int(h * 0.06))
    roi = rgb[max(0, y - dy) : y + h + dy, max(0, x - dx) : x + w + dx]
    return roi, rgb


@lru_cache(maxsize=None)
def hog(s):
    return cv2.HOGDescriptor((8 * s, 8 * s), (16, 16), (8, 8), (8, 8), 9)


def unit(a):
    return a / (np.linalg.norm(a) + 1e-6)


def visual(crops, s):
    """Sample local gradient responses on an S by S grid at two fields of view."""
    parts = []
    for img in crops:
        a = cv2.resize(img, (8 * s, 8 * s), interpolation=cv2.INTER_AREA)
        # Pool horizontal reflections to avoid encoding absolute left vs right.
        left = hog(s).compute(a).ravel()
        right = hog(s).compute(cv2.flip(a, 1)).ravel()
        v = left + right
        # Pool adjacent gradient correlations by height. Preserve repeated
        # local structures even when a shift changes their absolute position.
        blocks = np.vstack([left, right]).reshape(2 * (s - 1), s - 1, 36)
        cuts = [blocks, blocks[:, : max(1, (s - 1) // 2)], blocks[:, (s - 1) // 2 :]]
        for band in cuts:
            x = band.reshape(-1, 36)
            gram = x.T @ x / len(x)
            parts.append(0.84 * unit(np.sqrt(gram + 1.0e-6).ravel()))
        parts.append(unit(v))
        gray = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype("f") / 255
        # Contrast across windows, roof, waist, wheels and two ends.
        gy = cv2.Sobel(gray, -1, 0, 1)
        gx = cv2.Sobel(gray, -1, 1, 0)
        channels = [gray, np.abs(gx), np.abs(gy), np.abs(gx + gy) + np.abs(gx - gy)]
        cells = cv2.resize(np.stack(channels, -1), (s, s), interpolation=cv2.INTER_AREA)
        cells = (cells + cells[:, ::-1]) * 0.5
        cells -= cells.mean((0, 1))
        parts.append(0.38 * unit(cells.ravel()))
    return np.concatenate(parts)


def geo(inv, mask_features, return_views=False):
    """Bounded multi-hypothesis inverse with a fixed geometric resolution independent of S."""
    x, m, valid = mask_features
    modes = posterior(x, inv.roots, inv.rules, inv.moments).astype(float)
    guesses = []
    for k, z in enumerate(modes):
        mass = z[0]
        if mass < 1e-5:
            continue
        p = z[1:] / mass
        p[6] = (1 if k & 2 else -1) * (180 - p[6] if k & 1 else p[6])
        guesses.append((mass, k, p))
    ranked = []
    for mass, k, p in sorted(guesses, reverse=True):
        # A discarded mode's score cannot exceed its prior mass.
        if len(ranked) >= 2 and mass < 0.5 * max(t[0] for t in ranked):
            break
        pred = project(p)
        fit = iou(pred, m, valid)
        ranked.append((mass * np.exp(10 * (fit - 1)), k, p, fit, pred))
    if not ranked:
        raise ValueError("NO_PROJECTION")
    ranked.sort(key=lambda t: -t[0])
    weights = np.array([r[0] for r in ranked])
    weights /= weights.sum()
    z = np.array([r[2] for r in ranked])
    mu = weights @ z
    p = ranked[0][2]
    perts = [response(p, delta=a, n=16) for a in (-10, 0, 10)]
    vals = np.r_[
        p[:6],
        mu[:6],
        np.sqrt(weights @ ((z[:, :6] - mu[:6]) ** 2)),
        np.abs(np.cos(np.deg2rad(p[6]))),
        p[7:],
        ranked[0][3],
        weights[0],
        perts[1],
        (perts[2] - perts[0]) / 20,
    ]
    info = dict(
        n=len(ranked),
        fit=ranked[0][3],
        mode=ranked[0][1],
        params=p.tolist(),
        geometry="PRIOR_CONDITIONAL" if ranked[0][3] >= 0.70 else "UNRESOLVED",
    )
    if return_views:
        info["candidates"] = [
            dict(
                mode=k, parameters=a.tolist(), visible_iou=sim, relative_weight=float(w)
            )
            for w, (_, k, a, sim, _) in zip(weights, ranked)
        ]
        info["views"] = [m, ranked[0][-1], project(p, -35), project(p, 35)]
    return vals.astype("f"), info
