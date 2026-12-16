"""Shared observation, consistency and scale-routing logic."""

from joint import Joint, profile, consistency, fuse
from precision import ROOT
from local import crop
import cv2, numpy as np


def wheel_nodes(model, im, rect):
    a = model.obs.locator.candidates(
        cv2.cvtColor(crop(im, rect), cv2.COLOR_RGB2GRAY), "wheel"
    )
    b = a[a[:, 0].argmax()]
    valid = abs(a[:, 1] - b[1]) > np.maximum(0.18, (a[:, 3] + b[3]) * 0.5)
    c = a[np.argmax(np.where(valid, a[:, 0] - 0.5 * abs(a[:, 2] - b[2]), -np.inf))]
    return np.stack([b, c])


def measure(model, im, mask, rect, nodes=None, relations=True):
    if min(cv2.boundingRect(mask)[2:]) < 8:
        return None
    if nodes is None:
        nodes = wheel_nodes(model, im, rect)
    x, y, w, h = cv2.boundingRect(mask)
    l, t, u, v = rect
    b = nodes.copy()
    b[:, 1:3] = (b[:, 1:3] * [u - l, v - t] + [l - x, t - y]) / [w, h]
    b[:, 3:5] *= np.array([(u - l) / w, (v - t) / h])
    obs = model.obs.measure(im, mask, b)
    shape = profile(mask, 36)
    base = np.concatenate([shape, obs["cues"]])
    if not relations:
        return dict(base=base)
    ref = model.predict(shape, None, obs["frame"], "outline")
    check = consistency(ref, obs)
    part = model.predict(shape, obs, obs["frame"], "relations")
    top = part["candidates"][0]
    mirrors = top["mirrors"]
    coords = [[(p["xy"][0] - x) / w, (p["xy"][1] - y) / h] for p in mirrors]
    # Forecasted mirror arrangement, scale relative to wheel separation and glazing.
    extra = [
        check["fit"],
        check["strength"],
        *check["deltas"],
        top["relative_weight"],
        *top["parameters"][:2],
        abs(coords[0][0] - coords[1][0]),
        abs(coords[0][1] - coords[1][1]),
    ]
    for m, (px, py) in zip(mirrors, coords):
        sz = m["size"] or [0.0, 0.0]
        extra.extend(
            [
                abs(px - obs["glass"][0]),
                py - obs["glass"][1],
                sz[0] / w,
                sz[1] / h,
                m["visibility_score"],
                m["dispersion"],
            ]
        )
    signal = np.concatenate([obs["relations"], extra])
    return dict(base=base, signal=signal, check=check, part=part, obs=obs)


def needs_detail(z, check):
    if check is None:
        return abs(z) < 1.0
    # Give contradictory measurements a larger review interval.
    limit = 0.85 + 0.8 * (1 - check["fit"]) * check["strength"]
    return abs(z) < limit


def assemble(scene, body, upper, lower, ends, detail=None):
    a = list(scene) + [body, upper, lower, (ends[0] + ends[1]) * 0.5]
    if detail is not None:
        a += list(detail)
    return a
