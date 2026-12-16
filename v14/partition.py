"""Dense response tests. No renderer, panel masks or labels enter inference."""

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage.segmentation import felzenszwalb

from spatial import infer, integrate
from surfaces import consensus


def compact(labels):
    values = np.unique(labels[labels >= 0])
    return np.where(labels < 0, -1, np.searchsorted(values, labels)).astype(np.int32)


def cold(rgb):
    """Appearance-only partition for a still image with no memory."""
    return compact(
        felzenszwalb(
            rgb,
            scale=280,
            sigma=1.35,
            min_size=max(50, rgb.shape[0] * rgb.shape[1] // 100),
        )
    )


def nearest(shape, xy, labels):
    index = np.full(shape, -1, np.int32)
    valid = labels >= 0
    if not valid.any():
        return index
    x, y = np.rint(xy[valid]).astype(int).T
    index[y, x] = labels[valid]
    coords = distance_transform_edt(
        index < 0, return_distances=False, return_indices=True
    )
    return index[tuple(coords)]


def components(layer):
    """Local islands. Small fragments and areas without evidence stay unassigned."""
    out = np.full(layer.shape, -1, np.int32)
    threshold = max(25, round(layer.size * 0.002))
    group = 0
    for k in np.unique(layer[layer >= 0]):
        mask = (layer == k).astype("uint8")
        # Keep a wide border-spanning support connected across occlusion.
        sides = sum(
            a.mean() > 0.12
            for a in (mask[:12], mask[-12:], mask[:, :12], mask[:, -12:])
        )
        if sides >= 3:
            out[mask > 0] = group
            group += 1
            continue
        # Sever one-pixel bridges. Reassign original rim pixels to the nearest core.
        core = cv2.morphologyEx(
            mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        )
        n, idx, stats, _ = cv2.connectedComponentsWithStats(core, 8)
        keep = np.where(stats[1:, 4] >= threshold)[0] + 1
        if not len(keep):
            continue
        lookup = np.full(n, -1, np.int32)
        lookup[keep] = np.arange(group, group + len(keep))
        group += len(keep)
        ids = lookup[idx]
        rim = (mask > 0) & (ids < 0)
        if rim.any():
            dist, coords = distance_transform_edt(ids < 0, return_indices=True)
            near = rim & (dist <= 4)
            ids[near] = ids[tuple(coords[:, near])]
        out[ids >= 0] = ids[ids >= 0]
    return out


def matrix(shape, f):
    h, w = shape
    return np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1.0]])


def normals(planes, K):
    # beta = a*x/cx + b*y/cy + c, beta=f/Z. Plane is n dot X = 1.
    return np.asarray(planes) / np.array([K[0, 2], K[1, 2], K[0, 0]])


def sweep(images, poses, K, norms):
    """Reference pixel support for each plane under the observed camera trajectory."""
    h, w = images[0].shape
    ref = images[0].astype("f")
    inv = np.linalg.inv(K)
    costs = []
    for n in norms:
        stack = []
        for image, r, b in zip(images[1:], poses.rotation[1:], poses.center[1:]):
            M = K @ r.T @ (np.eye(3) - np.outer(b, n)) @ inv
            value = cv2.warpPerspective(
                image.astype("f"),
                M,
                (w, h),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                borderValue=-500,
            )
            valid = (value >= 0).astype("f")
            delta = np.minimum(np.abs(ref - value), 70.0)
            weight = cv2.blur(valid, (5, 5))
            error = cv2.blur(valid * delta, (5, 5)) / np.maximum(weight, 0.001)
            stack.append(np.where(weight > 0.65, error, 100.0))
        # A surface must agree with multiple observations. Tolerate a transient occluder.
        rank = max(1, len(stack) // 3)
        errors = np.partition(np.stack(stack), rank, axis=0)
        costs.append(errors[rank])
    return np.stack(costs)


def build(frames, times, motion):
    s = infer(frames, times, motion)
    shape = frames[0].shape[:2]
    if not s.get("accepted"):
        return dict(status=s["status"], shape=shape)
    groups, models = consensus(s)
    if not models:
        return dict(status="NO_PLANES", shape=shape)
    K = matrix(shape, s["focal_px"] or shape[1])
    pose = integrate(times, motion)
    N = normals(models, K)
    gs = [cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in frames]
    c = sweep(gs, pose, K, N)
    planes = c.argmin(0).astype("int32")
    best = c.min(0)
    second = np.partition(c, 1, axis=0)[1] if len(c) > 1 else np.full(shape, 100.0)
    evidence = (best < 18) & (second - best > 1.2)
    raw = np.where(evidence, planes, -1)
    # Spatial regularization votes among testable plane hypotheses, never among unknowns.
    votes = np.stack(
        [cv2.boxFilter((raw == k).astype("f"), -1, (7, 7)) for k in range(len(c))]
    )
    smoothed = votes.argmax(0)
    support = votes.max(0)
    smooth_cost = np.take_along_axis(c, smoothed[None], axis=0)[0]
    ok = (support > 0.42) & (smooth_cost < 22)
    layer = np.where(
        ok, smoothed, np.where(evidence & (support > 0.20), planes, -1)
    ).astype("int32")
    # Keep indices into the camera-frame plane array stable.
    for k in range(len(c)):
        if (layer == k).sum() < 0.003 * layer.size:
            layer[layer == k] = -1
    # Fill small indeterminate seams inside locally supported regions.
    if (layer < 0).all():
        return dict(status="NO_DENSE_SUPPORT", shape=shape)
    dist, idx = distance_transform_edt(layer < 0, return_indices=True)
    gaps = (layer < 0) & (dist <= 5)
    layer[gaps] = layer[tuple(idx[:, gaps])]
    region = components(layer)
    return dict(
        status=s["status"],
        shape=shape,
        K=K,
        normal=N,
        reference=frames[0],
        layer=layer,
        region=region,
        sparse=nearest(shape, s["reference"], groups),
        raw=raw,
        tracks=s["tracked"],
        accepted=s["accepted"],
    )


def membership(labels, x, y):
    if not (0 <= x < labels.shape[1] and 0 <= y < labels.shape[0]):
        raise ValueError("OUTSIDE_IMAGE")
    k = labels[y, x]
    if k < 0:
        return None
    return labels == k
