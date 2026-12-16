"""Optional joint-plane hypotheses, separated from the local connectivity baseline."""

import numpy as np
from scipy.spatial import cKDTree


def design(x):
    return np.column_stack((x, np.ones(len(x))))


def estimate(a, b, ids):
    # Downweight residuals beyond 2% relative inverse depth.
    mat = a[ids] / b[ids, None]
    y = np.ones(len(ids))
    w = y
    for _ in range(4):
        plane = np.linalg.lstsq(mat * w[:, None], w, rcond=None)[0]
        w = np.sqrt(0.02 / np.maximum(0.02, np.abs(mat @ plane - 1)))
    return plane


def shared_surfaces(s):
    """Infer support shared by disconnected fragments. Object identity remains unknown."""
    local = s["domain"]
    x = s["reference"] - s["center"]
    b = s["beta"]
    ok = s["valid"]
    a = design(x)
    chunks = [np.flatnonzero(local == i) for i in range(local.max() + 1)]
    chunks = sorted(chunks, key=len, reverse=True)
    models = []
    for ids in chunks:
        gaps = []
        for j, old in enumerate(models):
            p = estimate(a, b, old)
            err = np.abs(a[ids] @ p / b[ids] - 1)
            gaps.append(np.median(err))
        if gaps and min(gaps) < 0.055:
            k = np.argmin(gaps)
            models[k] = np.r_[models[k], ids]
        else:
            models.append(ids)
    out = np.full(len(b), -1, int)
    if not models:
        return out, []
    candidates = sorted(
        [ids for ids in models if len(ids) >= 10], key=len, reverse=True
    )
    fits = []
    for ids in candidates:
        p = estimate(a, b, ids)
        # Reject unstable extrapolations with a large depth gradient.
        center_depth = np.median(b[ids])
        if np.linalg.norm(p[:2] * s["center"]) > center_depth * 0.35:
            continue
        fits.append(p)
    if not fits:
        return out, []
    ids = np.flatnonzero(ok)
    for _ in range(2):
        err = np.abs(a[ids] @ np.stack(fits, 1) / b[ids, None] - 1)
        choose = err.argmin(1)
        close = err.min(1) < 0.055
        out[ids] = np.where(close, choose, -1)
        fits = [
            estimate(a, b, np.flatnonzero(out == i)) if np.sum(out == i) >= 5 else p
            for i, p in enumerate(fits)
        ]
    return out, fits


def consensus(s):
    """Search deterministic triples for widely supported planar response hypotheses."""
    b = s["beta"]
    x = (s["reference"] - s["center"]) / s["center"]
    a = design(x)
    ids = np.flatnonzero(s["valid"])
    out = np.full(len(b), -1, int)
    models = []
    while len(ids) >= 9:
        # Deterministic low-discrepancy index triples, independent of image labels.
        tri = ids[
            (
                np.mod(np.arange(1, 513)[:, None] * np.sqrt([2, 3, 5]), 1) * len(ids)
            ).astype(int)
        ]
        matrices = a[tri]
        keep = np.abs(np.linalg.det(matrices)) > 0.014
        if not keep.any():
            break
        planes = np.linalg.solve(matrices[keep], b[tri[keep]][:, :, None])[:, :, 0]
        planes = planes[np.linalg.norm(planes[:, :2], axis=1) < 0.42 * planes[:, 2]]
        if not len(planes):
            break
        relative = a[ids] / b[ids, None]
        err = np.abs(relative @ planes.T - 1)
        p = planes[np.maximum(0, 1 - (err / 0.047) ** 2).sum(0).argmax()]
        for threshold in (0.045, 0.058, 0.07):
            support = ids[np.abs(relative @ p - 1) < threshold]
            if len(support) < 9:
                break
            p = estimate(a, b, support)
        if len(support) < 9:
            break
        models.append(p)
        ids = ids[~np.isin(ids, support)]
    if models:
        ids = np.flatnonzero(s["valid"])
        error = np.abs((a[ids] / b[ids, None]) @ np.stack(models, axis=1) - 1)
        out[ids] = np.where(error.min(1) < 0.08, error.argmin(1), -1)
    return out, models
