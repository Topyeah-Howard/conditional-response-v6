"""Unlabelled spatial inference from RGB, exposure times and observer motion."""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

cv2.setNumThreads(1)


@dataclass
class Pose:
    center: np.ndarray
    rotation: np.ndarray


def integrate(times, motion):
    """Interpolate asynchronous rates. v in reference axes, omega in body axes."""
    t = np.asarray(times, dtype=float)
    m = np.asarray(motion, dtype=float)
    if t.ndim != 1 or len(t) < 1 or not np.isfinite(t).all() or (np.diff(t) <= 0).any():
        raise ValueError("INVALID_FRAME_TIMES")
    if (
        m.ndim != 2
        or m.shape[1] != 7
        or len(m) < 2
        or not np.isfinite(m).all()
        or (np.diff(m[:, 0]) <= 0).any()
    ):
        raise ValueError("INVALID_MOTION")
    if t[0] < m[0, 0] or t[-1] > m[-1, 0]:
        raise ValueError("MOTION_OUT_OF_RANGE")
    knots = np.union1d(t, m[(m[:, 0] > t[0]) & (m[:, 0] < t[-1]), 0])
    dt = np.diff(knots)
    mid = knots[:-1] + dt / 2
    step = (
        np.column_stack([np.interp(mid, m[:, 0], v) for v in m[:, 1:].T]) * dt[:, None]
    )
    P = np.vstack((np.zeros(3), np.cumsum(step[:, :3], axis=0)))
    R = [np.eye(3)]
    for w in step[:, 3:]:
        R.append(R[-1] @ cv2.Rodrigues(w)[0])
    idx = np.searchsorted(knots, t)
    return Pose(P[idx], np.array(R)[idx])


def track(frames):
    gray = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames]
    p = cv2.goodFeaturesToTrack(gray[0], 600, 0.012, 7, blockSize=5)
    if p is None:
        return np.empty((0, len(gray), 2))
    p = p.reshape(-1, 2)
    traces = [p]
    options = dict(winSize=(15, 15), maxLevel=3, criteria=(3, 24, 0.01))
    for prev, nxt in zip(gray, gray[1:]):
        if not len(p):
            return np.empty((0, len(gray), 2))
        q, ok, err = cv2.calcOpticalFlowPyrLK(prev, nxt, p, None, **options)
        back, good, _ = cv2.calcOpticalFlowPyrLK(nxt, prev, q, None, **options)
        keep = (
            (ok[:, 0] == 1)
            & (good[:, 0] == 1)
            & (err[:, 0] < 30)
            & (np.linalg.norm(back - p, axis=1) < 0.85)
            & (q >= 2).all(1)
            & (q < np.array(nxt.shape[::-1]) - 2).all(1)
        )
        # Only complete tracks are retained. The benchmark also counts initial corners.
        traces.append(q[keep])
        for i in range(len(traces) - 1):
            traces[i] = traces[i][keep]
        p = q[keep]
    return np.stack(traces, axis=1).astype(float)


def terms(uv, pose, f):
    # A camera ray in frame zero is (u,v,f). Its scaled inverse depth is b=f/Z.
    ray = np.column_stack((uv[:, 0], np.full(len(uv), f)))
    a = np.einsum("ni,tij->ntj", ray, pose.rotation)
    h = np.einsum("ti,tij->tj", pose.center, pose.rotation)
    A = f * a[:, :, :2] - uv * a[:, :, 2:]
    B = f * h[None, :, :2] - uv * h[None, :, 2:]
    return A, B, a[:, :, 2:], h[None, :, 2:]


def fit(uv, pose, f):
    A, B, z, d = terms(uv, pose, f)
    denom = np.sum(B * B, axis=(1, 2))
    b = np.sum(A * B, axis=(1, 2)) / np.maximum(1.0e-10, denom)
    D = z - b[:, None, None] * d
    error = (A - b[:, None, None] * B) / np.maximum(D, 1.0e-8)
    rms = np.sqrt(np.mean(error[:, 1:] ** 2, axis=(1, 2)))
    rms[(b <= 0) | (D.min((1, 2)) <= 0)] = np.inf
    return b, rms


def calibrate(uv, pose, width):
    """Profile the static-scene fit over focal length. Refuse flat profiles."""
    if (
        np.max(np.abs(pose.rotation[:, 2, :2])) < 1.0e-7
        and np.max(np.abs(pose.center[:, 2])) < 1.0e-8
    ):
        # The reference focal length cancels for lateral translation and roll.
        return float(width), "RELATIVE_ONLY"

    def cost(f):
        _, r = fit(uv, pose, f)
        return float(np.median(np.minimum(r, 9.0)))

    grid = width * np.geomspace(0.32, 3.5, 28)
    scores = np.array([cost(f) for f in grid])
    j = int(scores.argmin())
    if j == 0 or j == len(grid) - 1:
        return None, "FOCAL_UNRESOLVED"
    f = float(
        minimize_scalar(
            cost,
            bounds=(grid[j - 1], grid[j + 1]),
            method="bounded",
            options={"xatol": 0.02},
        ).x
    )
    if cost(f) > 0.65:
        return None, "INCONSISTENT_MOTION"
    if min(cost(f * 0.8), cost(f * 1.2)) - cost(f) < 0.08:
        return None, "FOCAL_UNRESOLVED"
    return f, "SELF_CALIBRATED"


def bounds(uv, pose, f, eps):
    """Intersect per-axis projective inequalities with positive camera depth."""
    A, B, z, d = terms(uv, pose, f)
    # |A - b B| <= eps * (z - b d) and z - b d > 0.
    q = np.concatenate([eps * d - B, eps * d + B, np.broadcast_to(d, z.shape)], axis=2)
    r = np.concatenate([eps * z - A, eps * z + A, z - 1e-8], axis=2)
    ratio = np.divide(r, q, out=np.zeros_like(r), where=np.abs(q) > 1e-10)
    lo = np.maximum(0, np.where(q < -1e-10, ratio, -np.inf).max((1, 2)))
    hi = np.where(q > 1e-10, ratio, np.inf).min((1, 2))
    bad = ((np.abs(q) <= 1e-10) & (r < -1e-9)).any((1, 2))
    hi[bad] = -1
    return lo, hi


def domains(x, b, ok):
    """Connect nearby samples with compatible relative depth, without a count prior."""
    ids = np.flatnonzero(ok)
    out = np.full(len(x), -1, int)
    if len(ids) < 5:
        return out
    edges = cKDTree(x[ids]).query_pairs(23, output_type="ndarray")
    i, j = ids[edges.T]
    same = np.abs(np.log(b[i] / b[j])) < 0.095
    graph = coo_matrix((np.ones(same.sum()), edges[same].T), shape=(len(ids), len(ids)))
    n, label = connected_components(graph, directed=False)
    count = np.bincount(label, minlength=n)
    order = np.argsort(-count)
    valid = order[count[order] >= 5]
    table = np.full(n, -1, int)
    table[valid] = np.arange(len(valid))
    out[ids] = table[label]
    return out


def infer(frames, times=None, motion=None, eps=1.15):
    if times is None:
        return dict(status="MISSING_TIMES")
    if motion is None:
        return dict(status="MISSING_MOTION")
    if not len(frames) or len(times) != len(frames):
        raise ValueError("FRAME_COUNT")
    if (
        frames[0].ndim != 3
        or frames[0].shape[2] != 3
        or any(a.shape != frames[0].shape or a.dtype != np.uint8 for a in frames)
    ):
        raise ValueError("EXPECTED_RGB_UINT8")
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError("INVALID_TOLERANCE")
    pose = integrate(times, motion)
    if len(times) < 4:
        return dict(status="TOO_FEW_FRAMES")
    if np.linalg.norm(pose.center, axis=1).max() < 1.0e-7:
        return dict(status="NO_BASELINE")
    height, width = frames[0].shape[:2]
    center = (np.array([width, height]) - 1) * 0.5
    tracks = track(frames)
    if len(tracks) < 15:
        return dict(status="INSUFFICIENT_TRACKS")
    uv = tracks - center
    f, mode = calibrate(uv, pose, width)
    if f is None:
        return dict(status=mode, tracked=len(tracks))
    b, rms = fit(uv, pose, f)
    lo, hi = bounds(uv, pose, f, eps)
    ok = (lo > 0) & (hi >= lo) & np.isfinite(hi) & ((hi - lo) < 0.80 * b) & (rms < 0.65)
    b = np.where(ok, np.clip(b, lo, hi), np.nan)
    accepted = int(ok.sum())
    if accepted < max(10, 0.20 * len(ok)):
        return dict(status="INSUFFICIENT_SUPPORT", tracked=len(ok))
    x = tracks[:, 0]
    labels = domains(x, b, ok)
    return dict(
        status=mode,
        tracked=len(ok),
        accepted=accepted,
        reference=x,
        tracks=tracks,
        beta=b,
        valid=ok,
        lo=np.where(ok, lo, np.nan),
        hi=np.where(ok, hi, np.nan),
        domain=labels,
        focal_px=f if mode == "SELF_CALIBRATED" else None,
        center=center,
        depth=f / b if mode == "SELF_CALIBRATED" else None,
        relative=np.nanmedian(b) / b,
    )


def predict(state, pose):
    """Project accepted static reference points without reading the next frame."""
    f = state.get("focal_px")
    if f is None:
        if (
            state.get("status") != "RELATIVE_ONLY"
            or np.max(np.abs(pose.rotation[:, 2, :2])) > 1e-7
            or np.max(np.abs(pose.center[:, 2])) > 1e-8
        ):
            raise ValueError("FOCAL_REQUIRED")
        f = 1.0
    ray = np.column_stack(
        (state["reference"] - state["center"], np.full(len(state["beta"]), f))
    )
    shifted = ray[:, None, :] - state["beta"][:, None, None] * pose.center
    cam = np.einsum("nti,tij->ntj", shifted, pose.rotation)
    return (
        f * cam[:, :, :2] / np.where(cam[:, :, 2:] > 0, cam[:, :, 2:], np.nan)
        + state["center"]
    )
