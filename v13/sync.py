"""Optional clock offset search for a sufficiently excited camera. No future frames."""

from scipy.optimize import minimize
import numpy as np
from spatial import track, fit, integrate


def offset(frames, times, motion, limit=0.10):
    t = np.asarray(times, float)
    motion = np.asarray(motion, float)
    if not len(frames) or len(frames) != len(t) or len(t) < 4:
        raise ValueError("FRAME_COUNT")
    if not np.isfinite(limit) or limit <= 0:
        raise ValueError("INVALID_LIMIT")
    integrate(t, motion)
    if t[0] - limit < motion[0, 0] or t[-1] + limit > motion[-1, 0]:
        raise ValueError("CLOCK_SEARCH_OUT_OF_RANGE")
    if np.max(np.ptp(motion[:, 1:], axis=0)) < 1e-8:
        return None
    h, w = frames[0].shape[:2]
    tracks = track(frames)
    if len(tracks) < 40:
        return None
    uv = (
        tracks[np.linspace(0, len(tracks) - 1, 64, dtype=int)]
        - (np.array([w, h]) - 1) / 2
    )
    cache = {}

    def cost(v):
        delta, scale = v
        if delta not in cache:
            cache[delta] = integrate(t + limit * delta, motion)
        _, r = fit(uv, cache[delta], w * scale)
        return float(np.median(np.minimum(12, r)))

    grid = np.array(
        [(u, f) for u in np.linspace(-1, 1, 11) for f in np.geomspace(0.32, 3.5, 15)]
    )
    start = grid[np.argmin([cost(g) for g in grid])]
    res = minimize(
        cost,
        start,
        method="Nelder-Mead",
        bounds=[(-1, 1), (0.32, 3.5)],
        options=dict(
            initial_simplex=np.array(
                [
                    start,
                    start + [0.04 if start[0] < 0.94 else -0.04, 0],
                    start + [0, 0.04 if start[1] < 3.44 else -0.04],
                ]
            ),
            maxiter=90,
            xatol=0.0001,
        ),
    )
    delta, f = res.x
    if not res.success or res.fun > 0.55 or abs(delta) > 0.985 or not 0.33 < f < 3.48:
        return None
    # Reject near-flat timing fits even after separately adjusting focal length.
    for sign in (-1, 1):
        u = delta + sign * 0.13
        if abs(u) > 1:
            continue
        if (
            min(cost((u, f * k)) for k in (0.93, 0.965, 1.0, 1.035, 1.07))
            < res.fun + 0.09
        ):
            return None
    return float(delta * limit)
