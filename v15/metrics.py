"""All unordered pixel pairs, counted in a contingency table without quadratic storage."""

import numpy as np
from scipy.optimize import linear_sum_assignment


def score(truth, pred):
    if truth.shape != pred.shape or truth.min() < 0:
        raise ValueError("Invalid map")
    m = pred >= 0
    _, y = np.unique(truth, return_inverse=True)
    y = y.ravel()
    a = np.bincount(y)
    _, p = np.unique(pred[m], return_inverse=True)
    b = np.bincount(p)
    n = len(b)
    h = np.bincount(
        y[m.ravel()] * n + p.astype(np.int64), minlength=len(a) * n
    ).reshape(len(a), n)

    def pairs(t):
        return int(np.sum(t * (t - 1) // 2))

    tp = pairs(h)
    precision = tp / max(1, pairs(b))
    recall = tp / max(1, pairs(a))
    j = h / (a[:, None] + b[None, :] - h)
    rows, cols = linear_sum_assignment(-j)
    return dict(
        pair_f1=2 * tp / max(1, pairs(a) + pairs(b)),
        pair_precision=precision,
        pair_recall=recall,
        split=(pairs(h.sum(axis=1)) - tp) / max(1, pairs(a)),
        missing=(pairs(a) - pairs(h.sum(axis=1))) / max(1, pairs(a)),
        matched_iou=j[rows, cols].sum() / max(len(a), n),
        coverage=m.mean(),
        count=n,
        expected=len(a),
        pixel_match=h[rows, cols].sum() / truth.size,
    )
