"""Detect simple backgrounds from the border. Abstain when an affine model is unsupported."""

import numpy as np, cv2


def simple_background(rgb):
    h, w = rgb.shape[:2]
    if min(h, w) < 16:
        return None
    k = max(1, round(min(h, w) * 0.025))
    border = np.zeros((h, w), np.uint8)
    border[:k] = 1
    border[-k:] = 1
    border[:, :k] = 1
    border[:, -k:] = 1
    y, x = np.nonzero(border)
    a = np.column_stack([np.ones(len(x)), x / w, y / h])
    b = rgb[y, x].astype(float)
    coef = np.linalg.lstsq(a, b, rcond=None)[0]
    residual = np.abs(b - a @ coef).max(1)
    noise = float(np.quantile(residual, 0.98))
    if noise > 12:
        return None
    plane = (
        coef[0]
        + (np.arange(w)[None, :, None] / w) * coef[1]
        + (np.arange(h)[:, None, None] / h) * coef[2]
    )
    m = (np.max(np.abs(plane - rgb), 2) > max(8.0, noise * 2.25)).astype("uint8")
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m)
    keep = stats[:, cv2.CC_STAT_AREA] >= max(5, 0.0002 * w * h)
    keep[0] = False
    mask = keep[labels].astype("uint8")
    if not 0.035 < mask.mean() < 0.82 or mask[border != 0].mean() > 0.01:
        return None
    if min(cv2.boundingRect(mask)[2:]) < 8:
        return None
    return mask


def foreground(rgb, segmenter):
    m = simple_background(rgb)
    if m is None:
        return segmenter(rgb), "learned"
    return m, "border_plane"
