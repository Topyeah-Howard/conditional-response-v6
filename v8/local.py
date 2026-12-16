"""Directional signals and on-demand spatial refinement, without annotated parts."""

from functools import lru_cache
import numpy as np
import cv2
from signals import hog, unit
from segment import Segmenter

SIDE = 96
ZONE_NAMES = tuple(
    row + "-" + col
    for row in ("upper", "middle", "lower")
    for col in ("left", "center", "right")
)


def locate(mask):
    x, y, w, h = cv2.boundingRect(mask)
    if min(w, h) < 12 or w * h < 0.04 * mask.size:
        return (0, 0, mask.shape[1], mask.shape[0])
    dx, dy = round(w * 0.04), round(h * 0.04)
    return (
        max(x - dx, 0),
        max(y - dy, 0),
        min(x + w + dx, mask.shape[1]),
        min(y + h + dy, mask.shape[0]),
    )


def boxes(rect):
    x, y, u, v = rect
    # 40% of width and height per tile. Adjacent tiles overlap by 10%.
    return [
        (
            x + round(i * (u - x) * 0.3),
            y + round(j * (v - y) * 0.3),
            x + round((0.4 + 0.3 * i) * (u - x)),
            y + round((0.4 + 0.3 * j) * (v - y)),
        )
        for j in range(3)
        for i in range(3)
    ]


def crop(im, box):
    x, y, u, v = box
    return im[y:v, x:u]


def coverage(chosen, rect):
    # Exact union of rectangular windows by a sweep along the horizontal axis.
    if not chosen:
        return 0.0
    edges = sorted({a for b in chosen for a in b[::2]})
    area = 0
    for x, u in zip(edges, edges[1:]):
        end = 0
        for y, v in sorted((b, d) for a, b, c, d in chosen if a <= x and u <= c):
            area += (u - x) * max(0, v - max(y, end))
            end = max(end, v)
    return area / ((rect[2] - rect[0]) * (rect[3] - rect[1]))


@lru_cache(None)
def projection():
    # Stable nonlinear expansion of 2x2 orientation histograms.
    a = np.random.default_rng(8701).standard_normal((36, 384)).astype("f")
    a -= a.mean(0)
    return a


def oriented(a, s, bands):
    v = hog(s)
    l = v.compute(a).reshape(s - 1, s - 1, 36)
    r = v.compute(cv2.flip(a, 1)).reshape(s - 1, s - 1, 36)
    both = np.concatenate([l, r])
    out = []
    pieces = [both]
    if bands:
        pieces.extend([both[:, : s // 2], both[:, s // 2 - 1 :]])
    for b in pieces:
        x = b.reshape(-1, 36)
        q = x.T @ x
        out.append(unit(np.sqrt(q + 0.000001)))
    desc = (l + r).transpose(1, 0, 2)
    out.append(0.7 * unit(cv2.resize(desc, (4, 4), interpolation=cv2.INTER_LINEAR)))
    # Pool rare local structures as well as frequent structures.
    scores = np.maximum(both.reshape(-1, 36) @ projection() - 0.55, 0)
    out.extend([unit(scores.mean(0)), 0.65 * unit(scores.max(0))])
    return [x.ravel() for x in out]


def contrast(a):
    gray = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype("f") / 255
    dx = cv2.Sobel(gray, -1, 1, 0)
    dy = cv2.Sobel(gray, -1, 0, 1)
    ch = np.stack([gray, np.abs(dx), np.abs(dy), np.abs(dx + dy) + np.abs(dx - dy)], -1)
    q = cv2.resize(ch, (8, 8), interpolation=cv2.INTER_AREA)
    q += q[:, ::-1].copy()
    q -= q.mean((0, 1))
    return unit(q).ravel()


def overview(a):
    # Only low-resolution inputs are used for the cheap classifiers.
    low = cv2.resize(a, (96, 96), interpolation=cv2.INTER_AREA)
    return np.concatenate(oriented(low, 12, True) + [0.45 * contrast(low)])


def detail(tile):
    a = cv2.resize(tile, (SIDE, SIDE), interpolation=cv2.INTER_AREA)
    b = cv2.resize(a, (48, 48), interpolation=cv2.INTER_AREA)
    return np.concatenate(
        oriented(a, 12, False) + oriented(b, 6, False) + [0.46 * contrast(a)]
    )


def preview(a):
    # Every candidate can be ranked from a 60x60 thumbnail. No large tile reads.
    thumb = cv2.resize(a, (60, 60), interpolation=cv2.INTER_AREA)
    v = hog(3)
    ans = []
    for b in boxes((0, 0, 60, 60)):
        p = crop(thumb, b)
        f = v.compute(p) + v.compute(cv2.flip(p, 1))
        shade = cv2.cvtColor(p, cv2.COLOR_RGB2GRAY)
        y = cv2.resize(shade, (4, 4), interpolation=cv2.INTER_AREA).astype("f") / 255
        ans.append(np.concatenate((f, 0.5 * (y + y[:, ::-1]).ravel())))
    return np.stack(ans)
