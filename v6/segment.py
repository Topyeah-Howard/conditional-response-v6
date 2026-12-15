"""Local directional responses and context. All parameters below are shared across the data ablation."""

from pathlib import Path
import numpy as np
import cv2, math, json
from numba import njit

cv2.setNumThreads(1)
D = 48
S = 192
ROOT = Path(__file__).resolve().parent


def blur(x, k):
    return cv2.boxFilter(x, -1, (k, k), borderType=cv2.BORDER_REFLECT)


def resize(x, d):
    return cv2.resize(x, (d, d), interpolation=cv2.INTER_AREA)


def gray(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype("float32") / 255


def norm(x):
    return np.sqrt((x * x).sum(-1))


@njit(cache=True)
def path_cost(lab):
    # Four raster sweeps estimate the accumulated colour barrier to any image edge.
    n = len(lab)
    x = np.full((n, n), 1e5, np.float32)
    x[0, :] = 0
    x[-1, :] = 0
    x[:, 0] = 0
    x[:, -1] = 0
    for k in range(4):
        for a in range(1, n - 1):
            i = a if k in (0, 3) else n - 1 - a
            u = 1 if k in (0, 3) else -1
            for b in range(1, n - 1):
                j = b if k % 2 == 0 else n - 1 - b
                v = 1 if k % 2 == 0 else -1
                for dy, dx in ((u, 0), (0, v), (u, v), (u, -v)):
                    d = 0.0
                    for c in range(3):
                        diff = lab[i, j, c] - lab[i - dy, j - dx, c]
                        d += diff * diff
                    x[i, j] = min(
                        x[i, j], x[i - dy, j - dx] + max(0.0, math.sqrt(d) - 5.0)
                    )
    return x


def features(rgb):
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected RGB uint8")
    im = resize(rgb, S)
    g = gray(im)
    lab = cv2.cvtColor(im, cv2.COLOR_RGB2LAB).astype("float32")
    pix = resize(lab, D)
    y, x = np.mgrid[-1:1:48j, -1:1:48j].astype("float32")
    arr = [x, y, np.abs(x), np.abs(y), x * x + y * y, np.maximum(abs(x), abs(y))]
    barrier = path_cost(resize(lab, 96))
    arr.extend([np.log1p(resize(barrier, D)), np.log1p(resize(path_cost(pix), D))])
    gx = cv2.Sobel(g, -1, 1, 0, ksize=3)
    gy = cv2.Sobel(g, -1, 0, 1, ksize=3)
    # Continuous orientation energy evaluated at 0,45,90,135 degrees.
    directions = np.stack(
        [
            resize(np.abs(v), D)
            for v in (gx, gy, (gx + gy) * 0.70710678, (gx - gy) * 0.70710678)
        ],
        axis=-1,
    )
    edge = resize(cv2.magnitude(gx, gy), D)
    for k in (1, 5, 15):
        e = blur(directions, k)
        arr.extend(np.log1p(e * 20).transpose(2, 0, 1))
        arr.append((e.max(2) - e.min(2)) / (e.mean(2) + 0.04))
        c = blur(pix, k)
        arr.extend(c.transpose(2, 0, 1))
        if k > 1:
            arr.append(norm(pix - c))
            arr.append(np.sqrt(np.maximum(0, (blur(pix * pix, k) - c * c).sum(-1))))
        # Compare to colour distribution at the four sides, preserving direction.
        dst = np.stack(
            [
                norm(c - v.mean((0, 1)))
                for v in [pix[:3], pix[-3:], pix[:, :3], pix[:, -3:]]
            ],
            axis=2,
        )
        arr.extend(dst.transpose(2, 0, 1))
        arr.append(dst.min(2))
        arr.append(norm(c - pix[16:32, 16:32].mean((0, 1))))
    # Multiple spatial baselines for local contrasts and directional context.
    smooth = blur(pix, 3)
    edge2 = blur(edge, 3)
    pad = np.pad(smooth, ((12, 12), (12, 12), (0, 0)), mode="edge")
    epad = np.pad(edge2, 12, mode="edge")
    for step in (4, 11):
        vals = []
        for dy, dx in [(step, 0), (-step, 0), (0, step), (0, -step)]:
            r, c = 12 + dy, 12 + dx
            diff = norm(smooth - pad[r : r + D, c : c + D])
            vals.append(diff)
            arr.append(diff)
            arr.append(np.log1p(epad[r : r + D, c : c + D] * 20))
        arr.append(np.maximum(vals[0], vals[1]))
        arr.append(np.maximum(vals[2], vals[3]))
    for axis in [0, 1]:
        for e in (edge, edge[::-1, ::-1]):
            q = np.cumsum(e, axis=axis)
            if e is not edge:
                q = q[::-1, ::-1]
            arr.append(np.log1p(q))
    return np.stack(arr, axis=2).reshape(D * D, -1), g


def forward(x, params):
    f = np.clip((x - params["mu"]) * params["inv"], -6, 6)
    for j in range(3):
        f = f @ params["w" + str(j)] + params["b" + str(j)]
        if j < 2:
            np.maximum(f, 0, out=f)
    return 1 / (1 + np.exp(-np.clip(f.ravel(), -30, 30)))


def guide(s, g):
    p = cv2.resize(s.reshape(D, D), (S, S), interpolation=cv2.INTER_CUBIC)
    a = blur(g, 13)
    b = blur(p, 13)
    w = (blur(g * p, 13) - a * b) / (blur(g * g, 13) - a * a + 0.0025)
    return np.clip(blur(w, 13) * g + blur(b - w * a, 13), 0, 1)


def component(p, t):
    m = (p >= t).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n < 2:
        return m
    # Return a single dominant instance. Small detached objects are excluded.
    score = np.bincount(labels.ravel(), weights=p.ravel(), minlength=n)
    k = 1 + np.argmax(score[1:])
    return (labels == k).astype(np.uint8)


class Segmenter:
    def __init__(self, filename="mixed800_0.npz"):
        with np.load(ROOT / filename) as f:
            self.p = dict(f)
        self.threshold = float(self.p["threshold"])

    def __call__(self, rgb):
        x, g = features(rgb)
        q = guide(forward(x, self.p), g)
        return cv2.resize(
            component(q, self.threshold),
            (rgb.shape[1], rgb.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("out")
    ap.add_argument("--model", default="mixed800_0.npz")
    a = ap.parse_args()
    im = cv2.imread(a.image, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if im is None:
        raise ValueError(a.image)
    mask = Segmenter(a.model)(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
    if not cv2.imwrite(a.out, mask * 255):
        raise OSError(a.out)
