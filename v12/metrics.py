import numpy as np, cv2, csv
from pathlib import Path


def iou(m, t):
    return np.count_nonzero(m & t) / max(1, np.count_nonzero(m | t))


def bf(a, b):
    k = np.ones((3, 3), np.uint8)
    x = a - cv2.erode(a, k)
    y = b - cv2.erode(b, k)
    dist = max(1, int(np.ceil(0.01 * min(a.shape))))
    p = (x & cv2.dilate(y, k, iterations=dist)).sum() / max(1, x.sum())
    r = (y & cv2.dilate(x, k, iterations=dist)).sum() / max(1, y.sum())
    return 2 * p * r / max(1e-8, p + r)


def save(stem, rows):
    with (Path("results") / (stem + ".csv")).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
