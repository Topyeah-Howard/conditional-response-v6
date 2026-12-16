"""Cross-fit Open Images part locators and cache decisions on training photographs."""

import numpy as np, json, cv2
from sklearn.svm import LinearSVC
from train_local import read, locate, crop, Segmenter
from structure import hog, levels, SPECS, Locator
from fit import folds


def examples(img, boxes, k, rng):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    ht, wd = gray.shape
    w, h, _ = SPECS[k]
    x = []
    y = []
    for l, t, r, b in boxes:
        if (b - t) < 0.052 or (r - l) < 0.026:
            continue
        for n in range(10):
            grow = rng.uniform(1.12, 1.62)
            width = (r - l) * grow
            height = (b - t) * grow
            cx = (l + r) / 2 + rng.uniform(-0.08, 0.08) * width
            cy = (t + b) / 2 + rng.uniform(-0.08, 0.08) * height
            patch = cv2.getRectSubPix(
                gray,
                (max(2, round(wd * width)), max(2, round(ht * height))),
                (cx * wd, cy * ht),
            )
            a = cv2.resize(patch, (w, h), interpolation=cv2.INTER_AREA)
            x.append(hog(k).compute(cv2.flip(a, 1) if n % 2 else a).ravel())
            y.append(1)
    for a, W, H, y0 in levels(gray, k):
        for _ in range(22):
            i = rng.integers(a.shape[1] - w + 1)
            j = rng.integers(a.shape[0] - h + 1)
            X = (i + w / 2 - 8) / W
            Y = (j + h / 2 + y0) / H
            if any(
                abs(X - (l + r) / 2) < 0.42 * (r - l + w / W)
                and abs(Y - (b + t) / 2) < 0.42 * (b - t + h / H)
                for l, t, r, b in boxes
            ):
                continue
            x.append(hog(k).compute(a[j : j + h, i : i + w]).ravel())
            y.append(0)
    return x, y


def train():
    rows = [r for r in json.load(open("manifest.json")) if r["split"] == "train"]
    refs = json.load(open("train_parts.json"))
    rng = np.random.default_rng(1709)
    seg = Segmenter("vehicle400_0.npz")
    data = {k: ([], [], []) for k in SPECS}
    images = []
    centers = {k: [] for k in SPECS}
    for i, r in enumerate(rows):
        rgb = read(r)
        rect = locate(seg(rgb))
        obj = crop(rgb, rect)
        images.append(obj)
        l, t, u, v = rect
        for k in SPECS:
            boxes = refs.get(r["id"], {}).get(k, [])
            if not boxes:
                continue
            bb = [
                [
                    (a * rgb.shape[1] - l) / (u - l),
                    (b * rgb.shape[0] - t) / (v - t),
                    (c * rgb.shape[1] - l) / (u - l),
                    (d * rgb.shape[0] - t) / (v - t),
                ]
                for a, b, c, d in boxes
            ]
            bb = [
                z for z in bb if 0 < (z[0] + z[2]) / 2 < 1 and 0 < (z[1] + z[3]) / 2 < 1
            ]
            if not bb:
                continue
            centers[k].append(bb)
            x, y = examples(obj, bb, k, rng)
            data[k][0].extend(x)
            data[k][1].extend(y)
            data[k][2].extend([i] * len(y))
    baseline = {}
    for k, boxes in centers.items():
        grid = np.mgrid[0.025:1:0.025, 0.025:1:0.025].reshape(2, -1).T
        good = np.zeros(len(grid))
        for row in boxes:
            good += np.any(
                [
                    (grid[:, 0] >= a)
                    & (grid[:, 1] >= b)
                    & (grid[:, 0] <= c)
                    & (grid[:, 1] <= d)
                    for a, b, c, d in row
                ],
                axis=0,
            )
        baseline[k + "_fixed"] = grid[good.argmax()]
        print(k, len(boxes), sum(data[k][1]), baseline[k + "_fixed"], flush=True)
    y = np.array([r["label"] == "van" for r in rows])
    nodes = np.empty((len(rows), 3, 6))
    data = {k: tuple(np.asarray(a) for a in v) for k, v in data.items()}
    for n, (tr, va) in enumerate(folds(y) + [(np.arange(len(y)), None)]):
        weights = {}
        for k, (X, Y, I) in data.items():
            active = np.isin(I, tr)
            clf = LinearSVC(
                C=0.04, dual="auto", class_weight="balanced", max_iter=5000
            ).fit(X[active], Y[active])
            weights[k] = np.r_[clf.coef_.ravel(), clf.intercept_].astype("f")
        if va is not None:
            loc = Locator(weights)
            for i in va:
                nodes[i] = loc(images[i])
        print("detector", n, flush=True)
    np.savez("detectors.npz", **weights, **baseline)
    np.savez("nodes_oof.npz", nodes=nodes, ids=[r["id"] for r in rows])


if __name__ == "__main__":
    train()
