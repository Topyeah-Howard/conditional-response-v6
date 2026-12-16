"""Fit capacity-matched geometry models and a contour-only consistency reference."""

from render11 import samples
from relations import Observations, profile, vector
import numpy as np, cv2


def targets(tags):
    result = []
    for label in [3, 4]:
        yy, xx = np.where(tags == label)
        if len(xx) < 6:
            result.append([0, 0, 0, 0, 0])
        else:
            result.append(
                [xx.mean() + 0.5, yy.mean() + 0.5, np.ptp(xx) + 1, np.ptp(yy) + 1, 1]
            )
    return np.array(result)


def training():
    obs = Observations()
    X = {k: [] for k in ("outline", "cues", "relations")}
    Y = []
    for i, (r, full, bare) in enumerate(samples("train")):
        if i % 400 == 0:
            print("render pair", i, flush=True)
        ref = targets(full[1])
        for im, tags in (full, bare):
            mask = (tags > 0).astype("uint8")
            o = obs.measure(im, mask)
            x, y, w, h = o["frame"]
            shape = profile(mask, 36)
            for k in X:
                X[k].append(vector(shape, o, k))
            t = (ref - [x, y, 0, 0, 0]) / [w, h, w, h, 1]
            t[:, :4] *= t[:, 4:5]
            angle = np.deg2rad(r["a"])
            edges = []
            for ids in (tags == 2, tags >= 10):
                ys, xs = np.where(ids)
                if len(xs):
                    edges.extend(
                        [
                            (xs.mean() + 0.5 - x) / w,
                            (ys.mean() + 0.5 - y) / h,
                            np.ptp(xs) / w,
                            np.ptp(ys) / h,
                        ]
                    )
                else:
                    edges.extend([0.5, 0.5, 0, 0])
            Y.append(
                [
                    float(-np.sin(angle) > 0),
                    np.sin(angle),
                    np.cos(angle),
                    r["lh"],
                    r["wh"],
                    r["e"],
                    r["q"],
                    *t.ravel(),
                    *edges,
                ]
            )
    np.savez("training11.npz", **X, y=Y)


def fit():
    from sklearn.ensemble import ExtraTreesRegressor

    d = np.load("training11.npz")
    scale = np.array(
        [1, 0.65, 0.65, 0.2, 0.6, 0.035, 0.1]
        + [1, 2, 3, 2, 0.35] * 2
        + [0.25, 0.4, 0.25, 0.25] * 2
    )
    for k in ["outline", "cues", "relations"]:
        model = ExtraTreesRegressor(
            n_estimators=80,
            max_features=52,
            random_state=1102,
            min_samples_leaf=2,
            n_jobs=1,
        ).fit(d[k], d["y"] * scale)
        roots = []
        rules = []
        leaves = []
        for t in model.estimators_:
            tree = t.tree_
            n = len(rules)
            roots.append(n)
            a = np.column_stack(
                [
                    tree.feature,
                    tree.threshold,
                    n + tree.children_left,
                    n + tree.children_right,
                ]
            )
            j = tree.feature < 0
            a[j, 1] = np.arange(j.sum()) + len(leaves)
            rules.extend(a)
            leaves.extend(tree.value[j, :, 0] / scale)
        np.savez_compressed(
            k + ".npz",
            roots=np.array(roots, np.int32),
            rules=np.array(rules, "f"),
            leaves=np.array(leaves, "f"),
        )
        print(k, d[k].shape, len(leaves), flush=True)


if __name__ == "__main__":
    training()
    fit()
