"""Generate paired views with identical cameras and different visible assemblies."""

from fleet import generate
from scene import render, center, project
import numpy as np, cv2
from geometry10 import profile, fourier


def pairs(start, count, views):
    rng = np.random.default_rng(start)
    for j in range(count):
        seed = start + j
        obj, meta = generate(j % 3, seed)
        v, f, m = center(obj)
        mir = np.isin(m, [8, 9])
        ids = np.where(mir, 2 + (v[f[:, 0], 1] > 0).astype(int), 1)
        tag = (v, f, ids)
        bare = (v, f[~mir], m[~mir])
        verts = [np.unique(f[ids == s]) for s in (2, 3)]
        for i in range(views):
            a = (i + rng.random()) * 360 / views - 180
            e = rng.uniform(-4, 22)
            q = rng.uniform(1.1, 4.8)
            p = [
                meta["length"] / meta["height"],
                meta["width"] / meta["height"],
                0,
                0,
                0,
                0,
                a,
                e,
                q,
            ]
            full = render(tag, a, e, q, size=224, rgb=False)
            mask = (full > 0).astype("uint8")
            hidden = (render(bare, a, e, q, size=224, rgb=False) > 0).astype("uint8")
            pts, _ = project(v, a, e, q * np.ptp(v, axis=0).max())
            pts = (pts - (pts.max(0) + pts.min(0)) / 2) * (
                0.86 * 224 / np.ptp(pts, axis=0).max()
            ) + 112
            xy = []
            vis = []
            for k in range(2):
                y, x = np.where(full == k + 2)
                vis.append(int(len(x) >= 6))
                xy.append(
                    [x.mean() + 0.5, y.mean() + 0.5]
                    if vis[-1]
                    else pts[verts[k]].mean(0)
                )
            yield seed, i, p, mask, hidden, np.array(xy), vis


def train():
    from sklearn.ensemble import ExtraTreesRegressor

    X = {12: [], 48: []}
    T = []
    Y = []
    U = {3: [], 12: []}
    for seed, i, p, full, hidden, xy, vis in pairs(1013000, 54, 36):
        if i == 0 and seed % 6 == 0:
            print("body", seed, flush=True)
        for mask in (full, hidden):
            x, y, w, h = cv2.boundingRect(mask)
            norm = (xy - [x, y]) / [w, h]
            for s in X:
                X[s].append(profile(mask, s))
            a = np.deg2rad(p[6])
            T.append(
                [
                    1 if -np.sin(a) > 0 else -1,
                    *norm.ravel(),
                    *vis,
                    np.sin(a),
                    np.cos(a),
                    p[0],
                    p[1],
                    p[7],
                    p[8],
                ]
            )
            for j, side in enumerate((-1, 1)):
                if not vis[j]:
                    continue
                Y.append([norm[j, 0] if side > 0 else 1 - norm[j, 0], norm[j, 1]])
                for L in U:
                    U[L].append(fourier(p, side, L))
    out = {}
    for L in U:
        a = np.array(U[L])
        out["fourier" + str(L)] = np.linalg.solve(
            a.T @ a + 0.24 * np.eye(a.shape[1]), a.T @ Y
        )
    scale = np.array([0.55, 2, 3, 2, 3, 0.24, 0.24, 0.62, 0.62, 0.24, 0.6, 0.035, 0.1])
    for s in X:
        model = ExtraTreesRegressor(
            n_estimators=64 if s == 12 else 128,
            max_features=0.22,
            min_samples_leaf=2,
            random_state=121 + s,
            n_jobs=1,
        ).fit(np.array(X[s]), np.array(T) * scale)
        roots = []
        rules = []
        leaves = []
        for tree in model.estimators_:
            t = tree.tree_
            n = len(rules)
            roots.append(n)
            r = np.column_stack(
                [t.feature, t.threshold, t.children_left + n, t.children_right + n]
            )
            idx = t.feature < 0
            r[idx, 1] = len(leaves) + np.arange(idx.sum())
            leaves.extend(t.value[idx, :, 0] / scale)
            rules.extend(r)
        out.update(
            {
                str(s) + "roots": np.asarray(roots, dtype=np.int32),
                str(s) + "rules": np.array(rules, dtype="f"),
                str(s) + "leaves": np.array(leaves, dtype="f"),
            }
        )
    np.savez_compressed("completion.npz", **out)


if __name__ == "__main__":
    train()
