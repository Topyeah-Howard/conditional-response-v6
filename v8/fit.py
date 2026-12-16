"""Select operating scales and routing on training folds only."""

import json, sys
from pathlib import Path
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from ink import index_model
from signals import SCALES


def folds(y):
    return list(
        StratifiedKFold(5, shuffle=True, random_state=713).split(np.zeros(len(y)), y)
    )


def trees(x, y, path):
    out = np.zeros(len(y))
    for tr, va in folds(y) + [(np.arange(len(y)), None)]:
        model = ExtraTreesClassifier(
            n_estimators=180,
            max_depth=12,
            min_samples_leaf=2,
            random_state=420,
            n_jobs=1,
            max_features="sqrt",
        ).fit(x[tr], y[tr])
        if va is not None:
            out[va] = model.predict_proba(x[va])[:, 1]
        else:
            index_model(model, path)
    return out


def linear(x, y):
    # Solve a centered linear ridge model in sample space and export only its primal weights.
    gram = (x @ x.T).astype(float)
    out = np.zeros(len(y))
    for tr, va in folds(y) + [(np.arange(len(y)), None)]:
        K = gram[np.ix_(tr, tr)]
        means = K.mean(0)
        K = K - means - means[:, None] + means.mean()
        lam = 0.30 * np.trace(K) / len(tr)
        a = np.linalg.solve(K + np.eye(len(tr)) * lam, 2 * (y[tr] - y[tr].mean()))
        bias = float(2 * y[tr].mean() - 1 - means @ a)
        if va is not None:
            out[va] = gram[np.ix_(va, tr)] @ a + bias
        else:
            w = a.astype("f") @ x
    return out, w, bias


def combine(x, y):
    out = np.zeros(len(y))
    for tr, va in folds(y) + [(np.arange(len(y)), None)]:
        fit = LogisticRegression(C=1.0, max_iter=500).fit(x[tr], y[tr])
        if va is not None:
            out[va] = fit.decision_function(x[va])
    return out, np.r_[fit.intercept_, fit.coef_.ravel()].tolist()


def quality(score, y):
    return float(((score > 0) == y).mean())


def fit(n):
    dst = Path("weights" + str(n))
    dst.mkdir(exist_ok=True)
    data = np.load("train_cache.npz")
    training = [
        r for r in json.load(open("manifest.json")) if r["part"] in ["train", "extra"]
    ]
    assert data["ids"].tolist() == [r["id"] for r in training]
    assert n in [200, 600] and all(r["part"] == "train" for r in training[:200])
    y = data["y"][:n]
    shape = data["shape"][:n]
    coarse = trees(shape[:, -16:], y, dst / "coarse.npz")
    fine = trees(shape, y, dst / "fine.npz")
    geom = trees(data["geo"][:n] * 10000, y, dst / "geom.npz")
    cols = {"coarse": coarse, "fine": fine, "geom": geom}
    weights = {}
    for s in SCALES:
        oof, w, b = linear(data[str(s)][:n], y)
        cols[str(s)] = oof
        weights["w" + str(s)] = w
        weights["b" + str(s)] = b
    np.savez(dst / "local.npz", **weights)
    np.savez(dst / "oof.npz", y=y, **cols)
    for k, z in cols.items():
        print(n, k, quality(z - (0.5 if k in ["coarse", "fine", "geom"] else 0), y))
    for s in SCALES:
        z, w = combine(np.c_[fine, cols[str(s)]], y)
        print(
            n,
            "S",
            s,
            quality(z, y),
            "recall",
            (z[y == 0] <= 0).mean(),
            (z[y == 1] > 0).mean(),
        )
    print("all", quality(combine(np.stack(list(cols.values()), 1), y)[0], y))


if __name__ == "__main__":
    for n in [200, 600]:
        fit(n)
