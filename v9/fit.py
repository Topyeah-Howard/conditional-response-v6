"""Training utilities shared by V8 and V9."""

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression


def folds(y):
    return list(
        StratifiedKFold(5, shuffle=True, random_state=713).split(np.zeros(len(y)), y)
    )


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
