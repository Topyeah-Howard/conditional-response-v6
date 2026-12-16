"""Exploratory training-only budget search after the initial runtime profile."""

from precision import ROLES, select_scales, flatten
from fit import combine, quality
from pathlib import Path
import numpy as np, json


def run():
    d = np.load("folds10.npz")
    policy = json.loads(Path("policy10.json").read_text())
    scores = d["z"]
    y = d["y"]
    q = d["q"]
    sizes = d["sizes"]
    gg = np.load("scene10.npz")["scores"]
    # Body, window band, lower band and ends. Reuse the same small-part policy.
    plans = [
        (12, 0, 0, 6),
        (18, 0, 0, 6),
        (12, 12, 0, 6),
        (18, 12, 0, 6),
        (12, 12, 12, 6),
        (18, 6, 12, 6),
        (12, 0, 0, 12),
        (12, 0, 0, 18),
    ]
    trials = []

    def loss(z):
        return float(np.logaddexp(0, (1 - 2 * y) * z).mean())

    for whole in (6, 18):
        g = gg.copy()
        if whole == 6:
            g[:, 1] = 0.0
        early, w0 = combine(g, y)
        for body, top, bottom, end in plans:
            layout = [body, top, bottom, end, end]
            active = np.zeros_like(scores)
            for j, s in enumerate(layout):
                if s:
                    active[:, j, s // 6 - 1] = scores[:, j, s // 6 - 1] * (
                        q[:, j] >= policy["roles"][ROLES[j]]["minimum"]
                    )
            mid, w1 = combine(np.stack([flatten(a, b) for a, b in zip(g, active)]), y)
            for i in range(len(y)):
                for j in (5, 6):
                    for s in select_scales(
                        ROLES[j], q[i, j], sizes[i, j], policy, "mixed"
                    ):
                        active[i, j, s // 6 - 1] = scores[i, j, s // 6 - 1]
            fine, w2 = combine(np.stack([flatten(a, b) for a, b in zip(g, active)]), y)
            for t in (1.4, 1.6, 1.8, 2.0, 2.2, 2.5, 3.0):
                for h in (0.5, 1.0, 1.5):
                    z = np.where(
                        abs(early) >= t, early, np.where(abs(mid) >= h, mid, fine)
                    )
                    expense = (
                        (0.72 if whole == 6 else 2.7)
                        + np.mean(abs(early) < t)
                        * (8 + sum(0.45 + 0.004 * s * s for s in layout if s))
                        + 4 * np.mean((abs(early) < t) & (abs(mid) < h))
                    )
                    trials.append(
                        dict(
                            t=t,
                            h=h,
                            whole=whole,
                            layout=layout,
                            acc=quality(z, y),
                            loss=loss(z),
                            cost=float(expense),
                            heads=[w0, w1, w2],
                            bus_max=float(np.quantile(z[y == 0], 0.9)),
                            van_min=float(np.quantile(z[y == 1], 0.1)),
                        )
                    )
    short = [
        z
        for z in trials
        if z["loss"] <= min(a["loss"] for a in trials) + 0.018 and z["acc"] >= 0.83
    ]
    best = min(short, key=lambda r: r["cost"])
    print({k: v for k, v in best.items() if k != "heads"})
    Path("economy.json").write_text(json.dumps(best, indent=2))


if __name__ == "__main__":
    run()
