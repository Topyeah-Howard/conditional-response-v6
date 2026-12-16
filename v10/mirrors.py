"""Continuous, periodic response of each side mirror to viewing conditions."""

from pathlib import Path
import numpy as np


def basis(p, side):
    L, W, a, e, q = p[0], p[1], p[6], p[7], p[8]
    phase = np.deg2rad(a * side) * np.arange(1, 13)
    angles = np.r_[1, np.cos(phase), np.sin(phase)]
    context = np.array([1, (L - 3), W - 0.8, np.deg2rad(e) * 3, 1 / max(q, 0.6) - 0.45])
    return np.outer(angles, context).ravel()


class Mirrors:
    def __init__(self):
        self.w = dict(np.load(Path(__file__).with_name("mirror9.npz")))

    def at(self, p, side):
        x = basis(p, side)
        xy = np.clip(x @ self.w["position"], 0, 1)
        return np.array(
            [
                xy[0] if side > 0 else 1 - xy[0],
                xy[1],
                np.clip(x @ self.w["visible"], 0, 1),
            ]
        )

    def hypotheses(self, p, frame):
        x, y, w, h = frame
        out = []
        for side in [-1, 1]:
            a, b, v = self.at(p, side)
            out.append(
                dict(
                    side=side,
                    xy=[float(x + w * a), float(y + h * b)],
                    visibility_score=float(v),
                    source="projected_prior",
                )
            )
        return out


def simulate(start, count, views):
    from fleet import generate
    from scene import render, center

    rng = np.random.default_rng(start)
    for j in range(count):
        seed = start + j
        obj, meta = generate(j % 3, seed)
        v, f, m = obj
        # Use the material and model-space side of each mirror face. Raster depth
        # resolves occlusion before the evaluation target is measured.
        ids = np.where(np.isin(m, [8, 9]), 2 + (v[f[:, 0], 1] > 0).astype(int), 1)
        tagged = center((v, f, ids))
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
            pix = render(tagged, a, e, q, size=224, rgb=False)
            mask = (pix > 0).astype("uint8")
            y, x = np.where(mask)
            for side in [-1, 1]:
                t, s = np.where(pix == (2 if side < 0 else 3))
                xy = None
                if len(s) >= 6:
                    xy = [
                        (s.mean() - x.min() + 0.5) / (np.ptp(x) + 1),
                        (t.mean() - y.min() + 0.5) / (np.ptp(y) + 1),
                    ]
                yield seed, i, mask, p, side, xy


def run():
    import csv
    from signals import Inverse, geo, features

    X = []
    Y = []
    V = []
    for _, _, _, p, s, xy in simulate(913000, 36, 32):
        X.append(basis(p, s))
        V.append(int(xy is not None))
        Y.append([xy[0] if s > 0 else 1 - xy[0], xy[1]] if xy is not None else [0, 0])
    X, Y, V = map(np.asarray, (X, Y, V))
    keep = V > 0

    def ridge(x, y):
        return np.linalg.solve(x.T @ x + np.eye(x.shape[1]) * 0.24, x.T @ y)

    np.savez(
        "mirror9.npz",
        position=ridge(X[keep], Y[keep]),
        visible=ridge(X, V),
        fixed=Y[keep].mean(0),
    )
    model = Mirrors()
    inv = Inverse()
    rows = []
    for seed, i, mask, p, s, xy in simulate(927000, 18, 24):
        if s < 0:
            _, info = geo(inv, features(mask), True)
        hyp = info["params"]
        a = model.at(p, s)
        b = model.at(hyp, s)
        fixed = model.w["fixed"].copy()
        if s < 0:
            fixed[0] = 1 - fixed[0]

        def err(pred):
            return (
                float(np.linalg.norm(np.array(pred[:2]) - xy)) if xy is not None else ""
            )

        rows.append(
            dict(
                seed=seed,
                view=i,
                side=s,
                azimuth=p[6],
                elevation=p[7],
                distance_ratio=p[8],
                estimated_azimuth=hyp[6],
                visible=int(xy is not None),
                true_x=xy[0] if xy else "",
                true_y=xy[1] if xy else "",
                pred_x=b[0],
                pred_y=b[1],
                fixed_err=err(fixed),
                known_err=err(a),
                inverse_err=err(b),
                best_candidate_err=min(
                    err(model.at(c["parameters"], s)) for c in info["candidates"]
                ),
                known_vis=a[2],
                inverse_vis=b[2],
            )
        )
    with open("results/mirrors.csv", "w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for k in ("fixed_err", "known_err", "inverse_err", "best_candidate_err"):
        vals = [r[k] for r in rows if r["visible"]]
        print(
            k, len(vals), np.mean(vals), np.median(vals), np.mean(np.array(vals) <= 0.1)
        )


if __name__ == "__main__":
    run()
