"""Tune the cascade only on training-fold signals."""

import json
from pathlib import Path
import numpy as np
from fit import combine, quality


def loss(z, y):
    return float(np.logaddexp(0, z * (1 - 2 * y)).mean())


def run():
    a = np.load("folds8.npz")
    y = a["y"]
    g = a["global_"]
    r = a["roi"]
    low = a["low"]
    t = a["tiles"]
    base = np.c_[g, r, low.mean(1)]
    # Prior per symmetric position pair from out-of-fold separability.
    acc = ((t > 0) == y[:, None]).mean(0).reshape(3, 3)
    prior = np.maximum(0.02, ((acc + acc[:, ::-1]) * 0.5).ravel() - 0.5)
    # A high local response can strengthen the ranking, but can't dominate the prior.
    rank = np.argsort(
        -(np.log(prior) + 0.10 * np.minimum(abs(low), 2)), axis=1, kind="stable"
    )
    fixed = np.argsort(-prior, kind="stable")[:3]
    vals = {}
    heads = {}
    for name, x in [
        ("global", g[:, None]),
        ("base", base),
        ("fixed", np.c_[base, t[:, fixed].mean(1)]),
    ]:
        vals[name], heads[name] = combine(x, y)
    for count in [3, 6, 9]:
        z = np.take_along_axis(t, rank[:, :count], 1).mean(1)
        vals[str(count)], heads[str(count)] = combine(np.c_[base, z], y)
    for k, z in vals.items():
        print(k, quality(z, y), loss(z, y))

    def route(t0, t1, t2):
        early = abs(vals["global"]) >= t0
        no_detail = abs(vals["base"]) >= t1
        enough = abs(vals["3"]) >= t2
        z = np.where(
            early,
            vals["global"],
            np.where(no_detail, vals["base"], np.where(enough, vals["3"], vals["6"])),
        )
        counts = np.where(early | no_detail, 0, np.where(enough, 3, 6))
        # Compute proxy in milliseconds. Always confirm with end-to-end timing.
        work = 8.5 * (~early).mean() + 0.6 * counts.mean()
        return (
            z,
            work,
            dict(
                gates=[t0, t1, t2],
                accuracy=quality(z, y),
                loss=loss(z, y),
                early=float(early.mean()),
                tiles=float(counts.mean()),
                bus_max=float(np.quantile(z[y == 0], 0.90)),
                van_min=float(np.quantile(z[y == 1], 0.10)),
            ),
        )

    policy = dict(prior=prior.tolist(), fixed=fixed.tolist(), heads=heads)
    # Quality-first and faster operating points, both frozen before evaluation.
    for name, budget in [("adaptive", 0.005), ("fast", 0.02)]:
        candidates = []
        for t0 in (1.5, 1.75, 2.0, 2.25, 2.5, 3.0, 100):
            for t1 in (1.5, 1.75, 2.0, 2.5, 3.0, 100):
                for t2 in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 100):
                    z, cost, record = route(t0, t1, t2)
                    if (
                        quality(z, y) >= quality(vals["6"], y) - budget
                        and loss(z, y) <= loss(vals["6"], y) + budget * 1.5
                    ):
                        candidates.append((cost, loss(z, y), record))
        policy[name] = min(candidates, key=lambda row: row[:2])[2]
        print(name, policy[name])
    policy["cv"] = {k: quality(z, y) for k, z in vals.items()}
    Path("policy8.json").write_text(json.dumps(policy, indent=2))


if __name__ == "__main__":
    run()
