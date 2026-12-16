"""Learn a discrete precision range for each role and choose a sequential computation budget."""

import json, csv, numpy as np
from pathlib import Path
from precision import ROLES, SCALES, select_scales, flatten
from fit import combine, quality


def run():
    d = np.load("folds10.npz")
    g = np.load("scene10.npz")["scores"]
    y, z, q, sizes = [d[k] for k in ("y", "z", "q", "sizes")]
    policy = dict(roles={}, heads={}, gates={})
    records = []
    for j, role in enumerate(ROLES):
        x = z[:, 3:5].mean(1) if j in (3, 4) else z[:, j]
        scores = np.stack([combine(x[:, k : k + 1], y)[0] for k in range(3)])
        loss = np.logaddexp(0, (1 - 2 * y) * scores)
        best = loss.mean(1).argmin()
        tol = (loss - loss[best]).std(1, ddof=1) / np.sqrt(len(y))
        accept = loss.mean(1) <= loss.mean(1)[best] + tol
        for k, s in enumerate(SCALES):
            r = scores[k]
            records.append(
                dict(
                    role=role,
                    S=s,
                    bus_recall=np.mean(r[y == 0] <= 0),
                    van_as_bus=np.mean(r[y == 1] <= 0),
                    accuracy=quality(r, y),
                    loss=loss[k].mean(),
                    paired_se=tol[k],
                    accepted=int(accept[k]),
                )
            )
        minimum = [0, 0.18, 0.18, 0.18, 0.18, 0.38, 0.20][j]
        strong = [0.72, 0.72, 0.72, 0.72, 0.72, 0.65, 0.27][j]
        policy["roles"][role] = dict(
            accepted=[s for s, a in zip(SCALES, accept) if a],
            minimum=minimum,
            strong=strong,
        )
    with open("results/precision.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)

    def fit(name, x):
        o, policy["heads"][name] = combine(x, y)
        print(name, quality(o, y), np.logaddexp(0, (1 - 2 * y) * o).mean())
        return o

    early = fit("scene", g)
    for mode in ("s6", "s12", "s18", "ungated", "mixed"):
        matrix = np.zeros_like(z)
        units = np.zeros(q.shape)
        for i in range(len(y)):
            for j, role in enumerate(ROLES):
                for s in select_scales(role, q[i, j], sizes[i, j], policy, mode):
                    k = SCALES.index(s)
                    matrix[i, j, k] = z[i, j, k]
                    units[i, j] += s * s
        full = fit(mode, np.stack([flatten(a, b) for a, b in zip(g, matrix)]))
    matrix[:, 5:] = 0
    mid = fit("body", np.stack([flatten(a, b) for a, b in zip(g, matrix)]))
    trials = []
    for t in [1.3, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.5, 4.0, 100.0]:
        for h in [0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 100.0]:
            skip = abs(early) >= t
            detail = (~skip) & (abs(mid) < h)
            final = np.where(skip, early, np.where(detail, full, mid))
            work = (
                8 * (~skip).mean()
                + 2 * detail.mean()
                + 0.004
                * np.mean(units[:, :5].sum(1) * (~skip) + units[:, 5:].sum(1) * detail)
            )
            trials.append(
                dict(
                    gates=[t, h],
                    work=work,
                    accuracy=quality(final, y),
                    loss=float(np.logaddexp(0, (1 - 2 * y) * final).mean()),
                    scene_exits=skip.mean(),
                    refined=detail.mean(),
                    bus_max=np.quantile(final[y == 0], 0.90),
                    van_min=np.quantile(final[y == 1], 0.10),
                )
            )
    for key, slack in [("adaptive", 0.005), ("fast", 0.02)]:
        best = min(t["loss"] for t in trials)
        short = [t for t in trials if t["loss"] <= best + slack]
        policy["gates"][key] = min(
            (
                t
                for t in short
                if t["accuracy"] >= max(a["accuracy"] for a in short) - slack
            ),
            key=lambda t: t["work"],
        )
        print(key, policy["gates"][key])
    Path("policy10.json").write_text(json.dumps(policy, indent=2))


if __name__ == "__main__":
    run()
