"""Cross-fitted real-photo heads. All labels and photographs come from the training partition."""

import numpy as np, json
from pathlib import Path
from response11 import Joint, measure, needs_detail
from train_local import read, locate, Segmenter
from fit import folds, combine, quality


def ridge(x, y, keep):
    # Normalize within each fold. Hyperparameters are shared across channels.
    out = np.zeros(len(y))
    for tr, va in folds(y) + [(np.arange(len(y)), None)]:
        tr = tr[keep[tr]]
        mu = x[tr].mean(0)
        sd = np.maximum(x[tr].std(0), 0.01)
        a = np.clip((x - mu) / sd, -4, 4)
        mat = a[tr] @ a[tr].T
        coef = np.linalg.solve(
            mat + np.eye(len(tr)) * 2 * np.trace(mat) / len(tr),
            2 * (y[tr] - y[tr].mean()),
        )
        w = a[tr].T @ coef
        bias = 2 * y[tr].mean() - 1
        if va is not None:
            out[va] = a[va] @ w + bias
    out[~keep] = 0
    return out, dict(mu=mu, sd=sd, w=w, b=bias)


def train():
    rows = [
        r for r in json.load(open("manifest.json")) if r["part"] in ("train", "extra")
    ]
    nodes = np.load("nodes_oof.npz")
    assert nodes["ids"].tolist() == [r["id"] for r in rows]
    m = Joint()
    seg = Segmenter("vehicle400_0.npz")
    obs = []
    for i, row in enumerate(rows):
        im = read(row)
        mask = seg(im)
        obs.append(measure(m, im, mask, locate(mask), nodes["nodes"][i, [0, 2]]))
        if i % 100 == 0:
            print("train", i, flush=True)
    keep = np.array([a is not None for a in obs])
    template = next(a for a in obs if a)
    data = np.load("folds10.npz")
    z = data["z"]
    y = data["y"]
    assert np.array_equal(y, [int(r["label"] == "van") for r in rows])
    g = np.load("scene10.npz")["scores"]
    weights = {}
    channels = []
    for name in ["base", "signal"]:
        X = np.array(
            [r[name] if r else np.zeros_like(template[name]) for r in obs], float
        )
        out, p = ridge(X, y, keep)
        weights.update({name + k: v for k, v in p.items()})
        channels.append(out)
        print(name, quality(out, y))
    np.savez("channels11.npz", **weights)
    heads = {}
    scores = {}
    routes = {}

    def fit(name, x):
        scores[name], heads[name] = combine(x, y)
        print(name, quality(scores[name], y))

    fit("scene", g)
    body = np.c_[g, z[:, 0, 2], z[:, 1, 1], z[:, 2, 1], z[:, 3:5, 0].mean(1)]
    fit("body", body)
    for i, k in enumerate(["plain", "cues", "relations"]):
        a = np.column_stack([body, *channels[:i]])
        fit(k, a)
        fit(k + "_high", np.c_[a, z[:, 1, 2], z[:, 3:5, 2].mean(1)])
    early = abs(scores["scene"]) >= 2.0
    easy = abs(scores["body"]) >= 1.6
    for mode in ("plain", "cues", "relations", "adaptive"):
        k = "relations" if mode == "adaptive" else mode
        high = (
            np.array(
                [
                    needs_detail(z0, r["check"] if r else None)
                    for z0, r in zip(scores[k], obs)
                ]
            )
            if mode == "adaptive"
            else np.ones(len(y), bool)
        )
        final = np.where(
            early,
            scores["scene"],
            np.where(
                easy, scores["body"], np.where(high, scores[k + "_high"], scores[k])
            ),
        )
        routes[mode] = dict(
            bus_max=float(np.quantile(final[y == 0], 0.90)),
            van_min=float(np.quantile(final[y == 1], 0.10)),
        )
        print(mode, "routed", quality(final, y), np.sum(~early & ~easy & high))
    Path("policy11.json").write_text(
        json.dumps(
            dict(routes=routes, heads=heads, scene_gate=2.0, body_gate=1.6), indent=2
        )
    )


if __name__ == "__main__":
    train()
