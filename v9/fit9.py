"""Fit part-specific detail models, relationship evidence and routing heads on training IDs."""

import json, numpy as np
from pathlib import Path
from fit import linear, combine, quality
from structure import windows, relations, ROLES
from train_local import read, Segmenter, locate, crop, detail


def collect():
    train = [r for r in json.load(open("manifest.json")) if r["split"] == "train"]
    det = np.load("nodes_oof.npz")
    assert det["ids"].tolist() == [r["id"] for r in train]
    seg = Segmenter("vehicle400_0.npz")
    out = []
    for r, n in zip(train, det["nodes"]):
        rgb = read(r)
        boxes = windows(locate(seg(rgb)), n)
        out.append([detail(crop(rgb, b)) for b in boxes])
    return (
        np.array(out),
        np.array([relations(n) for n in det["nodes"]]),
        np.array([int(r["label"] == "van") for r in train]),
    )


def fit():
    X, R, y = collect()
    f = np.load("folds8.npz")
    assert np.array_equal(f["y"], y)
    old = json.load(open("policy8.json"))
    g, r, low = f["global_"], f["roi"], f["low"]
    base = np.c_[g, r, low.mean(1)]
    rank = np.argsort(
        -(np.log(old["prior"]) + 0.10 * np.minimum(abs(low), 2)), axis=1, kind="stable"
    )
    v8 = np.take_along_axis(f["tiles"], rank[:, :3], axis=1).mean(1)
    model = {}
    scores = []
    for j, k in enumerate(ROLES):
        z, model[k + "w"], model[k + "b"] = linear(X[:, j], y)
        print(k, quality(z, y))
        scores.append(z)
    part = np.stack(scores, axis=1)
    model["mean"] = R.mean(0)
    model["sd"] = np.maximum(R.std(0), 0.001)
    r, model["rw"], model["rb"] = linear((R - model["mean"]) / model["sd"], y)
    print("relations", quality(r, y))

    def old_logit(key, x):
        w = old["heads"][key]
        return w[0] + x @ w[1:]

    zg = old_logit("global", g[:, None])
    zb = old_logit("base", base)
    z8 = old_logit("3", np.c_[base, v8])
    heads = {}
    z = {}
    for count in (3, 6):
        parts = np.c_[base, part[:, :count].mean(1)]
        for name, inputs in [("parts", parts), ("graph", np.c_[parts, r])]:
            key = name + str(count)
            z[key], heads[key] = combine(inputs, y)
    z["hybrid"], heads["hybrid"] = combine(np.c_[base, v8, part[:, :3].mean(1), r], y)
    policy = dict(heads=heads)
    for key in ["adaptive", "hybrid", "fast"]:
        gates = old["fast" if key == "fast" else "adaptive"]["gates"]
        first, second = (
            (z8, z["hybrid"]) if key == "hybrid" else (z["graph3"], z["graph6"])
        )
        final = np.where(
            abs(zg) >= gates[0],
            zg,
            np.where(
                abs(zb) >= gates[1], zb, np.where(abs(first) >= gates[2], first, second)
            ),
        )
        policy[key] = dict(
            gates=gates,
            bus_max=float(np.quantile(final[y == 0], 0.9)),
            van_min=float(np.quantile(final[y == 1], 0.1)),
        )
        print(key, quality(final, y), policy[key])
    np.savez_compressed("parts9.npz", **model)
    Path("policy9.json").write_text(json.dumps(policy, indent=2))


if __name__ == "__main__":
    fit()
