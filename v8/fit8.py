"""Cross-fitted training signals for V8. Location-specific and pooled regressors."""

from fit import linear, folds, quality
import json, numpy as np
from pathlib import Path


def run():
    data = np.load("cache8.npz")
    train = [
        r
        for r in json.loads(Path("manifest.json").read_text())
        if r["part"] in ["train", "extra"]
    ]
    assert data["ids"].tolist() == [r["id"] for r in train]
    y = data["y"]
    assert np.array_equal(y, [int(r["label"] == "van") for r in train])
    model = {}
    signals = {}
    for key in ["global_", "roi"]:
        z, w, b = linear(data[key], y)
        model[key + "w"] = w
        model[key + "b"] = b
        signals[key] = z
        print(key, quality(z, y))
    for key in ["low", "tiles"]:
        allx = data[key]
        # Symmetric weights for left and right. Estimate one specialist per pair.
        center = allx.mean(1)
        shared = linear(center, y)
        print(key, "shared", quality(shared[0], y))
        score = np.zeros((len(y), 9))
        weight = np.zeros((9, allx.shape[2]), dtype="f")
        bias = np.zeros(9)
        for ids in [[0, 2], [1], [3, 5], [4], [6, 8], [7]]:
            mean = allx[:, ids].mean(1)
            # OOF scores for both members of each pair, with no mixing across folds.
            for tr, va in folds(y) + [(np.arange(len(y)), None)]:
                x = mean[tr]
                mu = x.mean(0)
                centered = x - mu
                K = (centered @ centered.T).astype(float)
                lam = 0.30 * np.trace(K) / len(tr)
                alpha = np.linalg.solve(
                    K + lam * np.eye(len(tr)), 2 * (y[tr] - y[tr].mean())
                )
                w = alpha.astype("f") @ centered
                b = 2 * y[tr].mean() - 1 - mu @ w
                if va is None:
                    weight[ids] = w
                    bias[ids] = b
                else:
                    for j in ids:
                        score[va, j] = allx[va, j] @ w + b
        model[key + "w"] = weight
        model[key + "b"] = bias
        signals[key] = score
        print(
            key,
            "specialists",
            quality(score.mean(1), y),
            np.round(((score > 0) == y[:, None]).mean(0), 3),
        )
        print("z mean", np.round(np.std(score, 0), 3))
    np.savez_compressed("local_weights.npz", **model)
    np.savez("folds8.npz", **signals, y=y)


if __name__ == "__main__":
    run()
