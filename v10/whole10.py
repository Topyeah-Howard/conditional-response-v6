"""Train two views of the complete scene for the first routing decision."""

from precision import descriptor
from train_local import read
from fit import linear, combine
import json, numpy as np


def train():
    rows = [
        r for r in json.load(open("manifest.json")) if r["part"] in ("train", "extra")
    ]
    data = np.load("folds8.npz")
    y = data["y"]
    z = []
    params = {}
    for s in (6, 18):
        x = np.stack([descriptor(read(r), s) for r in rows])
        pred, params["w" + str(s)], params["b" + str(s)] = linear(x, y)
        z.append(pred)
    out = np.stack(z, axis=1)
    np.savez("scene10.npz", **params, scores=out)
    print("scene", ((combine(out, y)[0] > 0) == y).mean())


if __name__ == "__main__":
    train()
