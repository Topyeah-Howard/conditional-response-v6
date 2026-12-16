"""Extract only training data. Wheel proposals are out of fold."""

import json, numpy as np
from precision import Proposals, ROLES, SCALES, descriptor
from train_local import read, Segmenter, locate, crop


def build():
    rows = [
        r for r in json.load(open("manifest.json")) if r["part"] in ("train", "extra")
    ]
    oof = np.load("nodes_oof.npz")
    assert oof["ids"].tolist() == [r["id"] for r in rows]
    prop = Proposals()
    seg = Segmenter("vehicle400_0.npz")
    data = np.lib.format.open_memmap(
        "features10.npy",
        "w+",
        dtype="float32",
        shape=(len(rows), len(ROLES), len(SCALES), len(descriptor(read(rows[0]), 6))),
    )
    q = []
    sizes = []
    for i, r in enumerate(rows):
        im = read(r)
        m = (seg(im) > 0).astype("uint8")
        rect = locate(m)
        anchors = (
            prop.body(im, m, rect) + prop.detail(im, m, rect, oof["nodes"][i, 0])[0]
        )
        q.append([v for _, v in anchors])
        sizes.append([min(u - x, v - y) for (x, y, u, v), _ in anchors])
        for j, (b, _) in enumerate(anchors):
            for k, s in enumerate(SCALES):
                data[i, j, k] = descriptor(crop(im, b), s)
        if i % 100 == 0:
            print("train", i, flush=True)
    data.flush()
    np.savez(
        "quality10.npz", q=q, sizes=sizes, y=[int(r["label"] == "van") for r in rows]
    )


if __name__ == "__main__":
    build()
