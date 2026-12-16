from signals import Inverse, regions, features, detailed, outline, visual, geo, SCALES
import numpy as np
from segment import Segmenter
from pathlib import Path
import json
from PIL import Image


def read(r):
    with Image.open(Path("rgb") / (r["id"] + ".png")) as f:
        return np.asarray(f.convert("RGB"))


def run():
    data = [
        r for r in json.load(open("manifest.json")) if r["part"] in ["train", "extra"]
    ]
    inv = Inverse()
    seg = Segmenter("vehicle400_0.npz")
    records = []
    for i, r in enumerate(data):
        a = read(r)
        m = seg(a)
        crops = regions(a, m)
        mf = features(m)
        row = dict(shape=detailed(mf[0], outline(m)), geo=geo(inv, mf)[0])
        for s in SCALES:
            row[str(s)] = visual(crops, s)
        records.append(row)
        if i % 100 == 0:
            print(i, flush=True)
    np.savez(
        "train_cache.npz",
        ids=[r["id"] for r in data],
        y=[int(r["label"] == "van") for r in data],
        **{k: np.stack([r[k] for r in records]) for k in records[0]},
    )


if __name__ == "__main__":
    run()
