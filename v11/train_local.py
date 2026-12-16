"""Build training inputs once. Never read evaluation pixels during fitting."""

import json, numpy as np
from pathlib import Path
from PIL import Image
from local import Segmenter, overview, preview, boxes, locate, crop, detail


def read(r):
    with Image.open(Path("rgb", r["id"] + ".png")) as p:
        return np.asarray(p.convert("RGB"))


def run():
    rows = [
        r
        for r in json.loads(Path("manifest.json").read_text())
        if r["part"] in ("train", "extra")
    ]
    assert len(rows) == len(set(r["id"] for r in rows)) == 600
    seg = Segmenter("vehicle400_0.npz")
    out = []
    for i, r in enumerate(rows):
        rgb = read(r)
        m = seg(rgb)
        rect = locate(m)
        obj = crop(rgb, rect)
        out.append(
            dict(
                global_=overview(rgb),
                roi=overview(obj),
                low=preview(obj),
                tiles=np.stack([detail(crop(rgb, b)) for b in boxes(rect)]),
            )
        )
        if i % 100 == 0:
            print("training features", i, flush=True)
    np.savez(
        "cache8.npz",
        ids=[r["id"] for r in rows],
        y=[int(r["label"] == "van") for r in rows],
        **{k: np.stack([a[k] for a in out]) for k in out[0]},
    )


if __name__ == "__main__":
    run()
