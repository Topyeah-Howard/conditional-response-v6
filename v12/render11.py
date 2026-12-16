"""Cache paired rendered observations with face tags kept separate for supervision and scoring."""

from pathlib import Path
import cv2, numpy as np, json, zipfile
from scene import render, center
from fleet import generate

SPLITS = {
    "train": (1013000, 54, 36),
    "test": (1160000, 24, 24),
    "challenge": (1219000, 18, 24),
}


def build(split):
    start, count, views = SPLITS[split]
    rng = np.random.default_rng(start)
    style = np.random.default_rng(start + 922)
    records = []
    with zipfile.ZipFile("renders_" + split + ".zip", "w") as z:
        for j in range(count):
            seed = start + j
            obj, meta = generate(j % 3, seed)
            v, f, m = center(obj)
            mirror = meta["part_tags"] >= 20
            assert not np.any(np.isin(m[~mirror], [8, 9]))
            if j % 3 != 1:
                assert np.any(m[mirror] == 7)
            keep = ~mirror
            labels = np.maximum(meta["part_tags"], 1)
            labels[m == 2] = 2
            labels[mirror] = meta["part_tags"][mirror] - 17
            for i in range(views):
                a = (i + rng.random()) * 360 / views - 180
                e = rng.uniform(-4, 22)
                q = rng.uniform(1.1, 4.8)
                paint = int(style.integers(5))
                light = style.uniform(0.7, 1.12)
                key = f"{seed}_{i}"
                records.append(
                    dict(
                        key=key,
                        seed=seed,
                        view=i,
                        a=a,
                        e=e,
                        q=q,
                        lh=meta["length"] / meta["height"],
                        wh=meta["width"] / meta["height"],
                    )
                )
                for suffix, sub in [("full", slice(None)), ("removed", keep)]:
                    rgb, tags = render(
                        (v, f[sub], m[sub]),
                        a,
                        e,
                        q,
                        size=224,
                        paint=paint,
                        light=light,
                        tags=labels[sub],
                    )
                    if suffix == "removed":
                        assert not np.isin(tags, [3, 4, 20, 21]).any()
                    ok, data = cv2.imencode(
                        ".png", np.dstack([rgb, tags]), [cv2.IMWRITE_PNG_COMPRESSION, 1]
                    )
                    assert ok
                    z.writestr(key + suffix, data.tobytes())
            if j % 6 == 0:
                print(split, j, flush=True)
        z.writestr("manifest", json.dumps(records))


def samples(split):
    with zipfile.ZipFile("renders_" + split + ".zip") as z:
        for r in json.loads(z.read("manifest")):

            def show(s):
                a = cv2.imdecode(
                    np.frombuffer(z.read(r["key"] + s), np.uint8), cv2.IMREAD_UNCHANGED
                )
                return a[:, :, :3].copy(), a[:, :, 3].copy()

            yield r, show("full"), show("removed")


def gap(rgb, mask, r):
    x, y, w, h = cv2.boundingRect(mask)
    l = x + int(
        np.random.default_rng(r["seed"] * 100 + r["view"]).uniform(0.08, 0.77) * w
    )
    out = rgb.copy()
    m = mask.copy()
    out[:, l : l + round(0.15 * w)] = [244, 247, 251]
    m[:, l : l + round(0.15 * w)] = 0
    return out, m


if __name__ == "__main__":
    for split in SPLITS:
        build(split)
