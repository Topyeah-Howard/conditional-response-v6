"""Offline inspection of individual images and measured outcomes."""

import cv2, numpy as np, json, base64
from pathlib import Path
from render11 import samples, gap
from relations import Observations
from results11 import read


def encode(im):
    ok, buf = cv2.imencode(
        ".webp", cv2.cvtColor(im, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_WEBP_QUALITY, 87]
    )
    assert ok
    return "data:image/webp;base64," + base64.b64encode(buf).decode()


def build():
    obs = Observations()
    d = {
        (int(r["seed"]), int(r["view"]), r["condition"], r["method"], int(r["side"])): r
        for r in read("geometry")
    }
    modes = ["V10", "outline", "cues", "relations", "fused", "misaligned"]
    shots = []
    for r, full, bare in samples("test"):
        seed, i = r["seed"], r["view"]
        s = dict(r, points=[], images=[], anchors=[])
        hidden = (bare[1] > 0).astype("uint8")
        for im, m in [
            (full[0], (full[1] > 0).astype("uint8")),
            (bare[0], hidden),
            gap(bare[0], hidden, r),
        ]:
            s["images"].append(encode(im))
            o = obs.measure(im, m)
            x, y, w, h = o["frame"]
            xy = np.vstack([o["wheels"][:, 1:3], o["glass"][:2]]) * [w, h] + [x, y]
            s["anchors"].append(xy.round(2).tolist())
        for side in (-1, 1):
            a = d[seed, i, "full", "V10", side]
            if not int(a["visible"]):
                continue

            def pt(c, k):
                v = d[seed, i, c, k, side]
                return [
                    round(float(v[b] or 0), 7)
                    for b in ["x", "y", "err", "width", "height", "score"]
                ]

            s["points"].append(
                dict(
                    side=side,
                    truth=[float(a["truth_x"]), float(a["truth_y"])],
                    pred=[
                        [pt(c, k) for k in modes] for c in ["full", "removed", "gap"]
                    ],
                )
            )
        shots.append(s)
    data = dict(
        background=read("deployment_summary"),
        metrics=read("summary"),
        geo=read("geometry_summary"),
        rout=read("routing"),
        shots=shots,
    )
    Path("comparison.html").write_text(
        Path("viewer.in")
        .read_text()
        .replace("___DATA___", json.dumps(data, separators=(",", ":")))
    )


if __name__ == "__main__":
    build()
