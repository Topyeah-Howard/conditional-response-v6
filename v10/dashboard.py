"""Build a self-contained viewer of the paired contour experiments."""

import numpy as np, cv2, csv, json, base64
from pathlib import Path
from geometry_test import obstruct
from scene import render, center
from fleet import generate


def encode(gray):
    ok, b = cv2.imencode(".png", gray * 255, [cv2.IMWRITE_PNG_COMPRESSION, 7])
    assert ok
    return "data:image/png;base64," + base64.b64encode(b).decode()


def read(k):
    return list(csv.DictReader(Path("results/" + k + ".csv").read_text().splitlines()))


def shots():
    rows = read("geometry")
    d = {
        (int(r["seed"]), int(r["view"]), r["condition"], r["method"], int(r["side"])): r
        for r in rows
        if r["group"] == "unseen"
    }
    samples = []
    for seed in range(1086000, 1086024):
        v, f, m = center(generate((seed - 1086000) % 3, seed)[0])
        keep = ~np.isin(m, [8, 9])
        for i in range(24):
            r = d[seed, i, "full", "v9", -1]
            a, e, q = [float(r[k]) for k in ("azimuth", "elevation", "q")]

            def mask(b):
                return (render(b, a, e, q, size=224, rgb=False) > 0).astype("uint8")

            full = mask((v, f, m))
            hidden = mask((v, f[keep], m[keep]))
            obj = dict(
                seed=seed,
                view=i,
                a=a,
                e=e,
                q=q,
                images=[encode(z) for z in [full, hidden, obstruct(hidden, seed, i)]],
                points=[],
            )
            for s in (-1, 1):
                if not int(d[seed, i, "full", "v9", s]["visible"]):
                    continue

                def node(c, k):
                    r = d[seed, i, c, k, s]
                    return [round(float(r[x]), 9) for x in ("x", "y", "error")]

                r = d[seed, i, "full", "v9", s]
                obj["points"].append(
                    dict(
                        side=s,
                        truth=[float(r["truth_x"]), float(r["truth_y"])],
                        pred=[
                            [node(c, k) for k in ("v9", "coarse", "fine", "adaptive")]
                            for c in ("full", "removed", "gap")
                        ],
                    )
                )
            samples.append(obj)
    return samples


def build():
    data = dict(
        shots=shots(),
        metrics=read("summary"),
        geo=read("geometry_summary"),
        rout=read("routing"),
    )
    Path("comparison.html").write_text(
        Path("viewer.in")
        .read_text()
        .replace("___DATA___", json.dumps(data, separators=(",", ":")))
    )


if __name__ == "__main__":
    build()
