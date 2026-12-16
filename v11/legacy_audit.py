"""Replay earlier missing-assembly tests. Hold the original targets and camera fixed."""

import numpy as np, cv2
from fleet import generate
from scene import center, render
from geometry10 import Completion
from mirrors import Mirrors
from signals import Inverse, geo, features
from fit_geometry import targets
from results11 import write


def run():
    v10 = Completion()
    v9 = Mirrors()
    inv = Inverse()
    rows = []
    for name, start, n in [("V9", 927000, 18), ("V10", 1086000, 24)]:
        rng = np.random.default_rng(start)
        for j in range(n):
            obj, meta = generate(j % 3, start + j)
            v, f, m = center(obj)
            old = np.isin(m, [8, 9])
            new = meta["part_tags"] >= 20
            ids = np.where(old, 3 + (v[f[:, 0], 1] > 0).astype(int), 1)
            for i in range(24):
                a = (i + rng.random()) * 15 - 180
                e = rng.uniform(-4, 22)
                q = rng.uniform(1.1, 4.8)
                ref = render((v, f, ids), a, e, q, size=224, rgb=False)
                _, _, W, H = cv2.boundingRect((ref > 0).astype("uint8"))
                masks = [
                    (
                        render((v, f[~drop], m[~drop]), a, e, q, size=224, rgb=False)
                        > 0
                    ).astype("uint8")
                    for drop in (old, new)
                ]
                preds = []
                for mask in masks:
                    if name == "V10":
                        preds.append(v10.infer(mask)["candidates"][0]["mirrors"])
                    else:
                        _, d = geo(inv, features(mask))
                        preds.append(v9.hypotheses(d["params"], cv2.boundingRect(mask)))
                for side, (x, y, _, _, visible) in enumerate(targets(ref)):
                    if not visible:
                        continue
                    errors = [
                        np.linalg.norm((np.array(p[side]["xy"]) - [x, y]) / [W, H])
                        for p in preds
                    ]
                    rows.append(
                        dict(
                            version=name,
                            seed=start + j,
                            view=i,
                            side=side * 2 - 1,
                            leftover_pixels=int((masks[0] != masks[1]).sum()),
                            legacy_error=errors[0],
                            clean_error=errors[1],
                        )
                    )
    write("legacy_points", rows)
    out = []
    for name in ("V9", "V10"):
        d = [r for r in rows if r["version"] == name]
        out.append(
            dict(
                version=name,
                eligible=len(d),
                affected=sum(r["leftover_pixels"] > 0 for r in d),
                legacy_hits=sum(r["legacy_error"] <= 0.1 for r in d),
                clean_hits=sum(r["clean_error"] <= 0.1 for r in d),
            )
        )
    write("legacy_audit", out)


if __name__ == "__main__":
    run()
