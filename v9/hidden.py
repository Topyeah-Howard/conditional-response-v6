"""Hold the camera still, remove both mirror assemblies, then infer their projections."""

import csv
from pathlib import Path
import cv2, numpy as np
from mirrors import simulate, Mirrors
from scene import center, render
from fleet import generate
from signals import Inverse, features, geo


def run():
    # Stronger location baseline maximizes training hits at radius 0.10.
    train = np.array(
        [
            [xy[0] if s > 0 else 1 - xy[0], xy[1]]
            for _, _, _, _, s, xy in simulate(913000, 36, 32)
            if xy is not None
        ]
    )
    grid = np.mgrid[0:1.001:0.02, 0:1.001:0.02].reshape(2, -1).T
    hits = [np.sum(((train - pt) ** 2).sum(1) <= 0.01) for pt in grid]
    fx, fy = grid[np.argmax(hits)]
    records = list(csv.DictReader(Path("results/mirrors.csv").read_text().splitlines()))
    model = Mirrors()
    inv = Inverse()
    for j, r in enumerate(records):
        if j % 2 == 0:
            if int(r["view"]) == 0:
                seed = int(r["seed"])
                v, f, m = center(generate((seed - 927000) % 3, seed)[0])
                keep = ~np.isin(m, [8, 9])
                # Retain all original vertices only to lock framing. Rasterize retained faces.
                obj = (v, f[keep], m[keep])
            a, e, q = [float(r[k]) for k in ["azimuth", "elevation", "distance_ratio"]]
            bare = (render(obj, a, e, q, size=224, rgb=False) > 0).astype("uint8")
            left, top, w, h = cv2.boundingRect(bare)
            _, info = geo(inv, features(bare))
            full = render((v, f, m), a, e, q, size=224, rgb=False)
            x, y, u, z = cv2.boundingRect(full.astype("uint8"))
        side = int(r["side"])
        px, py, vis = model.at(info["params"], side)
        nx, ny = (left + w * px - x) / u, (top + h * py - y) / z
        r.update(
            hidden_x=nx, hidden_y=ny, hidden_vis=vis, hidden_err="", fixed_grid_err=""
        )
        if int(r["visible"]):
            xy = np.array([float(r["true_x"]), float(r["true_y"])])
            r.update(
                hidden_err=np.linalg.norm(xy - [nx, ny]),
                fixed_grid_err=np.linalg.norm(xy - [fx if side > 0 else 1 - fx, fy]),
            )
    with open("results/hidden.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    for k in (
        "fixed_grid_err",
        "known_err",
        "inverse_err",
        "hidden_err",
        "best_candidate_err",
    ):
        vals = np.array([float(r[k]) for r in records if int(r["visible"])])
        print(
            k,
            len(vals),
            np.mean(vals),
            np.median(vals),
            (vals <= 0.10).sum(),
            (vals <= 0.05).sum(),
        )


if __name__ == "__main__":
    run()
