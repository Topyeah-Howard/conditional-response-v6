"""Condition each candidate on a hypothetical camera motion without re-searching the library."""

import argparse, json, numpy as np
from geometry10 import Completion, fourier


def paths(projection, times, rates):
    model = Completion()
    x, y, w, h = projection["frame"]
    L = projection["harmonics"]

    def prior(p, side):
        a = fourier(p, side, L) @ model.data["fourier" + str(L)]
        if side < 0:
            a[0] = 1 - a[0]
        return a

    tracks = []
    for c in projection["candidates"]:
        p0 = c["parameters"]
        out = []
        for t in times:
            p = list(p0)
            for j, r in enumerate(rates):
                p[j + 6] += t * r
            if p[8] <= 0:
                raise ValueError("Expected positive distance")
            delta = np.deg2rad(np.subtract(p[6:8], p0[6:8]))
            change = np.dot(delta, delta) + np.log(p[8] / p0[8]) ** 2
            points = []
            for node in c["mirrors"]:
                side = node["side"]
                observed = (np.asarray(node["xy"]) - [x, y]) / [w, h]
                # Anchor exactly at t=0. Decay the image-specific correction away from the observed view.
                xy = prior(p, side) + np.exp(-change) * (observed - prior(p0, side))
                points.append(dict(side=side, normalized_xy=xy.tolist()))
            out.append(
                dict(
                    time=t,
                    azimuth=p[6],
                    elevation=p[7],
                    distance_ratio=p[8],
                    extrapolated=not (-4 <= p[7] <= 22 and 1.1 <= p[8] <= 4.8),
                    mirrors=points,
                )
            )
        tracks.append(dict(mode=c["mode"], weight=c["relative_weight"], trajectory=out))
    return tracks


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace")
    p.add_argument("--times", type=float, nargs="+", default=[0, 0.5, 1])
    p.add_argument(
        "--rates",
        type=float,
        nargs=3,
        default=[20, 0, 0],
        metavar=("AZ_DEG_S", "EL_DEG_S", "LENGTHS_S"),
    )
    a = p.parse_args()
    data = json.load(open(a.trace))
    if not data.get("projection"):
        p.error(
            "No projection available. Run predict.py with --views on a valid silhouette or photograph."
        )
    print(
        json.dumps(
            paths(data["projection"], a.times, a.rates), indent=2, allow_nan=False
        )
    )
