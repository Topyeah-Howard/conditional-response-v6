"""Evaluate a hypothetical constant-rate camera trajectory from a single-image pose mode."""

import json, argparse
from mirrors import Mirrors


def trajectory(p, seconds, azimuth_rate=0.0, elevation_rate=0.0, distance_rate=0.0):
    model = Mirrors()
    out = []
    for t in seconds:
        point = list(p)
        for j, speed in enumerate([azimuth_rate, elevation_rate, distance_rate]):
            point[6 + j] += float(t) * speed
        if point[8] <= 0:
            raise ValueError("Camera distance must be positive")
        valid = -4 <= point[7] <= 22 and 1.1 <= point[8] <= 4.8
        out.append(
            dict(
                time_s=t,
                azimuth=point[6],
                elevation=point[7],
                distance_ratio=point[8],
                condition="within_render_range" if valid else "extrapolated",
                mirrors=model.hypotheses(point, (0, 0, 1, 1)),
            )
        )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace")
    parser.add_argument("--times", nargs="+", type=float, default=[0, 0.5, 1.0])
    parser.add_argument(
        "--rates",
        nargs=3,
        type=float,
        default=[15, 0, 0],
        metavar=("DEG_S", "ELEV_DEG_S", "LENGTHS_S"),
    )
    args = parser.parse_args()
    src = json.load(open(args.trace))
    print(
        json.dumps(
            [
                dict(
                    mode=c["mode"],
                    weight=c["relative_weight"],
                    path=trajectory(c["parameters"], args.times, *args.rates),
                )
                for c in src.get("candidates", [])
            ],
            indent=2,
        )
    )
