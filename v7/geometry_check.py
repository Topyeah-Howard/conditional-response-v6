"""Test 300 views of 30 held-out simulated bodies with and without column occlusion."""

import csv, json
import numpy as np
from signals import geo, Inverse, features, project, iou, frame
from vehicle import examples


def run():
    inv = Inverse()
    rows = []
    for i, seed, _, case, mask, target, novel in examples("test"):
        _, info = geo(inv, features(mask))
        p = np.asarray(info["params"])
        yaw = abs((p[6] - target[6] + 180) % 360 - 180)
        other = np.mean(
            [iou(project(p, d), frame(truth)) for d, truth in zip([35, -35], novel)]
        )
        rows.append(
            dict(
                i=i,
                body=int(seed),
                case=case,
                rendered=info["n"],
                visible_iou=info["fit"],
                yaw_error_deg=yaw,
                novel_iou=other,
            )
        )
    with open("results/simulation.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=rows[0].keys())
        wr.writeheader()
        wr.writerows(rows)
    for case in ["full", "partial"]:
        a = [r for r in rows if r["case"] == case]
        print(
            case,
            len(a),
            {
                k: np.mean([r[k] for r in a])
                for k in ["rendered", "novel_iou", "yaw_error_deg"]
            },
        )


if __name__ == "__main__":
    run()
