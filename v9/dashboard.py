"""Assemble an offline experiment viewer from measurements and procedural meshes."""

from pathlib import Path
import json, csv, base64, numpy as np, cv2
from scene import render, center
from fleet import generate


def encode(rgb):
    ok, buf = cv2.imencode(".webp", rgb[:, :, ::-1], [cv2.IMWRITE_WEBP_QUALITY, 85])
    assert ok
    return "data:image/webp;base64," + base64.b64encode(buf).decode()


def build():
    rows = list(csv.DictReader(Path("results/hidden.csv").read_text().splitlines()))
    shots = []
    for n in range(0, len(rows), 2):
        r = rows[n]
        if int(r["view"]) == 0:
            seed = int(r["seed"])
            v, f, m = center(generate((seed - 927000) % 3, seed)[0])
            keep = ~np.isin(m, [8, 9])
        a, e, q = [float(r[k]) for k in ["azimuth", "elevation", "distance_ratio"]]
        rgb, ids, *_ = render((v, f, m), a, e, q, size=224)
        x, y, w, h = cv2.boundingRect(ids.astype("uint8"))
        bare = render((v, f[keep], m[keep]), a, e, q, size=224, rgb=False)
        blank = np.where(
            bare[:, :, None] > 0,
            np.array([40, 68, 87], dtype="uint8"),
            np.array([244, 247, 251], dtype="uint8"),
        )
        points = []
        for item in rows[n : n + 2]:
            if not int(item["visible"]):
                continue

            def pt(prefix):
                return [
                    round(x + float(item[prefix + "_x"]) * w, 2),
                    round(y + float(item[prefix + "_y"]) * h, 2),
                ]

            points.append(
                dict(
                    side=int(item["side"]),
                    truth=pt("true"),
                    full=pt("pred"),
                    hidden=pt("hidden"),
                    err=float(item["hidden_err"]),
                    original=float(item["inverse_err"]),
                )
            )
        shots.append(
            dict(
                seed=seed,
                view=int(r["view"]),
                a=a,
                e=e,
                q=q,
                points=points,
                full=encode(rgb),
                hidden=encode(blank),
            )
        )
    metrics = list(csv.DictReader(Path("results/summary.csv").read_text().splitlines()))
    Path("comparison.html").write_text(
        Path("viewer.in")
        .read_text()
        .replace(
            "___DATA___",
            json.dumps(dict(metrics=metrics, shots=shots), separators=(",", ":")),
        )
    )


if __name__ == "__main__":
    build()
