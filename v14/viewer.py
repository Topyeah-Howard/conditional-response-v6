"""Build the offline membership inspector and export one input-only recording."""

import base64
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from bench import obstruction
from memory import changes, propose_complete, remember, retrieve
from partition import build, cold
from scenes import observe


def png(img):
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    else:
        assert -1 <= img.min() and img.max() < 255
        img = (img + 1).astype(np.uint8)
    return (
        "data:image/png;base64,"
        + base64.b64encode(cv2.imencode(".png", img)[1]).decode()
    )


def export(frames, t, m, q):
    root = Path("example")
    root.mkdir(exist_ok=True)
    with open(root / "frames.csv", "w") as file:
        w = csv.writer(file)
        w.writerow(["t", "file"])
        for i, im in enumerate(frames):
            name = f"{i}.png"
            w.writerow([t[i], name])
            cv2.imwrite(str(root / name), im[:, :, ::-1])
    cv2.imwrite(str(root / "query.png"), q[:, :, ::-1])
    np.savetxt(
        root / "motion.csv", m, delimiter=",", header="t,vx,vy,vz,wx,wy,wz", comments=""
    )


def generate():
    data = {}

    def add(key, im, **maps):
        data[key] = dict(image=png(im), maps={k: png(v) for k, v in maps.items()})

    seed = 31000
    for case in ["coplanar", "hidden_edge", "twin", "normal", "colour"]:
        frames, t, m, gt, q, truth = observe(seed, case)
        s = build(frames, t, m)
        add(
            case,
            frames[0],
            Region=s["region"],
            Plane=s["layer"],
            Appearance=cold(frames[0]),
            Raw=s["raw"],
            Truth=gt,
        )
        if case == "coplanar":
            export(frames, t, m, q)
            bank = remember(s)
            altered, area = obstruction(q, seed)
            target = truth.copy()
            target[area] = truth.max() + 1
            for name, im, y in [("query", q, truth), ("changed", altered, target)]:
                r = retrieve(bank, im)
                add(
                    name,
                    im,
                    Verified=r["region"],
                    Plane=r["layer"],
                    Projected=r["unchecked"],
                    Change=changes(r),
                    Forced=propose_complete(r["region"], r["unchecked"]),
                    Appearance=cold(im),
                    Truth=y,
                )
                if name == "changed":
                    print(
                        "patch bounds", np.where(area)[1].min(), np.where(area)[0].min()
                    )
    Path("groups.html").write_text(
        Path("viewer.in").read_text().replace("__PAYLOAD__", json.dumps(data))
    )


if __name__ == "__main__":
    generate()
