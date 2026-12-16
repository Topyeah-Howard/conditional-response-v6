"""Build an observation memory or inspect membership in a single image."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from memory import changes, propose_complete, remember, retrieve
from partition import build, cold, membership


def load(folder):
    with (folder / "frames.csv").open() as stream:
        frames = list(csv.DictReader(stream))
    with (folder / "motion.csv").open() as stream:
        samples = list(csv.DictReader(stream))
    rgb = []
    for row in frames:
        image = cv2.imread(
            str(folder / row["file"]), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
        )
        if image is None:
            raise ValueError(row["file"])
        rgb.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    return (
        rgb,
        np.array([float(r["t"]) for r in frames]),
        np.array(
            [
                [float(r[k]) for k in ["t", "vx", "vy", "vz", "wx", "wy", "wz"]]
                for r in samples
            ]
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("map", "query"))
    p.add_argument("source", type=Path)
    p.add_argument("--bank", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--point", nargs=2, type=int, metavar=("X", "Y"))
    a = p.parse_args()
    out = a.out
    if out.is_dir() and any(out.iterdir()):
        p.error("Use an empty output directory to avoid stale masks.")
    if a.action == "map":
        if a.bank:
            p.error("--bank is for query")
        s = build(*load(a.source))
        b = remember(s)
        maps = {key: s[key] for key in ("raw", "layer", "region") if key in s}
        meta = dict(status=s["status"], memory_saved=b is not None)
    else:
        im = cv2.imread(str(a.source), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if im is None:
            p.error("Cannot read RGB image")
        rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        if a.bank:
            with np.load(a.bank, allow_pickle=False) as f:
                s = retrieve(dict(f), rgb)
            meta = dict(status=s["status"], matched=s["matched"])
            if "R" in s:
                meta.update(R=s["R"].tolist(), t=s["t"].tolist())
            maps = dict(
                layer=s["layer"],
                region=s["region"],
                unchecked=s["unchecked"],
                change=changes(s),
                forced=propose_complete(s["region"], s["unchecked"]),
            )
        else:
            meta = dict(status="APPEARANCE_ONLY")
            maps = dict(appearance=cold(rgb))
    if a.point:
        meta["point"] = a.point
        selected = {k: membership(mask, *a.point) for k, mask in maps.items()}
        meta["members"] = {
            k: None if v is None else int(v.sum()) for k, v in selected.items()
        }
    out.mkdir(exist_ok=True, parents=True)
    if a.action == "map" and b is not None:
        np.savez_compressed(out / "bank.npz", **b)
    meta["coverage"] = {}
    for k, mask in maps.items():
        np.save(out / (k + ".npy"), mask)
        meta["coverage"][k] = float((mask >= 0).mean())
        if a.point and selected[k] is not None:
            if not cv2.imwrite(
                str(out / (k + "-members.png")), selected[k].astype("uint8") * 255
            ):
                raise OSError(k)
    data = json.dumps(meta, indent=2)
    (out / "status.json").write_text(data + "\n")
    print(data)


if __name__ == "__main__":
    main()
