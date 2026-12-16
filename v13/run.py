"""Process a timestamped RGB sequence. The CSV files can have different sampling rates."""

import argparse, csv, json
from pathlib import Path
import cv2
import numpy as np
from spatial import infer, integrate, predict
from surfaces import consensus, shared_surfaces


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


def record(folder, out, future=None, align=False):
    rgb, t, m = load(folder)
    offset_s = None
    if align:
        from sync import offset

        offset_s = offset(rgb, t, m)
        if offset_s is None:
            state = dict(status="CLOCK_UNRESOLVED")
        else:
            m[:, 0] -= offset_s
            state = infer(rgb, t, m)
    else:
        state = infer(rgb, t, m)
    out.mkdir(exist_ok=True, parents=True)
    meta = {k: v for k, v in state.items() if not isinstance(v, np.ndarray)}
    meta["motion_clock_offset_s"] = offset_s
    meta["times"] = t.tolist()
    meta["query_time"] = future
    if state.get("accepted"):
        prediction = None
        if future is not None:
            if future <= t[-1]:
                raise ValueError("Query must follow observations")
            prediction = predict(state, integrate(np.r_[t, future], m))[:, -1]
        merged, _ = shared_surfaces(state)
        surface, planes = consensus(state)
        meta["hypotheses"] = [p.tolist() for p in planes]
        points = []
        for i, (x, y) in enumerate(state["reference"]):
            p = dict(
                u=x,
                v=y,
                domain=int(state["domain"][i]),
                merged=int(merged[i]),
                surface=int(surface[i]),
                beta=None,
                beta_min=None,
                beta_max=None,
                relative_z=None,
                z_m=None,
                query_u=None,
                query_v=None,
            )
            if state["valid"][i]:
                p.update(
                    beta=state["beta"][i],
                    beta_min=state["lo"][i],
                    beta_max=state["hi"][i],
                    relative_z=state["relative"][i],
                )
                if state["depth"] is not None:
                    p["z_m"] = state["depth"][i]
                if prediction is not None and np.isfinite(prediction[i]).all():
                    p["query_u"], p["query_v"] = prediction[i]
            points.append(p)
        meta["points"] = points
    (out / "observation.json").write_text(json.dumps(meta, indent=2, allow_nan=False))
    print(state["status"], state.get("accepted", 0), "accepted reference points")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", type=Path)
    ap.add_argument("--out", type=Path, default=Path("prediction"))
    ap.add_argument(
        "--query",
        type=float,
        help="Later time in seconds, covered by the motion stream",
    )
    ap.add_argument(
        "--align",
        action="store_true",
        help="Estimate a constant motion timestamp offset within 100 ms",
    )
    a = ap.parse_args()
    record(a.input, a.out, a.query, a.align)
