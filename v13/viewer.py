"""Build the offline demo. The replay contains simulation labels only for inspection."""

from pathlib import Path
import base64, json, cv2, numpy as np
from surface_check import geometry
from simulate import render, motion_stream, T, FUTURE
from spatial import infer, integrate, predict
from surfaces import consensus, shared_surfaces
from evaluate import labels


def build(seed, case, demo=False):
    model, mode = geometry(seed, case)
    views = [render(model, t, mode) for t in [*T, FUTURE]]
    frames = [v[0] for v in views[:-1]]
    m = motion_stream(mode)
    s = infer(frames, T, m)
    if demo:
        root = Path("example")
        root.mkdir(exist_ok=True)
        rows = ["t,file"]
        for i, (t, img) in enumerate(zip(T, frames)):
            name = f"frame{i}.png"
            assert cv2.imwrite(str(root / name), img[:, :, ::-1])
            rows.append(f"{t},{name}")
        (root / "frames.csv").write_text("\n".join(rows) + "\n")
        np.savetxt(
            root / "motion.csv",
            m,
            header="t,vx,vy,vz,wx,wy,wz",
            delimiter=",",
            comments="",
        )
    images = [
        "data:image/jpeg;base64,"
        + base64.b64encode(
            cv2.imencode(".jpg", v[0][:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 86])[1]
        ).decode()
        for v in views
    ]
    ids = s["valid"]
    future = integrate(np.r_[T, FUTURE], m)
    uv = predict(s, future)[ids]
    xy = s["reference"][ids]
    true = labels(xy, views[0][1])
    q = np.column_stack((xy, np.ones(len(xy))))
    z = s["depth"][ids]
    points = np.column_stack(((xy - s["center"]) * z[:, None] / s["focal_px"], z))
    truth = np.einsum("nij,nj->ni", views[-1][2][true], q)
    truth = truth[:, :2] / truth[:, 2:]
    visible = (
        (truth >= 0).all(1)
        & (truth < [319, 223]).all(1)
        & (labels(truth, views[-1][1]) == true)
    )
    domains = np.array(
        [s["domain"][ids], shared_surfaces(s)[0][ids], consensus(s)[0][ids], true]
    )
    return dict(
        seed=seed,
        imgs=images,
        xyz=points.round(4).tolist(),
        projected=uv.transpose(1, 0, 2).round(3).tolist(),
        visible=visible.tolist(),
        groups=domains.tolist(),
        f=round(s["focal_px"], 2),
        times=np.r_[T, FUTURE].tolist(),
        delta=round(
            float(np.median(np.linalg.norm(uv[visible, -1] - truth[visible], axis=1))),
            3,
        ),
    )


if __name__ == "__main__":
    data = [
        build(13001, "original", True),
        build(26001, "fresh"),
        build(23001, "coplanar"),
    ]
    Path("space.html").write_text(
        Path("viewer.in")
        .read_text()
        .replace(
            "INSERT_DATA", json.dumps(data, separators=(",", ":"), allow_nan=False)
        )
    )
