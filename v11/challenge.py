"""Unseen bodies with missing mirrors and a controlled range of RGB backgrounds."""

from render11 import samples
from fit_geometry import targets
from results11 import write
from joint import Joint
from foreground11 import foreground, simple_background
from segment import Segmenter
import numpy as np, cv2, time, json
from PIL import Image
from pathlib import Path


def scenes(im, tags, r):
    rng = np.random.default_rng(r["seed"] * 100 + r["view"])
    y, x = np.indices(tags.shape)
    base = rng.uniform(175, 232, 3)
    plane = base + (
        (x / 224 - 0.5)[:, :, None] * rng.uniform(-31, 31, 3)
        + (y / 224 - 0.5)[:, :, None] * rng.uniform(-30, 30, 3)
    )
    bg = cv2.resize(
        rng.integers(65, 240, (11, 14, 3), dtype="uint8"),
        (224, 224),
        interpolation=cv2.INTER_CUBIC,
    )
    noisy = np.where((tags > 0)[:, :, None], im, plane) + rng.normal(0, 2.5, im.shape)
    yield "uniform", im
    yield "gradient_noise", np.clip(noisy, 0, 255).astype("uint8")
    yield "textured", np.where((tags > 0)[:, :, None], im, bg)


def run():
    model = Joint()
    seg = Segmenter("vehicle400_0.npz")
    rows = []
    for i, (r, full, bare) in enumerate(samples("challenge")):
        if i % 100 == 0:
            print(i, flush=True)
        _, _, w, h = cv2.boundingRect((full[1] > 0).astype("uint8"))
        ref = targets(full[1])
        truth = (bare[1] > 0).astype("uint8")
        for scene, rgb in scenes(*bare, r):
            learned = seg(rgb)
            auto, route = foreground(rgb, seg)
            for key, m in [("learned", learned), ("auto", auto), ("reference", truth)]:
                try:
                    pred = model.infer(m, rgb, "fused")["candidates"][0]["mirrors"]
                except ValueError:
                    pred = None
                iou = (m & truth).sum() / (m | truth).sum()
                for j, (x, y, _, _, v) in enumerate(ref):
                    if not v:
                        continue
                    e = (
                        np.linalg.norm((np.asarray(pred[j]["xy"]) - [x, y]) / [w, h])
                        if pred
                        else None
                    )
                    rows.append(
                        dict(
                            seed=r["seed"],
                            view=r["view"],
                            scene=scene,
                            method=key,
                            route=route if key == "auto" else key,
                            side=2 * j - 1,
                            iou=iou,
                            error=e,
                            hit=int(e is not None and e <= 0.1),
                        )
                    )
    write("challenge", rows)
    summary = []
    for scene in ("uniform", "gradient_noise", "textured"):
        for method in ("learned", "auto", "reference"):
            d = [r for r in rows if r["method"] == method and r["scene"] == scene]
            summary.append(
                dict(
                    scene=scene,
                    method=method,
                    n=len(d),
                    hits=sum(r["hit"] for r in d),
                    rate=np.mean([r["hit"] for r in d]),
                    iou=np.mean([r["iou"] for r in d]),
                    plane_fraction=np.mean([r["route"] == "border_plane" for r in d]),
                )
            )
    write("challenge_summary", summary)
    choices = []
    for item in json.load(open("new11.json")):
        with Image.open(Path("new_rgb", item["id"] + ".png")) as img:
            choices.append(
                dict(
                    id=item["id"],
                    simple=int(
                        simple_background(np.asarray(img.convert("RGB"))) is not None
                    ),
                )
            )
    write("photo_background", choices)


if __name__ == "__main__":
    run()
