"""RGB-only projection audit for the default V11 estimator on all 42 evaluation bodies."""

from render11 import samples, gap
from fit_geometry import targets
from results11 import write
from joint import Joint
from foreground11 import foreground, simple_background
from challenge import scenes
from segment import Segmenter
import numpy as np, cv2


def run():
    model = Joint()
    seg = Segmenter("vehicle400_0.npz")
    rows = []
    for group in ["challenge", "test"]:
        for i, (r, full, bare) in enumerate(samples(group)):
            if i % 150 == 0:
                print(group, i, flush=True)
            orig = (full[1] > 0).astype("uint8")
            _, _, w, h = cv2.boundingRect(orig)
            ref = targets(full[1])
            truth = (bare[1] > 0).astype("uint8")
            cases = (
                [(key, rgb, truth) for key, rgb in scenes(*bare, r)]
                if group == "challenge"
                else [
                    ("full", full[0], orig),
                    ("removed", bare[0], truth),
                    ("gap", *gap(bare[0], truth, r)),
                ]
            )
            for scene, rgb, t in cases:
                learned = seg(rgb)
                auto = simple_background(rgb)
                route = "learned" if auto is None else "border_plane"
                if auto is None:
                    auto = learned
                cache = {}
                for key, m in [("learned", learned), ("auto", auto), ("reference", t)]:
                    if id(m) not in cache:
                        try:
                            cache[id(m)] = model.infer(m, rgb, "relations")[
                                "candidates"
                            ][0]["mirrors"]
                        except ValueError:
                            cache[id(m)] = None
                    pred = cache[id(m)]
                    iou = (m & t).sum() / (m | t).sum()
                    for j, (x, y, _, _, v) in enumerate(ref):
                        if not v:
                            continue
                        e = (
                            np.linalg.norm(
                                (np.asarray(pred[j]["xy"]) - [x, y]) / [w, h]
                            )
                            if pred
                            else None
                        )
                        rows.append(
                            dict(
                                group=group,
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
    write("deployment", rows)
    summary = []
    for group, types in [
        ("test", ["full", "removed", "gap"]),
        ("challenge", ["uniform", "gradient_noise", "textured"]),
    ]:
        for scene in types:
            for method in ("learned", "auto", "reference"):
                d = [r for r in rows if r["method"] == method and r["scene"] == scene]
                summary.append(
                    dict(
                        group=group,
                        scene=scene,
                        method=method,
                        n=len(d),
                        hits=sum(r["hit"] for r in d),
                        rate=np.mean([r["hit"] for r in d]),
                        iou=np.mean([r["iou"] for r in d]),
                        plane_fraction=np.mean(
                            [r["route"] == "border_plane" for r in d]
                        ),
                    )
                )
    write("deployment_summary", summary)


if __name__ == "__main__":
    run()
