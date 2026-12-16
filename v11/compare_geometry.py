"""Compare all methods on identical camera/body pairs, then score against the pristine views."""

from render11 import samples, gap
from joint import Joint, consistency, fuse, profile
from fit_geometry import targets
import numpy as np, cv2, csv, time, json
from pathlib import Path


def run():
    model = Joint()
    with open("results/geometry.csv", "w", newline="") as f:
        writer = None
        for i, (r, full, bare) in enumerate(samples("test")):
            if i % 96 == 0:
                print("view", i, flush=True)
            ref = targets(full[1])
            _, _, W, H = cv2.boundingRect((full[1] > 0).astype("uint8"))
            hidden = (bare[1] > 0).astype("uint8")
            for condition, (rgb, m) in [
                ("full", (full[0], (full[1] > 0).astype("uint8"))),
                ("removed", (bare[0], hidden)),
                ("gap", gap(bare[0], hidden, r)),
            ]:
                shape = profile(m, 36)
                obs = model.obs.measure(rgb, m)
                frame = obs["frame"]
                allpred = {"V10": model.prior.infer(m)}
                for k in ("outline", "cues", "relations"):
                    allpred[k] = model.predict(shape, obs, frame, k)
                check = consistency(allpred["outline"], obs)
                allpred["fused"] = fuse(allpred["V10"], allpred["relations"], check)
                # Mismatched spatial evidence with the same observed silhouette.
                wrong = model.obs.measure(cv2.flip(rgb, 1), m)
                allpred["misaligned"] = model.predict(shape, wrong, frame, "relations")
                for k, pred in allpred.items():
                    best = pred["candidates"][0]
                    for j, (tx, ty, tw, th, v) in enumerate(ref):
                        a = best["mirrors"][j]
                        px, py = a["xy"]
                        size = a.get("size")
                        err = np.hypot((px - tx) / W, (py - ty) / H) if v else ""
                        # Size error stays in units of the body box, avoiding division by small parts.
                        size_err = (
                            (abs(size[0] - tw) / W + abs(size[1] - th) / H) * 0.5
                            if size is not None and v
                            else ""
                        )
                        row = dict(
                            seed=r["seed"],
                            view=r["view"],
                            condition=condition,
                            method=k,
                            side=2 * j - 1,
                            visible=int(v),
                            truth_x=tx if v else "",
                            truth_y=ty if v else "",
                            truth_w=tw if v else "",
                            truth_h=th if v else "",
                            x=px,
                            y=py,
                            width=size[0] if size else "",
                            height=size[1] if size else "",
                            err=err,
                            size_err=size_err,
                            score=a["visibility_score"],
                            azimuth=r["a"],
                            estimated=best["parameters"][6],
                            az_error=abs(
                                (best["parameters"][6] - r["a"] + 180) % 360 - 180
                            ),
                            fit=check["fit"],
                            weight=best["relative_weight"],
                        )
                        if writer is None:
                            writer = csv.DictWriter(f, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)


if __name__ == "__main__":
    run()
