"""Stress test without supplied masks. Retain failed crops in the hit-rate denominator."""

from render11 import samples, gap
from joint import Joint
from fit_geometry import targets
from results11 import write
from segment import Segmenter
import numpy as np, cv2


def run():
    model = Joint()
    segment = Segmenter("vehicle400_0.npz")
    rows = []
    for i, (r, full, bare) in enumerate(samples("test")):
        if i % 144 == 0:
            print(i, flush=True)
        orig = (full[1] > 0).astype("uint8")
        hidden = (bare[1] > 0).astype("uint8")
        _, _, W, H = cv2.boundingRect(orig)
        for condition, (rgb, truth) in [
            ("full", (full[0], orig)),
            ("removed", (bare[0], hidden)),
            ("gap", gap(bare[0], hidden, r)),
        ]:
            mask = segment(rgb)
            overlap = (mask & truth).sum() / (mask | truth).sum()
            for k in ["V10", "fused"]:
                try:
                    result = (
                        model.prior.infer(mask)
                        if k == "V10"
                        else model.infer(mask, rgb, "fused")
                    )
                    mode = result["candidates"][0]
                except ValueError:
                    mode = None
                for j, (x, y, _, _, visible) in enumerate(targets(full[1])):
                    if not visible:
                        continue
                    err = ""
                    if mode is not None:
                        point = mode["mirrors"][j]["xy"]
                        err = np.linalg.norm((np.array(point) - [x, y]) / [W, H])
                    rows.append(
                        dict(
                            seed=r["seed"],
                            view=r["view"],
                            side=j * 2 - 1,
                            condition=condition,
                            method=k,
                            mask_iou=overlap,
                            valid=int(mode is not None),
                            error=err,
                            hit=int(err != "" and err <= 0.10),
                        )
                    )
    write("rgb_control", rows)
    sums = []
    for c in ["full", "removed", "gap"]:
        for k in ["V10", "fused"]:
            d = [r for r in rows if r["condition"] == c and r["method"] == k]
            sums.append(
                dict(
                    condition=c,
                    method=k,
                    eligible=len(d),
                    valid=sum(r["valid"] for r in d),
                    hits=sum(r["hit"] for r in d),
                    rate=np.mean([r["hit"] for r in d]),
                    mean_mask_iou=np.mean([r["mask_iou"] for r in d]),
                )
            )
    write("rgb_summary", sums)


if __name__ == "__main__":
    run()
