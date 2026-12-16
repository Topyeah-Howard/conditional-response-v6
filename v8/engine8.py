"""V8 progressive region selection. Unselected high-resolution tiles are never evaluated."""

from pathlib import Path
import json
import numpy as np
from local import overview, preview, locate, boxes, crop, detail, coverage, ZONE_NAMES
from segment import Segmenter
from signals import Inverse, geo, features

ROOT = Path(__file__).resolve().parent
MODES = ("adaptive", "fast", "base", "fixed", "rank3", "rank6", "all", "global")


def ranking(low, prior):
    return np.argsort(
        -(np.log(prior) + 0.10 * np.minimum(np.abs(low), 2)), kind="stable"
    )


class LocalEngine:
    def __init__(self):
        self.seg = Segmenter("vehicle400_0.npz")
        self.w = dict(np.load(ROOT / "local_weights.npz"))
        self.policy = json.loads((ROOT / "policy8.json").read_text())
        self.prior = np.array(self.policy["prior"])
        self.inv = None

    def classify(self, rgb, mode="adaptive", views=False):
        if mode not in MODES:
            raise ValueError("Unknown mode")
        if (
            rgb.ndim != 3
            or rgb.shape[2] != 3
            or rgb.dtype != np.uint8
            or min(rgb.shape[:2]) < 16
        ):
            raise ValueError("Expected RGB uint8 with width and height at least 16")
        w = self.w
        heads = self.policy["heads"]
        routed = mode in ("adaptive", "fast")
        p = self.policy[mode if routed else "adaptive"]
        t0, t1, t2 = p["gates"]
        result = dict(selected=[], area=0.0, roi=None, geometry="UNPROBED", trace=[])

        def combine(name, values):
            a = heads[name]
            z = float(a[0] + sum(q * c for q, c in zip(values, a[1:])))
            result["trace"].append([name, z])
            return z

        g = float(overview(rgb) @ w["global_w"] + w["global_b"])
        z = combine("global", [g])
        mask = None
        if mode != "global" and not (routed and abs(z) >= t0):
            mask = self.seg(rgb)
            rect = locate(mask)
            result["roi"] = rect
            obj = crop(rgb, rect)
            r = float(overview(obj) @ w["roiw"] + w["roib"])
            low = (preview(obj) * w["loww"]).sum(1) + w["lowb"]
            base = [g, r, float(low.mean())]
            z = combine("base", base)
            if mode != "base" and not (routed and abs(z) >= t1):
                order = (
                    self.policy["fixed"]
                    if mode == "fixed"
                    else ranking(low, self.prior)
                )
                candidates = boxes(rect)
                chosen = []
                scores = []
                for idx in order:
                    j = int(idx)
                    b = candidates[j]
                    sig = detail(crop(rgb, b))
                    v = float(sig @ w["tilesw"][j] + w["tilesb"][j])
                    scores.append(v)
                    chosen.append(b)
                    result["selected"].append(
                        dict(zone=ZONE_NAMES[j], index=j, box=b, margin=v)
                    )
                    k = len(scores)
                    if k in (3, 6, 9):
                        z = combine(
                            "fixed" if mode == "fixed" else str(k),
                            base + [sum(scores) / k],
                        )
                        if (
                            mode == "fixed"
                            or mode == "rank" + str(k)
                            or (routed and (k == 6 or abs(z) >= t2))
                        ):
                            break
                result["area"] = coverage(chosen, rect)
        top = "van" if z > 0 else "bus"
        result.update(top=top, margin=z, verdict=top)
        result["review"] = bool(
            routed and abs(z) <= max(abs(p["bus_max"]), abs(p["van_min"]))
        )
        if routed:
            bus = z <= p["bus_max"]
            van = z >= p["van_min"]
            result["verdict"] = (
                "overlap"
                if bus and van
                else "bus"
                if bus
                else "van"
                if van
                else "unresolved"
            )
        if result["review"] or views:
            if mask is None:
                mask = self.seg(rgb)
            if self.inv is None:
                self.inv = Inverse()
            try:
                _, info = geo(self.inv, features(mask), views)
                result.update(info)
            except ValueError:
                result["geometry"] = "UNRESOLVED"
            if result["review"] and result["geometry"] == "UNRESOLVED":
                result["verdict"] = "unresolved"
        return result
