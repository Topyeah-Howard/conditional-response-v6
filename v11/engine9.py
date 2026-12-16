"""Progressive structural refinement. All decisions start from unannotated RGB."""

import json, cv2, numpy as np
from local import overview, locate, crop, preview, detail, coverage, ZONE_NAMES, boxes
from engine8 import LocalEngine, ranking, ROOT
from signals import Inverse, features, geo
from structure import Locator, ROLES, relations, windows
from mirrors import Mirrors

MODES = ("adaptive", "hybrid", "fast", "parts3", "graph3", "parts6", "graph6")


class StructuralEngine(LocalEngine):
    def __init__(self):
        super().__init__()
        self.loc = Locator(dict(np.load(ROOT / "detectors.npz")))
        self.parts = dict(np.load(ROOT / "parts9.npz"))
        self.policy9 = json.loads((ROOT / "policy9.json").read_text())
        self.mirrors = Mirrors()

    def classify(self, rgb, mode="adaptive", views=False):
        if mode not in MODES:
            raise ValueError("Unknown mode")
        if (
            rgb.ndim != 3
            or rgb.shape[2] != 3
            or rgb.dtype != np.uint8
            or min(rgb.shape[:2]) < 16
        ):
            raise ValueError("Expected RGB uint8, both dimensions at least 16")
        routed = mode in ("adaptive", "hybrid", "fast")
        p = self.policy9[mode if routed else "adaptive"]
        t0, t1, t2 = p["gates"]
        w = self.w
        pw = self.parts
        res = dict(
            selected=[], area=0.0, roi=None, nodes=None, geometry="UNPROBED", trace=[]
        )

        def score(key, x):
            heads = (
                self.policy["heads"]
                if key in ("global", "base", "3")
                else self.policy9["heads"]
            )
            a = heads[key]
            assert len(x) + 1 == len(a)
            z = float(a[0] + sum(c * q for c, q in zip(a[1:], x)))
            res["trace"].append([key, z])
            return z

        g = float(overview(rgb) @ w["global_w"] + w["global_b"])
        z = score("global", [g])
        mask = None
        if not routed or abs(z) < t0:
            mask = self.seg(rgb)
            rect = locate(mask)
            res["roi"] = rect
            obj = crop(rgb, rect)
            r = float(overview(obj) @ w["roiw"] + w["roib"])
            low = (preview(obj) * w["loww"]).sum(1) + w["lowb"]
            base = [g, r, float(low.mean())]
            z = score("base", base)
            if not routed or abs(z) < t1:
                if mode == "hybrid":
                    grid = boxes(rect)
                    for idx in ranking(low, self.prior)[:3]:
                        j = int(idx)
                        b = grid[j]
                        val = float(
                            detail(crop(rgb, b)) @ w["tilesw"][j] + w["tilesb"][j]
                        )
                        res["selected"].append(
                            dict(zone=ZONE_NAMES[j], box=b, margin=val)
                        )
                    gridmean = sum(d["margin"] for d in res["selected"]) / 3
                    z = score("3", base + [gridmean])
                if mode != "hybrid" or abs(z) < t2:
                    nodes = self.loc(obj)
                    res["nodes"] = nodes.tolist()
                    if not mode.startswith("parts"):
                        rel = float(
                            ((relations(nodes) - pw["mean"]) / pw["sd"]) @ pw["rw"]
                            + pw["rb"]
                        )
                        res["relationship_margin"] = rel
                    scores = []
                    for role, b in zip(ROLES, windows(rect, nodes)):
                        v = float(
                            detail(crop(rgb, b)) @ pw[role + "w"] + pw[role + "b"]
                        )
                        scores.append(v)
                        res["selected"].append(dict(zone=role, box=b, margin=v))
                        n = len(scores)
                        if n not in (3, 6):
                            continue
                        if mode == "hybrid":
                            z = score("hybrid", base + [gridmean, sum(scores) / n, rel])
                            break
                        use = not mode.startswith("parts")
                        key = ("graph" if use else "parts") + str(n)
                        z = score(
                            key, base + [sum(scores) / n] + ([rel] if use else [])
                        )
                        if key == mode or (routed and abs(z) >= t2):
                            break
                res["area"] = coverage([d["box"] for d in res["selected"]], rect)
        top = "van" if z > 0 else "bus"
        res.update(
            top=top,
            margin=z,
            verdict=top,
            review=bool(routed and abs(z) <= max(abs(p["bus_max"]), abs(p["van_min"]))),
        )
        if routed:
            bus = z <= p["bus_max"]
            van = z >= p["van_min"]
            res["verdict"] = (
                "overlap"
                if bus and van
                else "bus"
                if bus
                else "van"
                if van
                else "unresolved"
            )
        if res["review"] or views:
            if mask is None:
                mask = self.seg(rgb)
            if self.inv is None:
                self.inv = Inverse()
            try:
                _, info = geo(self.inv, features(mask), views)
                frame = cv2.boundingRect(mask)
                for c in info.get("candidates", []):
                    c["mirrors"] = self.mirrors.hypotheses(c["parameters"], frame)
                info["mirrors"] = self.mirrors.hypotheses(info["params"], frame)
                res.update(info)
            except ValueError:
                res["geometry"] = "UNRESOLVED"
            if res["review"] and res["geometry"] == "UNRESOLVED":
                res["verdict"] = "unresolved"
        return res
