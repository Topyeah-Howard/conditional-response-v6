"""RGB-only vehicle recognition. Geometric hypotheses remain separate from observed parts."""

import json, numpy as np
from precision import ROOT, Proposals, descriptor, ROLES, SCALES, select_scales, flatten
from local import locate, crop
from segment import Segmenter
from signals import Inverse, features, geo

MODES = ("economy", "adaptive", "fast", "mixed", "ungated", "s6", "s12", "s18", "body")


class Engine:
    def __init__(self):
        self.prop = Proposals()
        self.seg = Segmenter("vehicle400_0.npz")
        self.policy = json.loads((ROOT / "policy10.json").read_text())
        self.weights = dict(np.load(ROOT / "experts.npz"))
        self.scene = dict(np.load(ROOT / "scene10.npz"))
        self.inv = None
        self.ec = json.loads((ROOT / "economy.json").read_text())

    def classify(self, rgb, mode="adaptive", views=False):
        if mode not in MODES:
            raise ValueError("Unknown mode")
        if (
            rgb.ndim != 3
            or rgb.shape[2] != 3
            or rgb.dtype != np.uint8
            or min(rgb.shape[:2]) < 16
        ):
            raise ValueError("Expected RGB uint8 with both sides at least 16")
        out = dict(trace=[], selected=[], skipped=[], geometry="UNPROBED", roi=None)

        def head(k, v):
            w = (
                self.ec["heads"][["scene", "body", "mixed"].index(k)]
                if mode == "economy"
                else self.policy["heads"][k]
            )
            val = float(w[0] + np.dot(w[1:], v))
            out["trace"].append([k, val])
            return val

        routed = mode in ("adaptive", "fast", "economy")
        p = (
            self.ec
            if mode == "economy"
            else self.policy["gates"][mode if routed else "adaptive"]
        )
        t, h = (p["t"], p["h"]) if mode == "economy" else p["gates"]
        g = [
            float(
                descriptor(rgb, s) @ self.scene["w" + str(s)] + self.scene["b" + str(s)]
            )
            for s in ((6,) if mode == "economy" and p["whole"] == 6 else (6, 18))
        ]
        if len(g) == 1:
            g.append(0.0)
        z = head("scene", g)
        mask = None
        hyp = None
        m = np.zeros((len(ROLES), len(SCALES)))

        def refine(anchors, start):
            for j, (b, q) in enumerate(anchors, start):
                role = ROLES[j]
                scales = select_scales(
                    role, q, min(b[2] - b[0], b[3] - b[1]), self.policy, mode
                )
                if mode == "economy" and j < 5:
                    if not p["layout"][j]:
                        out["skipped"].append(
                            dict(role=role, quality=q, reason="budget")
                        )
                        continue
                    if scales:
                        scales = [p["layout"][j]]
                if not scales:
                    out["skipped"].append(
                        dict(role=role, quality=q, reason="weak evidence")
                    )
                for s in scales:
                    key = role + str(s)
                    val = float(
                        descriptor(crop(rgb, b), s) @ self.weights[key + "w"]
                        + self.weights[key + "b"]
                    )
                    m[j, SCALES.index(s)] = val
                    out["selected"].append(
                        dict(zone=role, box=b, S=s, quality=q, margin=val)
                    )

        if not routed or abs(z) < t:
            mask = (self.seg(rgb) > 0).astype("uint8")
            rect = locate(mask)
            out["roi"] = rect
            refine(self.prop.body(rgb, mask, rect), 0)
            z = head("body", flatten(g, m)) if routed or mode == "body" else z
            if mode != "body" and (not routed or abs(z) < h):
                anchors, hyp = self.prop.detail(rgb, mask, rect)
                refine(anchors, 5)
                z = head("mixed" if routed else mode, flatten(g, m))
        top = "van" if z > 0 else "bus"
        out.update(top=top, margin=z, verdict=top, review=False)
        if routed:
            left = z <= p["bus_max"]
            right = z >= p["van_min"]
            out["verdict"] = (
                "overlap"
                if left and right
                else "bus"
                if left
                else "van"
                if right
                else "unresolved"
            )
            out["review"] = abs(z) <= max(abs(p["bus_max"]), abs(p["van_min"]))
        if views or out["review"]:
            if mask is None:
                mask = (self.seg(rgb) > 0).astype("uint8")
            if self.inv is None:
                self.inv = Inverse()
            try:
                _, info = geo(self.inv, features(mask), views)
                out.update(info)
                if hyp is None:
                    hyp = self.prop.inverse.infer(mask)
            except ValueError:
                out["geometry"] = "UNRESOLVED"
            if out["review"] and out["geometry"] == "UNRESOLVED":
                out["verdict"] = "unresolved"
        if hyp is not None:
            out["projection"] = hyp
        return out
