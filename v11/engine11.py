"""V11 image inference, including paired ablations with identical early decisions."""

import json, numpy as np, cv2
from precision import ROOT, Proposals, ROLES, descriptor
from local import crop, locate
from segment import Segmenter
from foreground11 import foreground
from response11 import Joint, measure, needs_detail, assemble
from signals import Inverse, features, geo

MODES = ("adaptive", "plain", "cues", "relations")


class Engine:
    def __init__(self):
        self.seg = Segmenter("vehicle400_0.npz")
        self.model = Joint()
        self.w = dict(np.load(ROOT / "experts.npz"))
        self.scene = dict(np.load(ROOT / "scene10.npz"))
        self.channels = dict(np.load(ROOT / "channels11.npz"))
        self.p = json.loads((ROOT / "policy11.json").read_text())
        self.inv = None

    def channel(self, data, key):
        if data is None:
            return 0.0
        d = self.channels
        x = np.clip((data[key] - d[key + "mu"]) / d[key + "sd"], -4, 4)
        return float(x @ d[key + "w"] + d[key + "b"])

    def classify(self, rgb, mode="adaptive", views=False, projector="relations"):
        if mode not in MODES:
            raise ValueError("Invalid mode")
        if (
            rgb.ndim != 3
            or rgb.dtype != np.uint8
            or rgb.shape[2] != 3
            or min(rgb.shape[:2]) < 16
        ):
            raise ValueError("Expected RGB uint8 with both dimensions at least 16")
        out = dict(
            trace=[],
            selected=[],
            roi=None,
            agreement=None,
            geometry="UNPROBED",
            upgraded=False,
        )
        p = self.p

        def head(k, v):
            w = p["heads"][k]
            z = float(w[0] + np.dot(w[1:], v))
            out["trace"].append([k, z])
            return z

        g = [
            float(
                descriptor(rgb, s) @ self.scene["w" + str(s)] + self.scene["b" + str(s)]
            )
            for s in (6, 18)
        ]
        z = head("scene", g)
        mask = None
        info = None
        if abs(z) < p["scene_gate"]:
            mask = self.seg(rgb)
            rect = locate(mask)
            out["roi"] = rect
            anchors = Proposals.body(rgb, mask, rect)

            def local(j, s):
                b = anchors[j][0]
                key = ROLES[j] + str(s)
                a = float(
                    descriptor(crop(rgb, b), s) @ self.w[key + "w"] + self.w[key + "b"]
                )
                out["selected"].append(dict(zone=ROLES[j], S=s, box=b, margin=a))
                return a

            values = assemble(
                g, local(0, 18), local(1, 12), local(2, 12), [local(3, 6), local(4, 6)]
            )
            z = head("body", values)
            if abs(z) < p["body_gate"]:
                key = "relations" if mode == "adaptive" else mode
                if key != "plain":
                    info = measure(
                        self.model, rgb, mask, rect, relations=key == "relations"
                    )
                    values.append(self.channel(info, "base"))
                    if key == "relations":
                        values.append(self.channel(info, "signal"))
                        if info is not None:
                            out["agreement"] = info["check"]
                z = head(key, values)
                if mode != "adaptive" or needs_detail(z, out["agreement"]):
                    out["upgraded"] = True
                    z = head(
                        key + "_high",
                        values + [local(1, 18), 0.5 * (local(3, 18) + local(4, 18))],
                    )
        gate = p["routes"][mode]
        bus = z <= gate["bus_max"]
        van = z >= gate["van_min"]
        out.update(
            top="van" if z > 0 else "bus",
            margin=z,
            verdict="overlap"
            if bus and van
            else "bus"
            if bus
            else "van"
            if van
            else "unresolved",
            review=abs(z) <= max(abs(gate["bus_max"]), abs(gate["van_min"])),
        )
        if out["review"]:
            if self.inv is None:
                self.inv = Inverse()
            try:
                _, review = geo(
                    self.inv,
                    features(mask if mask is not None else self.seg(rgb)),
                    False,
                )
                out.update(review)
            except ValueError:
                out["geometry"] = "UNRESOLVED"
            if out["geometry"] == "UNRESOLVED":
                out["verdict"] = "unresolved"
        if views:
            m, route = foreground(rgb, self.seg)
            out["projection_mask"] = m
            out["projection_route"] = route
            try:
                out["projection"] = self.model.infer(m, rgb, projector)
            except ValueError:
                out["projection_status"] = "UNRESOLVED"
            if self.inv is None:
                self.inv = Inverse()
            try:
                _, view = geo(self.inv, features(m), True)
                out["views"] = view.pop("views")
                out["view_geometry"] = view
            except ValueError:
                out["view_geometry"] = dict(geometry="UNRESOLVED")
        return out
