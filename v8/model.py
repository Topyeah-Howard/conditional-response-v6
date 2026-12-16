"""V7 adaptive recognition. No camera data, target label or mask is required."""

import json
from pathlib import Path
import numpy as np
from ink import Index
from drawing import scores
from segment import Segmenter
from signals import Inverse, geo, regions, features, detailed, outline, visual

ROOT = Path(__file__).resolve().parent


def decide(z, cfg):
    if not cfg["bands"]:
        return "unresolved"
    bus = z <= cfg["bus_max"]
    van = z >= cfg["van_min"]
    if bus and van:
        return "overlap"
    if bus or van:
        return "bus" if bus else "van"
    return "unresolved"


def vote(cfg, key, values):
    rec = cfg["weights"][key]
    return float(
        rec["coef"][0]
        + sum(c * values[k] for c, k in zip(rec["coef"][1:], rec["names"]))
    )


def tag(z):
    return "van" if z > 0 else "bus"


class Engine:
    def __init__(self, n=600):
        path = ROOT / ("weights" + str(n))
        self.cfg = json.loads((path / "policy.json").read_text())
        self.head = {k: Index(path / (k + ".npz")) for k in ["coarse", "fine", "geom"]}
        self.old = Index(ROOT / "transfer.npz")
        self.seg = Segmenter("vehicle400_0.npz")
        self.linear = dict(np.load(path / "local.npz"))
        self.inv = None

    def predict(self, rgb, mode="adaptive", views=False, mask=None):
        if mask is None:
            mask = self.seg(rgb)
        out = dict(
            top="unresolved",
            verdict="unresolved",
            stage=0,
            review=False,
            trace=[],
            geometry="UNPROBED",
        )
        try:
            c = outline(mask)
            vals = {}
            if mode != "v6":
                vals["coarse"] = float(scores(self.head["coarse"], c)[1])
                if mode == "coarse" or (
                    mode not in ("v6", "full", "shape")
                    and not mode.startswith("s_")
                    and abs(vals["coarse"] - 0.5) >= self.cfg["coarse_gate"]
                    and not views
                ):
                    z = (vals["coarse"] - 0.5) * 10
                    return dict(
                        out,
                        top=tag(z),
                        verdict=decide(z, self.cfg) if mode != "coarse" else tag(z),
                    )
            mf = features(mask)
            x = detailed(mf[0], c)
            if mode == "v6":
                guess = tag(scores(self.old, x)[1] - 0.5)
                return dict(out, top=guess, verdict=guess)
            vals["fine"] = float(scores(self.head["fine"], x)[1])
            if mode == "shape":
                guess = tag(vals["fine"] - 0.5)
                return dict(out, top=guess, verdict=guess)
            crops = regions(rgb, mask)
        except ValueError as e:
            return dict(out, reason=str(e))
        single = mode.startswith("s_")
        scales = [int(mode[2:])] if single else self.cfg["stages"]
        for s in scales:
            vals[str(s)] = float(
                self.linear["w" + str(s)] @ visual(crops, s) + self.linear["b" + str(s)]
            )
            z = vote(self.cfg, ("single" if single else "stage") + str(s), vals)
            out["trace"].append(dict(S=s, margin=z))
            out["stage"] = s
            if not single and mode != "full" and abs(z) >= self.cfg["gate"]:
                break
        out["top2d"] = tag(z)
        out["margin2d"] = z
        out["verdict"] = (
            decide(z, self.cfg) if not single and mode != "full" else tag(z)
        )
        if views or (
            mode in ["adaptive", "forced"]
            and out["stage"] == scales[-1]
            and abs(z) <= self.cfg["review"]
        ):
            if self.inv is None:
                self.inv = Inverse()
            g, report = geo(self.inv, mf, views)
            out.update(report)
            out["review"] = True
            if out["stage"] == self.cfg["stages"][-1] and not single:
                vals["geom"] = float(scores(self.head["geom"], g * 10000)[1])
                alt = vote(self.cfg, "with_geometry", vals)
                out["alternative"] = tag(alt)
                if mode == "forced" or (
                    mode == "adaptive"
                    and self.cfg["geometry_vote"]
                    and report["fit"] >= 0.70
                ):
                    z = alt
                    out["verdict"] = decide(z, self.cfg)
            if (
                report["fit"] < 0.70
                and mode == "adaptive"
                and abs(z) <= self.cfg["review"]
            ):
                out["verdict"] = "unresolved"
        out["top"] = tag(z)
        return out
