"""Mask -> coarse signal -> optional verification -> bounded 3D projection."""

from drawing import ROOT, normalize, coarse, Index, scores, njit
import numpy as np, cv2, json, math
from features import features, frame, cut
from inverse import Inverse, project, iou, response


def bins(y, g):
    return int(g) * 12 + int(((y[6] + 15) % 360) // 30)


def examples(split):
    rng = np.random.default_rng({"train": 645, "cal": 440, "test": 470}[split])
    with np.load(ROOT / (split + ".npz")) as a:
        for i, (ms, y, (seed, g)) in enumerate(zip(a["masks"], a["y"], a["meta"])):
            src = frame(ms[0])
            for name, m in [("full", ms[0]), ("partial", cut(src, rng))]:
                yield i, int(seed), bins(y, g), name, m, y, ms[1:]


def outline(mask):
    lines = cv2.findContours(
        (mask > 0).astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )[0]
    if not lines:
        raise ValueError("NO_SIGNAL")
    pts = cv2.approxPolyDP(max(lines, key=cv2.contourArea), 2.5, True)[:, 0].astype(
        np.float64
    )
    if len(pts) < 2:
        raise ValueError("NO_SIGNAL")
    return coarse(normalize(np.c_[pts, np.roll(pts, -1, axis=0)]))


def detailed(x, code):
    return np.r_[np.rint(x * 128), code].astype("int32")


@njit(cache=True)
def posterior(x, roots, rules, stats):
    out = np.zeros((8, 10), np.float32)
    for node in roots:
        while rules[node, 0] >= 0:
            s = rules[node]
            node = int(s[2] if x[int(s[0])] <= s[1] else s[3])
        out += stats[int(rules[node, 4])]
    return out / np.float32(len(roots))


def gap(p):
    a = np.partition(p, -2)
    return a[-1] - a[-2]


class Vehicles:
    def __init__(self):
        self.coarse = Index(ROOT / "vehicle_index.npz")
        self.fine = Index(ROOT / "detail.npz")
        self.inv = Inverse()
        self.cfg = json.loads((ROOT / "vgate.json").read_text())

    def predict(self, mask, reconstruct=False, stage="adaptive", exhaustive=False):
        if stage not in ["coarse", "fine", "adaptive"]:
            raise ValueError(stage)
        if mask.ndim != 2 or min(mask.shape) < 4:
            raise ValueError("NO_SIGNAL")
        c = outline(mask)
        p = scores(self.coarse, c)
        # A disconnected silhouette cannot be summarized by the largest component alone.
        refine = stage == "fine" or (
            stage == "adaptive"
            and (
                gap(p) < self.cfg["gap"]
                or cv2.connectedComponents((mask > 0).astype("uint8"))[0] > 2
            )
        )
        if refine or reconstruct:
            x, m, v = features(mask)
        if refine:
            p = scores(self.fine, detailed(x, c))
        t = p.argmax()
        keep = np.flatnonzero(p >= self.cfg["threshold"])
        if not len(keep):
            keep = np.array([t])
        result = dict(
            stage="fine" if refine else "coarse",
            bin=int(t),
            p=p,
            group=int(p.reshape(3, 12).sum(1).argmax()),
            shortlist=keep,
        )
        if not reconstruct:
            return result
        inv = self.inv
        moments = posterior(x, inv.roots, inv.rules, inv.moments).astype(float)
        # Bin scores order the proposals but never veto a branch that could still win.
        angles = p.reshape(3, 12).sum(0)
        todo = []
        for k, z in enumerate(moments):
            mass = z[0]
            if mass < 1e-5:
                continue
            a = z[1:] / mass
            a[6] = (1 if k & 2 else -1) * (180 - a[6] if k & 1 else a[6])
            idx = int(((a[6] + 15) % 360) // 30)
            todo.append((mass * (1 + angles[idx]), k, mass, a))
        candidates = []
        best = 0.0
        pruned = 0.0
        for _, k, mass, a in sorted(todo, key=lambda t: -t[0]):
            # IoU <= 1 implies score <= mass. Preserve every mode within 50% of best.
            if not exhaustive and mass < 0.50 * best:
                pruned += mass
                continue
            maskhat = project(a)
            sim = iou(maskhat, m, v)
            weight = mass * np.exp(10 * (sim - 1))
            best = max(best, weight)
            candidates.append(
                dict(mode=k, score=weight, p=a, iou=sim, complete=maskhat)
            )
        candidates.sort(key=lambda h: (-h["score"], h["mode"]))
        chosen = candidates[0]
        result.update(
            hypotheses=candidates,
            upper_mass_skipped=pruned,
            possible=len(todo),
            rendered=len(candidates),
            winner=chosen["mode"],
            params=chosen["p"],
            support=response(chosen["p"]),
            state="PRIOR_CONDITIONAL" if chosen["iou"] >= 0.70 else "UNRESOLVED",
        )
        return result
