"""Predict mirror extent and visibility while checking agreement with supporting regions."""

import cv2, numpy as np
from relations import ROOT, Observations, vector
from geometry10 import walk, profile, Completion, fourier


def conditional(trees, frame, prior):
    x, y, w, h = frame
    modes = []
    for sign in (0, 1):
        votes = trees[(trees[:, 0] >= 0.5) == sign]
        if not len(votes):
            continue
        row = np.median(votes, 0)
        p = [
            float(row[3]),
            float(row[4]),
            0,
            0,
            0,
            0,
            float(np.rad2deg(np.arctan2(row[1], row[2]))),
            float(row[5]),
            float(row[6]),
        ]
        points = []
        for i, side in enumerate((-1, 1)):
            a = votes[:, 7 + i * 5 : 12 + i * 5]
            good = a[:, 4] > 0
            ref = fourier(p, side, 12) @ prior.data["fourier12"]
            if side == -1:
                ref[0] = 1 - ref[0]
            if good.any():
                raw = a[good, :4] / a[good, 4:5]
                mx, my, dw, dh = np.median(raw, 0)
                pos = 0.8 * np.array([mx, my]) + 0.2 * ref
                sd = float(raw[:, :2].std(0).mean())
                size = [float(dw * w), float(dh * h)]
            else:
                pos = ref
                size = None
                sd = 1.0
            points.append(
                dict(
                    side=side,
                    xy=[float(x + pos[0] * w), float(y + pos[1] * h)],
                    size=size,
                    visibility_score=float(a[:, 4].mean()),
                    dispersion=sd,
                    source="conditional_estimate",
                )
            )
        modes.append(
            dict(
                mode=sign,
                relative_weight=len(votes) / len(trees),
                parameters=p,
                mirrors=points,
                companion_forecast=row[17:25].tolist(),
            )
        )
    return dict(
        frame=frame,
        profile_s=36,
        harmonics=12,
        candidates=sorted(modes, key=lambda c: -c["relative_weight"]),
    )


def consistency(ref, obs):
    # A body-only prediction is compared with independent image cues, before fusion.
    f = ref["candidates"][0]["companion_forecast"]
    a, b = obs["wheels"]
    glass = obs["glass"]
    wheel_y = (a[2] + b[2]) * 0.5
    span = b[1] - a[1]
    residual = np.array(
        [
            glass[0] - f[0],
            glass[1] - f[1],
            wheel_y - f[5],
            span - f[6],
            (wheel_y - glass[1]) - (f[5] - f[1]),
        ]
    )
    fit = float(np.exp(-0.5 * np.mean((residual / [0.17, 0.12, 0.15, 0.3, 0.2]) ** 2)))
    strength = float(
        np.clip((a[0] + b[0] - 1.1) / 2.5, 0, 1) * np.clip(glass[2] / 0.05, 0, 1)
    )
    return dict(
        fit=fit,
        strength=strength,
        deltas=residual.tolist(),
        wheel_span=float(span),
        glazing_xy=glass[:2].tolist(),
        wheel_xy=obs["wheels"][:, 1:3].tolist(),
    )


def fuse(base, detail, check):
    # Preserve competing pose modes. Combine points only within the same front direction.
    import copy

    x, y, w, h = base["frame"]
    alpha = 0.35 + 0.35 * check["fit"] * check["strength"]
    merged = {}
    for source, weight in [(base, 1 - alpha), (detail, alpha)]:
        for c in source["candidates"]:
            merged.setdefault(c["mode"], []).append((c, weight * c["relative_weight"]))
    out = []
    for group in merged.values():
        m = copy.deepcopy(group[-1][0])
        total = sum(weight for c, weight in group)
        m["relative_weight"] = total
        for j, pt in enumerate(m["mirrors"]):
            pt["xy"] = (
                sum(np.array(c["mirrors"][j]["xy"]) * v for c, v in group) / total
            ).tolist()
            pt["visibility_score"] = (
                sum(c["mirrors"][j]["visibility_score"] * v for c, v in group) / total
            )
            pt.setdefault("size", None)
        out.append(m)
    return dict(
        frame=[x, y, w, h],
        profile_s=36,
        harmonics=12,
        candidates=sorted(out, key=lambda d: -d["relative_weight"]),
        agreement=check,
        blend_weight=alpha,
    )


class Joint:
    def __init__(self):
        self.obs = Observations()
        self.prior = Completion()
        self.forests = {}

    def predict(self, shape, obs, frame, mode):
        if mode not in ("outline", "cues", "relations"):
            raise ValueError(mode)
        if mode not in self.forests:
            with np.load(ROOT / (mode + ".npz")) as weights:
                self.forests[mode] = tuple(
                    weights[k] for k in ("roots", "rules", "leaves")
                )
        return conditional(
            walk(vector(shape, obs, mode), *self.forests[mode]), frame, self.prior
        )

    def infer(self, mask, rgb=None, mode="relations", wheels=None):
        m = (mask > 0).astype("uint8")
        shape = profile(m, 36)
        frame = list(cv2.boundingRect(m))
        if rgb is None or mode == "outline":
            return self.predict(shape, None, frame, "outline")
        obs = self.obs.measure(rgb, m, wheels)
        if mode != "fused":
            return self.predict(shape, obs, frame, mode)
        check = consistency(self.predict(shape, None, frame, "outline"), obs)
        return fuse(
            self.prior.infer(m), self.predict(shape, obs, frame, "relations"), check
        )
