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


class Joint:
    def __init__(self):
        self.obs = Observations()
        self.prior = Completion()
        self.forests = {}

    def predict(self, shape, obs, frame, mode):
        if mode != "relations":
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
        if rgb is None or mode != "relations":
            raise ValueError("Expected RGB for the V11 relations projector")
        return self.predict(shape, self.obs.measure(rgb, m, wheels), frame, mode)
