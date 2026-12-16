"""Multi-hypothesis geometry using normalized silhouette profiles at two resolutions."""

import cv2, numpy as np
from pathlib import Path
from mirrors import basis
from numba import njit

ROOT = Path(__file__).resolve().parent


def profile(mask, s):
    x, y, w, h = cv2.boundingRect(mask)
    if min(w, h) < 4:
        raise ValueError("UNRESOLVED")
    a = mask[y : y + h, x : x + w]
    v = []
    for t in (a, a.T):
        n = t.shape[0]
        b = np.stack(
            [t.argmax(0) / n, t[::-1].argmax(0) / n, t.mean(0), t.any(0)]
        ).astype("f")
        v.append(cv2.resize(b, (s, 4), interpolation=cv2.INTER_AREA).ravel())
    return np.r_[w / h, v[0], v[1]].astype("f")


@njit(cache=True)
def walk(x, roots, rules, leaves):
    out = np.empty((len(roots), leaves.shape[1]), np.float32)
    for j in range(len(roots)):
        i = roots[j]
        while rules[i, 0] >= 0:
            i = int(rules[i, 2] if x[int(rules[i, 0])] <= rules[i, 1] else rules[i, 3])
        out[j] = leaves[int(rules[i, 1])]
    return out


def fourier(p, side, S):
    return (
        basis(p, side).reshape(25, 5)[[0, *range(1, S + 1), *range(13, 13 + S)]].ravel()
    )


class Completion:
    def __init__(self):
        self.data = dict(np.load(ROOT / "completion.npz"))

    def infer(self, mask, mode="adaptive"):
        if mode not in ("adaptive", "coarse", "fine"):
            raise ValueError("Invalid geometry mode")
        m = np.ascontiguousarray(mask > 0, dtype="uint8")
        x, y, w, h = cv2.boundingRect(m)
        for s in [48] if mode == "fine" else [12] if mode == "coarse" else [12, 48]:
            key = str(s)
            guesses = walk(
                profile(m, s),
                *(self.data[key + k] for k in ("roots", "rules", "leaves")),
            )
            right = guesses[:, 0] > 0
            consensus = max(right.mean(), 1 - right.mean())
            if (
                s == 12
                and mode == "adaptive"
                and (consensus < 0.91 or guesses[:, 1:5].std(0).mean() > 0.072)
            ):
                continue
            break
        order = 3 if s == 12 else 12
        res = []
        for sign in (True, False):
            g = guesses[right == sign]
            if not len(g):
                continue
            row = np.median(g, axis=0)
            a = np.rad2deg(np.arctan2(row[7], row[8]))
            p = [
                float(row[9]),
                float(row[10]),
                0,
                0,
                0,
                0,
                float(a),
                float(row[11]),
                float(row[12]),
            ]
            cand = []
            for j, side in enumerate((-1, 1)):
                ref = fourier(p, side, order) @ self.data["fourier" + str(order)]
                if side < 0:
                    ref[0] = 1 - ref[0]
                xy = g[:, 1 + 2 * j : 3 + 2 * j]
                # Condition the continuous prior on side-specific contour evidence.
                pos = 0.8 * np.median(xy, axis=0) + 0.2 * ref
                cand.append(
                    dict(
                        side=side,
                        xy=[float(x + w * pos[0]), float(y + h * pos[1])],
                        visibility_score=float(g[:, 5 + j].mean()),
                        dispersion=float(xy.std(0).mean()),
                        source="projected_prior",
                    )
                )
            res.append(
                dict(
                    mode=int(sign),
                    relative_weight=len(g) / len(guesses),
                    parameters=p,
                    mirrors=cand,
                )
            )
        return dict(
            frame=[x, y, w, h],
            profile_s=s,
            harmonics=order,
            candidates=sorted(res, key=lambda d: -d["relative_weight"]),
        )
