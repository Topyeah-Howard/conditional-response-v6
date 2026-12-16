"""Part-level evidence in a vehicle-relative frame. No class or camera input."""

import cv2
import numpy as np
from functools import lru_cache

SPECS = {"wheel": (20, 24, (60, 84, 116)), "plate": (24, 12, (96, 144, 192))}
ROLES = ["wheel", "plate", "above_plate", "above_wheel", "second_wheel", "span"]


@lru_cache(None)
def hog(kind):
    w, h, _ = SPECS[kind]
    return cv2.HOGDescriptor((w, h), (8, 8), (4, 4), (4, 4), 9)


def levels(gray, kind):
    # Work in normalized body dimensions. Compress the plate search to a horizontal band.
    w, h, sizes = SPECS[kind]
    for H in sizes:
        W = 4 * round(1.65 * H / 4)
        y0 = 4 * int(0.34 * H / 4)
        layer = cv2.resize(gray, (W, H), interpolation=cv2.INTER_AREA)
        pad = cv2.copyMakeBorder(layer[y0:], 0, 8, 8, 8, cv2.BORDER_REPLICATE)
        yield pad, W, H, y0


class Locator:
    def __init__(self, weights):
        self.detectors = {}
        for k, (w, h, _) in SPECS.items():
            v = cv2.HOGDescriptor((w, h), (8, 8), (4, 4), (4, 4), 9)
            v.setSVMDetector(weights[k].astype("f"))
            self.detectors[k] = v

    def candidates(self, gray, kind):
        w, h, _ = SPECS[kind]
        hits = []
        for a, W, H, y0 in levels(gray, kind):
            pts, scores = self.detectors[kind].detect(a, -1e6, (4, 4))
            x = (pts[:, 0] + w / 2 - 8) / W
            y = (pts[:, 1] + h / 2 + y0) / H
            # Soft vertical prior. Retain raw scores for evidence inspection.
            v = scores.ravel() - 0.34 * ((y - 0.8) / 0.27) ** 2
            hits.append(
                np.column_stack(
                    (
                        v,
                        x,
                        y,
                        np.full_like(x, w / W),
                        np.full_like(y, h / H),
                        scores.ravel(),
                    )
                )
            )
        return np.vstack(hits)

    def __call__(self, obj):
        gray = cv2.cvtColor(obj, cv2.COLOR_RGB2GRAY)
        wheels = self.candidates(gray, "wheel")
        a = wheels[wheels[:, 0].argmax()]
        p = self.candidates(gray, "plate")
        b = p[p[:, 0].argmax()]
        separate = np.abs(wheels[:, 1] - a[1]) > np.maximum(
            0.18, (a[3] + wheels[:, 3]) * 0.5
        )
        c = wheels[
            np.argmax(
                np.where(
                    separate, wheels[:, 0] - 0.5 * np.abs(wheels[:, 2] - a[2]), -np.inf
                )
            )
        ]
        return np.stack([a, b, c])


def relations(nodes):
    a, b, c = nodes
    # Horizontal reflection changes neither the separations nor the relative side.
    z = []
    for p in nodes:
        z.extend([p[0], abs(p[1] - 0.5), p[2], p[4]])
    for i, j in [(a, b), (a, c), (c, b)]:
        z.extend(
            [
                abs(i[1] - j[1]),
                i[2] - j[2],
                abs(i[2] - j[2]),
                i[4] / j[4],
                np.hypot(i[1] - j[1], i[2] - j[2]),
            ]
        )
    z.extend([(b[1] - a[1]) * (b[1] - c[1]), abs(c[1] - a[1]) / (a[4] + c[4])])
    return np.array(z, dtype="f")


def windows(rect, nodes):
    x, y, u, v = rect
    w, h = u - x, v - y
    a, b, c = nodes
    points = [
        a[1:3],
        b[1:3],
        (b[1], b[2] - 0.43),
        (a[1], a[2] - 0.45),
        c[1:3],
        ((a[1] + c[1]) / 2, (a[2] + c[2]) / 2 - 0.23),
    ]
    out = []
    for X, Y in points:
        # Small deterministic shifts avoid re-reading almost identical regions.
        for dx, dy in [
            (0, 0),
            (0.18, 0),
            (-0.18, 0),
            (0, -0.19),
            (0.18, -0.19),
            (-0.18, -0.19),
            (0, -0.39),
            (0.3, 0),
            (-0.3, 0),
        ]:
            l = x + round(w * min(0.6, max(0, X + dx - 0.2)))
            t = y + round(h * min(0.6, max(0, Y + dy - 0.2)))
            box = (
                l,
                t,
                min(u, l + max(1, round(w * 0.4))),
                min(v, t + max(1, round(h * 0.4))),
            )
            if all(
                abs(l - i) > 0.105 * w or abs(t - j) > 0.105 * h for i, j, _, _ in out
            ):
                break
        out.append(box)
    return out
