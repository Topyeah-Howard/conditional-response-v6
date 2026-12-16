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
