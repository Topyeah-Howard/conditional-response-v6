"""Body-relative image measurements. This module has no access to face tags."""

import cv2, numpy as np
from pathlib import Path
from geometry10 import profile
from structure import Locator

ROOT = Path(__file__).resolve().parent


class Observations:
    def __init__(self):
        self.locator = Locator(dict(np.load(ROOT / "detectors.npz")))

    def measure(self, rgb, mask, wheels=None):
        x, y, w, h = cv2.boundingRect(mask)
        if min(w, h) < 8:
            raise ValueError("UNRESOLVED")
        im = rgb[y : y + h, x : x + w]
        gray = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
        if wheels is None:
            a = self.locator.candidates(gray, "wheel")
            first = a[np.argmax(a[:, 0])]
            valid = abs(a[:, 1] - first[1]) > 0.2
            second = a[
                np.argmax(
                    np.where(valid, a[:, 0] - 0.6 * abs(a[:, 2] - first[2]), -np.inf)
                )
            ]
            wheels = np.stack([first, second])
        wheels = wheels[np.argsort(wheels[:, 1])]
        m = cv2.resize(
            mask[y : y + h, x : x + w], (80, 48), interpolation=cv2.INTER_NEAREST
        )
        g = cv2.resize(gray, (80, 48), interpolation=cv2.INTER_AREA).astype("f") / 255.0
        inner = cv2.erode(
            m, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0
        )
        # Contrast-normalized dark glazing proposals within the upper body. Avoid silhouette edges.
        band = inner[5:30]
        a = g[5:30]
        ref = float(cv2.mean(g, mask=inner)[0])
        ink = np.maximum(ref + 0.035 - a, 0) * band
        dy = np.abs(cv2.Sobel(g, -1, 0, 1))[5:30] * band
        dx = np.abs(cv2.Sobel(g, -1, 1, 0))[5:30] * band

        # Eight vertical slices retain spatial order across perspective changes.
        def block(z):
            return z.reshape(25, 8, 10).sum(2)

        mass = block(ink)
        total = mass.sum(0) + 1e-5
        yy = (np.arange(25) + 5.5) / 48
        centers = yy @ mass / total
        sd = np.sqrt(np.maximum(0, (yy**2) @ mass / total - centers**2))
        chunks = np.stack(
            [total / 250, centers, sd, block(dx).mean(0), block(dy).mean(0)]
        )
        gx = float((np.arange(80) + 0.5) @ ink.sum(0) / (80 * (ink.sum() + 1e-5)))
        gy = float(yy @ mass.sum(1) / (mass.sum() + 1e-5))
        glass = np.array(
            [gx, gy, float(ink.mean()), float(dx.mean()), float(dy.mean())]
        )
        base = np.r_[wheels[:, :5].ravel(), glass, chunks.ravel()]
        l, r = wheels[:, :5]
        sep = r[1] - l[1]
        relation = [
            sep,
            r[2] - l[2],
            (r[2] - l[2]) / max(sep, 0.05),
            np.log(l[4] / r[4]),
            sep / (l[4] + r[4]),
            gx - (l[1] + r[1]) / 2,
            gy - (l[2] + r[2]) / 2,
        ]
        for z in (l, r):
            _, u, v, p, q = z
            i = int(np.clip(u * 8, 0, 7))
            relation.extend(
                [
                    gx - u,
                    gy - v,
                    np.hypot(gx - u, gy - v),
                    v - centers[i],
                    (v - centers[i]) / q,
                    sd[i] / q,
                    float(m[min(47, int(v * 48)), min(79, int(u * 80))]),
                ]
            )
        for row in chunks:
            relation.extend(row[:4] - row[::-1][:4])
        return dict(
            cues=base.astype("f"),
            relations=np.asarray(relation, "f"),
            wheels=wheels[:, :5],
            glass=glass,
            frame=[x, y, w, h],
        )


def vector(shape, obs, mode):
    if mode == "outline":
        return shape
    if mode == "cues":
        return np.concatenate([shape, obs["cues"]])
    if mode == "relations":
        return np.concatenate([shape, obs["cues"], obs["relations"]])
    raise ValueError(mode)
