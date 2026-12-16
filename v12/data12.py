"""Data loading and deterministic composites. No photo is included in the release."""

from pathlib import Path
import json
import cv2
import numpy as np
from render11 import samples

ROWS = json.loads(Path("manifest.json").read_text())
TRAIN = [r for r in ROWS if r["part"] == "train"]
TEST = [r for r in ROWS if r["part"] not in ("train", "cal")]
CAL = [r for r in ROWS if r["part"] == "cal"]


def photo(r):
    return cv2.cvtColor(cv2.imread("images/" + r["id"] + ".png"), cv2.COLOR_BGR2RGB)


def pair(r):
    im = photo(r)
    m = cv2.imread("masks/" + r["id"] + ".png", 0)
    return im, cv2.resize(
        (m > 0).astype("uint8"), im.shape[1::-1], interpolation=cv2.INTER_NEAREST_EXACT
    )


def synthetic():
    rng = np.random.default_rng(8612)
    for i, (r, full, bare) in enumerate(samples("train")):
        if i % 3:
            continue
        im, tags = full if i % 2 else bare
        mask = (tags > 0).astype("uint8")
        if i % 4 == 0:
            bg = cv2.resize(photo(TRAIN[i % len(TRAIN)]), (224, 224))
        else:
            a, b = rng.integers(4, 42, 2)
            bg = cv2.resize(
                rng.integers(20, 251, (a, b, 3), dtype="uint8"),
                (224, 224),
                interpolation=cv2.INTER_CUBIC,
            )
        out = np.where(mask[:, :, None] > 0, im, bg)
        if i % 5 == 1:
            out = cv2.GaussianBlur(out, (3, 3), 0.65)
        if i % 5 == 2:
            out = np.clip(
                out.astype(float) + rng.normal(0, 2, out.shape), 0, 255
            ).astype("uint8")
        yield out, mask


def textured(r, bare):
    rng = np.random.default_rng(r["seed"] * 100 + r["view"])
    for _ in range(3):
        rng.random(3)
    bg = cv2.resize(
        rng.integers(65, 240, (11, 14, 3), dtype="uint8"),
        (224, 224),
        interpolation=cv2.INTER_CUBIC,
    )
    return np.where((bare[1] > 0)[:, :, None], bare[0], bg)
