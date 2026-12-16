"""Evaluation only. The test photos are rendered after mapping, with a different camera path."""

import cv2
import numpy as np

from simulate import T, motion_stream, render, scene


def generate(seed, case):
    model = scene(seed, "mixed")
    K, panels = model
    rng = np.random.default_rng(seed + 20002)
    for i, (im, m, n, v) in enumerate(panels):
        if case in ("islands", "coplanar", "colour", "hidden_edge"):
            if i:
                m[:] = 0
                x, y = [(78, 62), (237, 63), (87, 166), (235, 166)][i - 1]
                x, y = np.array([x, y]) + rng.integers(-8, 9, 2)
                cv2.ellipse(
                    m,
                    (int(x), int(y)),
                    (56, 38),
                    int(rng.integers(-21, 22)),
                    0,
                    360,
                    1,
                    -1,
                )
            n[:2] *= 1.35
        if case == "colour":
            tone = np.array(
                [
                    [92, 118, 168],
                    [240, 119, 70],
                    [61, 197, 127],
                    [241, 205, 72],
                    [180, 113, 213],
                ]
            )[i]
            im[:] = np.clip(tone + (im.astype(float) - 120) * 0.55, 0, 255).astype(
                "uint8"
            )
        if case in ("hidden_edge", "twin"):
            im[:] = panels[0][0]
    if case == "twin":
        # The same source texture is partitioned differently, giving identical frame zero.
        for i, (_, mask, _, _) in enumerate(panels):
            if i:
                mask[:] = 0
                center = [(78, 135), (220, 150), (173, 48), (70, 44)][i - 1]
                cv2.ellipse(mask, center, (53, 34), -10, 0, 360, 1, -1)
    if case == "coplanar":
        panels[2][2][:] = panels[1][2]
    return model


def observe(seed, case):
    model = generate(seed, case)
    frames = [render(model, t, "mixed") for t in T]
    new = render(model, 0.94, "alternate")
    return (
        [r[0] for r in frames],
        T.copy(),
        motion_stream("mixed"),
        frames[0][1].astype("int32"),
        new[0],
        new[1].astype("int32"),
    )
