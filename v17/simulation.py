"""Independent patches with stable registration. Ground truth is held by the scorer."""

import cv2
import numpy as np

from attention import Reading

cv2.setNumThreads(1)
N, H, W = 24, 12, 29


def trial(seed, stress=False, extended=False):
    rng = np.random.default_rng(seed)
    scene = "registered-" + str(seed)
    order = rng.permutation(N)
    changed, wrong, flash, blocked = order[:4], order[4:7], order[7:11], order[11:13]
    weak = np.r_[wrong, order[13:16]]
    initial = rng.uniform(2, 12, N)
    alt = np.where(initial > 7, initial - 4.6, initial + 4.6)
    base = initial.copy()
    # Miscalibrated initial sampling on a few regions simulates a faulty early reading.
    base[wrong] = alt[wrong]
    final = initial.copy()
    final[np.r_[changed, blocked]] = alt[np.r_[changed, blocked]]
    if stress:
        final[changed] = initial[changed] + np.where(initial[changed] > 7, -1.2, 1.2)
    # Two references, twelve readouts and one withheld probe.
    stream = []
    texture = rng.standard_normal((N, H, W + 18, 3)).astype("f")
    for j in range(N):
        texture[j] = cv2.GaussianBlur(texture[j], (5, 5), 0.78)
    texture = np.clip(128 + texture * 110, 0, 255)
    for t in range(-2, 13):
        visible = np.ones(N, bool)
        field = final.copy()
        if t < 0:
            field = base.copy()
        if t == -1:
            visible[weak] = False
        if 0 <= t < 12:
            visible[blocked] = False
            if t == 5:
                visible[:] = False
            if t in (range(1, 7) if extended else [1, 2, 3] if stress else [1]):
                field[flash] = alt[flash]
        vel = rng.uniform(0.62, 0.91)
        time = np.r_[0, np.sort(rng.uniform(0.1, 0.9, 3)), 1.0, rng.uniform(1.09, 1.22)]
        frames = np.empty((N, 6, H, W, 3), "uint8")
        # Constant lateral camera motion. Each region is a registered planar sample.
        x, y = np.meshgrid(np.arange(W, dtype="f"), np.arange(N * H, dtype="f"))
        for k, s in enumerate(time):
            u = (x + np.repeat(field, H)[:, None] * s * vel).astype("f")
            rgb = cv2.remap(texture.reshape(N * H, W + 18, 3), u, y, cv2.INTER_LINEAR)
            noise = rng.normal(0, 6 if stress else 2.5, rgb.shape)
            frames[:, k] = (
                np.clip(rgb + noise, 0, 255).reshape(N, H, W, 3).astype("uint8")
            )
        frames[~visible] = 0
        stream.append(Reading(scene, float(t), time, vel, frames, visible))
    roles = np.full(N, "stable", dtype="<U12")
    for ids, k in [
        (changed, "change"),
        (wrong, "error"),
        (flash, "flash"),
        (blocked, "unseen"),
    ]:
        roles[ids] = k
    return stream, roles, initial, final
