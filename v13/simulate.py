"""Analytic camera trajectory and plane rendering, independent of the estimator."""

import numpy as np
import cv2
from scipy.spatial.transform import Rotation

H, W = 224, 320
O = np.array([(W - 1) * 0.5, (H - 1) * 0.5])
T = np.array([0, 0.061, 0.182, 0.240, 0.389, 0.504, 0.548, 0.71])
FUTURE = 1.02


def path(t, mode):
    t = np.atleast_1d(t)
    x = 0.40 * t + 0.041 * np.sin(8 * t)
    y = 0.10 * np.sin(5 * t) + 0.06 * t
    z = 0.07 * t + 0.012 * np.sin(4 * t)
    pitch = 0.054 * np.sin(6 * t)
    yaw = 0.076 * np.sin(4 * t) + 0.04 * t
    roll = 0.039 * np.sin(5.5 * t)
    if mode == "alternate":
        x = 0.36 * t + 0.048 * np.sin(6.1 * t)
        y = -0.07 * np.sin(5.8 * t)
        z = 0.1 * t
        yaw = -0.081 * np.sin(4.8 * t)
        pitch = 0.055 * np.sin(4.5 * t) + 0.01 * t
        roll = -0.04 * np.sin(6.7 * t)
    if mode == "roll":
        pitch = yaw = z = np.zeros(len(t))
    P = np.stack((x, y, z), axis=1)
    if mode == "rotate":
        P *= 0
    R = Rotation.from_euler("xyz", np.stack((pitch, yaw, roll), axis=1)).as_matrix()
    return P, R


def motion_stream(mode):
    times = np.arange(-40, 251) / 200
    delta = 1e-5
    p1, r1 = path(times - delta, mode)
    p2, r2 = path(times + delta, mode)
    omega = Rotation.from_matrix(r1.transpose(0, 2, 1) @ r2).as_rotvec() / (2 * delta)
    return np.column_stack((times, (p2 - p1) / (2 * delta), omega))


def scene(seed, mode="mixed"):
    rng = np.random.default_rng(seed)
    f = rng.uniform(245, 395)
    K = np.array([[f, 0, O[0]], [0, f, O[1]], [0, 0, 1.0]])
    # All planes use the same colour and texture distribution.
    layout = [
        (0, 0, W, H),
        (24, 30, 134, 131),
        (157, 17, 298, 112),
        (110, 121, 257, 210),
        (209, 86, 304, 162),
    ]
    planes = []
    n = 3 + seed % 3
    order = rng.permutation(n - 1)
    depths = np.r_[
        rng.uniform(9, 12),
        np.geomspace(2.35, 6.8, n - 1)[order] * rng.uniform(0.94, 1.06),
    ]
    for i, (x, y, u, v) in enumerate(layout[:n]):
        mask = np.ones((H, W), np.uint8)
        if i:
            mask[:] = 0
            poly = np.array(
                [[x + 8, y], [u, y + 6], [u - 4, v], [x, v - 7]]
            ) + rng.integers(-11, 12, (4, 2))
            cv2.fillConvexPoly(mask, poly.astype("int32"), 1)
        tex = rng.normal(125, 54, (H // 2, W // 2))
        tex = cv2.resize(tex, (W, H), interpolation=cv2.INTER_CUBIC)
        tex += cv2.resize(
            rng.normal(0, 21, (14, 20)), (W, H), interpolation=cv2.INTER_CUBIC
        )
        image = (
            np.stack([tex * 0.86, tex * 0.98 + 7, tex + 14], axis=-1)
            .clip(0, 255)
            .astype("uint8")
        )
        if mode == "blank":
            image[:] = 137
        plane = np.r_[rng.uniform(-0.095, 0.095, 2), 1.0] / depths[i]
        speed = (
            np.array([0.17, -0.11, 0.0]) if i == 1 and mode == "moving" else np.zeros(3)
        )
        planes.append((image, mask, plane, speed))
    return K, planes


def render(model, t, mode):
    K, planes = model
    P, R = path(t, mode)
    P, R = P[0], R[0]
    inv = np.linalg.inv(K)
    rgb = np.zeros((H, W, 3), np.uint8)
    tags = np.full((H, W), -1, np.int16)
    hs = []
    for image, mask, normal, speed in planes:
        hs.append(K @ R.T @ (np.eye(3) - np.outer(P - speed * t, normal)) @ inv)
    for i in np.argsort([p[2][2] for p in planes]):
        im, m, _, _ = planes[i]
        h = hs[i]
        valid = (
            cv2.warpPerspective(
                m,
                h,
                (W, H),
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_REPLICATE if i == 0 else cv2.BORDER_CONSTANT,
            )
            > 0
        )
        rgb[valid] = cv2.warpPerspective(
            im, h, (W, H), borderMode=cv2.BORDER_REFLECT101
        )[valid]
        tags[valid] = i
    return rgb, tags, np.array(hs)


def sequence(seed, mode):
    model = scene(seed, mode)
    images = [render(model, t, mode) for t in [*T, FUTURE]]
    return model, images, motion_stream(mode)
