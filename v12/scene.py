"""Procedural test rigs and a small CPU pinhole renderer. RGB throughout."""

import numpy as np
import trimesh
from numba import njit

# 0 background, 1 paint, 2 glass, 3 tires, 4 trim, 5 rear lamp, 6 headlights
COLORS = np.array(
    [
        [244, 247, 251],
        [46, 170, 180],
        [28, 51, 73],
        [26, 32, 42],
        [189, 207, 218],
        [248, 55, 46],
        [255, 238, 168],
        [240, 180, 55],
        [34, 47, 56],
        [128, 186, 209],
    ],
    float,
)
PAINT = [
    [45, 176, 181],
    [221, 158, 60],
    [102, 149, 217],
    [117, 181, 118],
    [183, 136, 212],
]


def center(obj):
    v, f, m = obj
    return (np.asarray(v) - (v.max(0) + v.min(0)) / 2, np.asarray(f, dtype=np.int32), m)


def export(obj, path):
    v, f, m = obj
    trimesh.Trimesh(v, f, face_colors=COLORS[m].astype("uint8"), process=False).export(
        str(path)
    )


def camera(a, e):
    """World-to-camera rotation. Rows point right, down and forward."""
    a, e = np.deg2rad([a, e])
    ca, sa, ce, se = np.cos(a), np.sin(a), np.cos(e), np.sin(e)
    return np.array([[-sa, ca, 0], [se * ca, se * sa, -ce], [-ce * ca, -ce * sa, -se]])


def project(v, a, e, dist):
    p = v @ camera(a, e).T
    p[:, 2] += dist
    if p[:, 2].min() <= 0:
        raise ValueError("Object crosses the camera plane")
    return p[:, :2] / p[:, 2:], p[:, 2]


@njit(cache=True)
def raster(p, z, faces, mat, size):
    idx = np.zeros((size, size), np.int32)
    depth = np.full((size, size), np.inf)
    for k in range(len(faces)):
        i, j, l = faces[k]
        x, y = p[i]
        b, c = p[j]
        d, e = p[l]
        den = (b - x) * (e - y) - (c - y) * (d - x)
        if abs(den) < 1e-10:
            continue
        for row in range(
            max(0, int(np.ceil(min(y, c, e)))), min(size, int(max(y, c, e)) + 1)
        ):
            for col in range(
                max(0, int(np.ceil(min(x, b, d)))), min(size, int(max(x, b, d)) + 1)
            ):
                u = ((col - x) * (e - y) - (row - y) * (d - x)) / den
                v = ((row - y) * (b - x) - (col - x) * (c - y)) / den
                if u >= -1e-8 and v >= -1e-8 and u + v <= 1.00000001:
                    value = 1 / ((1 - u - v) / z[i] + u / z[j] + v / z[l])
                    if value < depth[row, col]:
                        depth[row, col] = value
                        idx[row, col] = k + 1
    return idx, depth


def render(
    obj,
    a,
    e,
    q,
    size=160,
    scale=0.86,
    shift=(0, 0),
    paint=0,
    light=1.0,
    rgb=True,
    tags=None,
):
    """q = camera distance / longest bounding-box side. Auto-frame via focal length."""
    v, f, m = obj
    dist = q * np.ptp(v, axis=0).max()
    p, z = project(v, a, e, dist)
    focal = size * scale / np.ptp(p, axis=0).max()
    pp = (size - 1) * 0.5 + size * np.array(shift) - focal * (p.max(0) + p.min(0)) / 2
    idx, depth = raster(p * focal + pp, z, f, m, size)
    ids = np.r_[0, m][idx]
    if not rgb:
        return ids
    pal = COLORS.copy()
    pal[1] = PAINT[paint]
    normals = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    normals /= np.maximum(1e-10, np.linalg.norm(normals, axis=1, keepdims=True))
    shading = (
        0.79 + 0.18 * normals[:, 2] + 0.10 * normals[:, 0] - 0.04 * normals[:, 1]
    ) * light
    lut = np.vstack([pal[0], pal[m] * shading[:, None]])
    if tags is not None:
        return lut[idx].clip(0, 255).astype("uint8"), np.r_[np.uint8(0), tags][idx]
    return lut[idx].clip(0, 255).astype("uint8"), ids, depth, focal, pp


def channels(ids):
    return np.stack(
        [ids > 0, (ids == 2) | (ids == 3) | (ids == 8), ids == 5], axis=-1
    ).astype("float32")


def image(obj, a, e, q, seed, occlude=True):
    """Random framing, illumination, pigment, sensor noise and missing stripe."""
    rng = np.random.default_rng(seed)
    sz = 256
    rgb, ids, *_ = render(
        obj,
        a,
        e,
        q,
        sz,
        rng.uniform(0.64, 0.89),
        rng.uniform(-0.045, 0.045, 2),
        int(rng.integers(5)),
        rng.uniform(0.87, 1.06),
    )
    obs = (rgb + rng.normal(0, 1.6, rgb.shape)).clip(0, 255).astype("uint8")
    occ = np.zeros_like(ids, bool)
    if occlude:
        y, x = np.nonzero(ids)
        cx = rng.uniform(0.25, 0.75) * np.ptp(x) + x.min()
        half = rng.uniform(0.072, 0.146) * np.ptp(x)
        occ[:, int(cx - half) : int(cx + half)] = True
        obs[occ] = COLORS[0]
    return obs, ids, occ
