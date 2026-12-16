"""Detailed procedural exterior meshes. All lengths are in metres, angles in degrees."""

import numpy as np
import trimesh
from functools import lru_cache
from scene import center


@lru_cache(maxsize=128)
def rings_topology(n, layers):
    a = np.arange(n * (layers - 1))
    b = a // n * n + (a + 1) % n
    j = np.arange(1, n - 1)
    return np.vstack(
        (
            np.c_[a, b, b + n],
            np.c_[a, b + n, a + n],
            np.c_[0 * j, j + 1, j],
            np.c_[j * 0, j, j + 1] + (layers - 1) * n,
        )
    ).astype(np.int32)


def panel(dims, r=0.02, bevel=0.0, k=4):
    """Rounded corners in local XY. Multiple section rings form the rim bevel."""
    a, b, h = np.array(dims) / 2
    r = min(r, a * 0.98, b * 0.98)
    t = np.linspace(0, np.pi / 2, k + 1)
    angle = np.concatenate([t + q * np.pi / 2 for q in range(4)])
    cx = np.repeat([1, -1, -1, 1], k + 1) * (a - r)
    cy = np.repeat([1, 1, -1, -1], k + 1) * (b - r)
    s = min(bevel, h * 0.95, r * 0.95)
    sections = (
        [(0, -h), (0, h)]
        if s == 0
        else [
            (s, -h),
            (0.293 * s, -h + 0.293 * s),
            (0, -h + s),
            (0, h - s),
            (0.293 * s, h - 0.293 * s),
            (s, h),
        ]
    )
    v = np.vstack(
        [
            np.c_[
                cx + (r - u) * np.cos(angle),
                cy + (r - u) * np.sin(angle),
                np.full(len(cx), z),
            ]
            for u, z in sections
        ]
    )
    return v, rings_topology(len(angle), len(sections))


@lru_cache(maxsize=8)
def unit_cyl(n):
    m = trimesh.creation.cylinder(1, 1, sections=n)
    return np.array(m.vertices), np.array(m.faces, dtype=np.int32)


class Builder:
    def __init__(self):
        self.v = []
        self.f = []
        self.mat = []
        self.tag = 0
        self.tags = []
        self.offset = 0

    def add(self, v, f, mat):
        self.v.append(v)
        self.f.append(f + self.offset)
        self.tags.append(np.full(len(f), self.tag, np.uint8))
        self.mat.append(np.full(len(f), mat, np.int32))
        self.offset += len(v)

    def part(self, p, d, m, r=0.02, bevel=0, k=3, axis="z", tilt=0):
        v, f = panel(d, r, bevel, k)
        if axis == "x":
            v = v[:, [2, 0, 1]]
        if axis == "y":
            v = v[:, [0, 2, 1]]
            v[:, 1] *= -1
        v = v + np.array(p)
        if tilt:
            v[:, 0] += tilt * (v[:, 2] - p[2])
        self.add(v, f, m)

    def rod(self, p, q, r, m, n=16):
        p = np.array(p)
        q = np.array(q)
        w = q - p
        length = np.linalg.norm(w)
        w = w / length
        u = np.cross(w, [0, 0, 1] if abs(w[2]) < 0.9 else [1, 0, 0])
        u /= np.linalg.norm(u)
        v, f = unit_cyl(n)
        xyz = v @ np.array([u * r, np.cross(w, u) * r, w * length]) + (p + q) / 2
        self.add(xyz, f, m)

    def mesh(self):
        return np.vstack(self.v), np.vstack(self.f), np.concatenate(self.mat)


def generate(group, seed):
    """0 urban bus, 1 conventional van, 2 coach. Same building blocks for all."""
    rng = np.random.default_rng(seed)

    def choose(a, b, c):
        return rng.uniform(*[a, b, c][group])

    l = choose((9.5, 12.25), (5.15, 6.2), (10.5, 12.35))
    w = choose((2.39, 2.56), (1.86, 2.12), (2.4, 2.57))
    h = choose((2.88, 3.13), (1.9, 2.28), (3.25, 3.55))
    front = choose((1, 7), (19, 32), (7, 15))
    rear = choose((0.1, 4), (6, 13), (3, 8))
    tilt = np.tan(np.deg2rad([front, rear]))
    mirror = choose((0.29, 0.48), (0.17, 0.26), (0.28, 0.44))
    # Both long and short mirror arrangements occur within the bus group.
    hanging = bool(rng.integers(2)) if group != 1 else False
    b = Builder()
    P = b.part
    R = b.rod
    base = h * 0.12
    waist = h * (0.40 if group != 1 else 0.49)

    def end(s, z):
        return s * (l * 0.5 - tilt[int(s < 0)] * np.maximum(0, z - waist))

    v, f = panel((l, w, h - base), 0.19, 0.104, 13)
    v[:, 2] += (h + base) / 2
    # Add waist ring between bevels so the slope starts at the correct height.
    n = len(v) // 6
    row = v[2 * n : 3 * n].copy()
    row[:, 2] = waist
    v = np.vstack([v[: 3 * n], row, v[3 * n :]])
    for s in (-1, 1):
        which = s * v[:, 0] > 0
        v[which, 0] += end(s, v[which, 2]) - s * l * 0.5
    b.add(v, rings_topology(n, 7), 1)
    P((0, 0, 0.117 * h), (0.82 * l, 0.77 * w, 0.11 * h), 3, 0.07)
    # Lower trim, wheels, hubs, lug nuts and wheel arch edging
    axles = [-0.303, 0.267 if group == 0 else 0.327]
    if group == 2:
        axles = [-0.349, -0.231, 0.328]
    tire = choose((0.45, 0.5), (0.315, 0.36), (0.46, 0.51))
    for s in [-1, 1]:
        P((0, s * w * 0.5, waist - 0.05), (l - 0.44, 0.068, 0.022), 4, 0.017, axis="y")
        for j_axle, x0 in enumerate(axles):
            b.tag = 10 + j_axle + int(s > 0) * 3
            x = x0 * l

            def disc(d1, d2, r, m, dx=0, dz=0, n=56):
                R(
                    (x + dx, s * (w / 2 + d1), tire + dz),
                    (x + dx, s * (w / 2 + d2), tire + dz),
                    r,
                    m,
                    n,
                )

            disc(-0.24, 0.032, tire, 3)
            disc(0.022, 0.05, tire * 0.69, 3)
            disc(0.038, 0.069, tire * 0.588, 4)
            disc(0.067, 0.087, tire * 0.34, 3)
            disc(0.086, 0.11, tire * 0.236, 4)
            for j in range(10):
                a = j * np.pi / 5
                disc(
                    0.063,
                    0.075,
                    tire * 0.073,
                    3,
                    tire * 0.456 * np.cos(a),
                    tire * 0.456 * np.sin(a),
                    12,
                )
                disc(
                    0.083,
                    0.1,
                    tire * 0.027,
                    4,
                    tire * 0.284 * np.cos(a),
                    tire * 0.284 * np.sin(a),
                    10,
                )
            a = np.linspace(0, np.pi, 23)
            path = np.c_[
                x + tire * 1.06 * np.cos(a),
                np.full(len(a), s * (w / 2 + 0.023)),
                tire + 1.06 * tire * np.sin(a),
            ]
            for u, v in zip(path, path[1:]):
                R(u, v, 0.021, 3, 8)
        b.tag = 0
        # Window gaskets, vents, split glass entry doors
        left = end(-1, h) + 0.235
        right = end(1, h) - 0.235
        count = int(round((right - left) / [1.26, 1.18, 1.55][group]))
        pitch = (right - left) / count
        for j in range(count):
            x = right - pitch * (j + 0.5)
            door = s == -1 and group == 0 and j in (0, count // 2)
            high = 0.90 * h
            low = h * (0.146 if door else (0.56 if group == 2 else 0.49))
            if group == 1:
                low = 0.56 * h
            z = (low + high) / 2
            P(
                (x, s * (w / 2 + 0.005), z),
                (pitch - 0.016, high - low, 0.029),
                3,
                0.062,
                0.005,
                5,
                "y",
            )
            if door:
                for side in (-1, 1):
                    P(
                        (x + side * pitch * 0.241, s * (w / 2 + 0.024), z),
                        (pitch * 0.434, high - low - 0.125, 0.024),
                        2,
                        0.045,
                        0.005,
                        4,
                        "y",
                    )
                    R(
                        (x + 0.055 * side, s * (w / 2 + 0.056), z - 0.18),
                        (x + 0.055 * side, s * (w / 2 + 0.056), z + 0.23),
                        0.013,
                        4,
                    )
                P(
                    (x, s * (w / 2 + 0.06), low - 0.022),
                    (pitch, 0.045, 0.11),
                    7,
                    0.015,
                    axis="y",
                )
            else:
                P(
                    (x, s * (w / 2 + 0.022), z),
                    (pitch - 0.092, high - low - 0.088, 0.022),
                    2,
                    0.062,
                    0.006,
                    5,
                    "y",
                )
                if group == 0:
                    P(
                        (x, s * (w / 2 + 0.036), high - 0.244),
                        (pitch - 0.05, 0.027, 0.017),
                        3,
                        0.01,
                        axis="y",
                    )
            if j % 2 == 0:
                P(
                    (x, s * (w / 2 + 0.029), 0.937 * h),
                    (0.112, 0.042, 0.037),
                    7,
                    0.018,
                    axis="y",
                )
        if group != 1:
            for j in range(9):
                P(
                    (-l * 0.42, s * (w / 2 + 0.016), 0.21 * h + j * 0.054),
                    (0.085 * l, 0.023, 0.045),
                    3,
                    0.009,
                    axis="y",
                )
        b.tag = 20 + int(s > 0)
        # Mirror mount, curved multi-segment support, actual housing and separate glass.
        side = w / 2
        z = h * (0.884 if hanging else 0.615)
        x = end(1, z) - 0.19
        P((x, s * side, z), (0.166, 0.184, 0.086), 8, 0.052, 0.02, 5, "y")
        p1 = np.array([x, s * (side + 0.02), z])
        p2 = np.array(
            [x + 0.10, s * (side + mirror * 0.69), z + (0.12 if hanging else 0.02)]
        )
        p3 = np.array([x + 0.155, s * (side + mirror), z + (-0.12 if hanging else 0.1)])
        path = np.array(
            [
                (1 - t) ** 2 * p1 + 2 * t * (1 - t) * p2 + t * t * p3
                for t in np.linspace(0, 1, 10)
            ]
        )
        for a, c in zip(path, path[1:]):
            R(a, c, 0.032 if group != 1 else 0.021, 8)
        mh = 0.48 if group != 1 else 0.182
        mw = 0.212 if group != 1 else 0.23
        xm, ym, zm = p3
        zm += (-1 if hanging else 1) * mh * 0.43
        P((xm, ym, zm), (mw, mh, 0.147), 8, 0.067, 0.038, 10, "x")
        P(
            (xm - 0.075, ym, zm),
            (mw - 0.026, mh - 0.032, 0.019),
            9,
            0.038,
            0.005,
            9,
            "x",
        )
        if group != 1:
            P((xm - 0.089, ym, zm - 0.11), (mw - 0.02, 0.018, 0.02), 8, 0.007, axis="x")
            P(
                (xm + 0.074, ym, zm - 0.04),
                (mw - 0.044, 0.035, 0.012),
                7,
                0.009,
                axis="x",
            )
        b.tag = 0
    # Front and rear glazing, sign, bumpers, lamps, radiator slats
    for s in (-1, 1):
        slope = -s * tilt[int(s < 0)]

        def face(y, z, wide, tall, thick, m, off=0.0, rad=0.035):
            P(
                (end(s, z) + s * off, y, z),
                (wide, tall, thick),
                m,
                rad,
                min(0.009, thick * 0.28),
                5,
                "x",
                slope if z >= waist else 0,
            )

        lo = waist + 0.035 if s == 1 else 0.54 * h
        high = h * (0.92 if group != 1 else 0.907)
        face(0, (lo + high) / 2, w - 0.265, high - lo, 0.047, 3, 0.012, 0.115)
        top = high - (0.216 if s == 1 and group != 1 else 0.06)
        face(0, (lo + top) / 2, w - 0.342, top - lo - 0.072, 0.029, 2, 0.04, 0.087)
        if s == 1 and group != 1:
            face(0, high - 0.122, 1.42, 0.148, 0.026, 7, 0.044, 0.029)
            for j in range(11):
                face(
                    -0.57 + 0.12 * j, high - 0.12, 0.042, 0.093, 0.009, 3, 0.061, 0.006
                )
        face(0, h * 0.175, w - 0.128, h * 0.097, 0.164, 4, 0.02, 0.06)
        face(0, h * 0.19, 0.5, 0.137, 0.034, 3, 0.115, 0.022)
        for j in range(6 if s > 0 else 9):
            face(0, 0.27 * h + 0.041 * j, w * 0.46, 0.023, 0.042, 3, 0.017, 0.009)
        for side in [-1, 1]:
            face(
                side * (w * 0.5 - 0.345),
                h * 0.317,
                0.363,
                0.315,
                0.068,
                3,
                0.032,
                0.058,
            )
            for a in [-1, 1]:
                y = side * (w * 0.5 - 0.344) + a * 0.072
                R(
                    (end(s, 0.32 * h) + s * 0.06, y, 0.32 * h),
                    (end(s, 0.32 * h) + s * 0.086, y, 0.32 * h),
                    0.062,
                    6 if s == 1 else 5,
                    32,
                )
            face(
                side * (w * 0.5 - 0.345),
                h * 0.282,
                0.283,
                0.034,
                0.036,
                7 if s > 0 else 5,
                0.073,
                0.011,
            )
            if s == 1:

                def wiper(y, z):
                    return (end(1, z) + 0.085, y, z)

                R(
                    wiper(side * 0.68, lo + 0.02),
                    wiper(side * 0.39, lo + 0.23),
                    0.014,
                    3,
                )
                R(
                    wiper(side * 0.71, lo + 0.065),
                    wiper(side * 0.16, lo + 0.377),
                    0.018,
                    3,
                )
            else:
                face(
                    side * (w * 0.5 - 0.165),
                    h * 0.695,
                    0.062,
                    h * 0.278,
                    0.061,
                    5,
                    0.025,
                    0.027,
                )
    if group != 1:
        P((-0.092 * l, 0, h + 0.095), (0.365 * l, w * 0.68, 0.212), 4, 0.19, 0.082, 10)
        for x in (-0.18 * l, -0.03 * l):
            R((x, 0, h + 0.188), (x, 0, h + 0.217), 0.51, 3, 64)
            for a in np.linspace(0, np.pi, 14, endpoint=False):
                dv = 0.489 * np.array([np.cos(a), np.sin(a), 0])
                pt = np.array([x, 0, h + 0.223])
                R(pt - dv, pt + dv, 0.009, 4, 8)
            R((x, 0, h + 0.212), (x, 0, h + 0.236), 0.109, 4, 32)
        P((l * 0.26, 0, h + 0.03), (0.78, 0.65, 0.104), 4, 0.087, 0.03)
    obj = b.mesh()
    return obj, dict(
        part_tags=np.concatenate(b.tags),
        length=l,
        width=w,
        height=h,
        front=front,
        rear=rear,
        waist=waist,
        mirror=mirror,
        hanging=hanging,
    )


def body(group, seed):
    return center(generate(group, seed)[0])


def export(obj, path):
    from scene import COLORS

    v, f, m = obj
    model = trimesh.Trimesh(v, f, face_colors=COLORS[m].astype("uint8"), process=False)
    model.export(str(path))
