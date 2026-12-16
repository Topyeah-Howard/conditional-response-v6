import numpy as np
import cv2

cv2.setNumThreads(1)
SIDE = 96


def frame(mask):
    m = np.ascontiguousarray(mask > 0, dtype=np.uint8)
    x, y, w, h = cv2.boundingRect(m)
    if min(w, h) < 4 or m.sum() < 30:
        raise ValueError("UNRESOLVED")
    k = 83 / max(w, h)
    W, H = round(w * k), round(h * k)
    z = np.zeros((SIDE, SIDE), np.uint8)
    a = (SIDE - W) // 2
    b = (SIDE - H) // 2
    z[b : b + H, a : a + W] = cv2.resize(
        m[y : y + h, x : x + w], (W, H), interpolation=cv2.INTER_NEAREST_EXACT
    )
    return z


def cut(m, rng):
    x, y, w, h = cv2.boundingRect(m)
    u = int(x + w * rng.uniform(0.24, 0.76))
    d = round(w * rng.uniform(0.08, 0.18))
    r = m.copy()
    r[:, u - d : u + d] = 0
    return r


def features(m):
    # This observation model treats empty columns bracketed by visible parts as unknown.
    m = frame(m)
    x, y, w, h = cv2.boundingRect(m)
    z = m[y : y + h, x : x + w].astype("float32")
    v = z.any(axis=0)
    valid = np.ones_like(m)
    valid[:, x : x + w] = v
    f = cv2.resize(z, (20, 16), interpolation=cv2.INTER_AREA)
    top = z.argmax(0) / h
    bot = z[::-1].argmax(0) / h
    profile = np.stack([top, bot, z.mean(0), v]).astype("float32")
    profile[:3, ~v] = -0.25
    profile = cv2.resize(profile, (32, 4), interpolation=cv2.INTER_AREA)
    return (
        np.r_[np.full(8, w / h), f.ravel(), profile.ravel()].astype("float32"),
        m,
        valid,
    )
