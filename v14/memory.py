"""Re-segment a single query from a stored geometric partition. No query pose is supplied."""

import cv2
import numpy as np


def describe(im):
    det = cv2.SIFT_create(nfeatures=950, contrastThreshold=0.028)
    kp, des = det.detectAndCompute(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), None)
    if des is None:
        return np.empty((0, 2)), np.empty((0, 128), np.float32)
    return np.array([k.pt for k in kp], float), des


def remember(s):
    if s["status"] != "SELF_CALIBRATED":
        return None
    xy, des = describe(s["reference"])
    ij = np.rint(xy).astype(int)
    pid = s["layer"][ij[:, 1], ij[:, 0]]
    valid = pid >= 0
    a = xy[valid]
    rays = np.column_stack((a, np.ones(len(a)))) @ np.linalg.inv(s["K"]).T
    invz = (rays * s["normal"][pid[valid]]).sum(1)
    ok = invz > 0
    return dict(
        K=s["K"],
        normal=s["normal"],
        reference=s["reference"],
        layer=s["layer"],
        region=s["region"],
        uv=a[ok],
        xyz=rays[ok] / invz[ok, None],
        features=des[valid][ok],
    )


def correspond(bank, im):
    uv, d = describe(im)
    if len(uv) < 10 or len(bank["features"]) < 10:
        return None
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    pairs = matcher.knnMatch(bank["features"], d, k=2)
    ids = [(a.queryIdx, a.trainIdx) for a, b in pairs if a.distance < 0.70 * b.distance]
    if len(ids) < 10:
        return None
    ids = np.asarray(ids)
    unique = np.unique(ids[:, 1], return_index=True)[1]
    i, j = ids[unique].T
    if len(i) < 10:
        return None
    return bank["uv"][i], bank["xyz"][i], uv[j]


def pose_from_matches(matches, K):
    if matches is None:
        return None
    _, xyz, uv = matches
    keep = np.arange(len(xyz))
    for e in (10.0, 4.0, 2.5):
        try:
            good, r, t = cv2.solvePnP(
                xyz[keep], uv[keep], K, None, flags=cv2.SOLVEPNP_SQPNP
            )
            if not good:
                return None
            r, t = cv2.solvePnPRefineLM(xyz[keep], uv[keep], K, None, r, t)
            xy = cv2.projectPoints(xyz, r, t, K, None)[0].reshape(-1, 2)
        except cv2.error:
            return None
        error = np.linalg.norm(xy - uv, axis=1)
        keep = np.flatnonzero(error <= max(e, 1.8 * np.median(error)))
        if len(keep) < 8:
            return None
    kept = error <= 2.5
    if kept.sum() < max(0.50 * len(xyz), 8):
        return None
    rot = cv2.Rodrigues(r)[0]
    if np.any((xyz[kept] @ rot.T + t.ravel())[:, 2] <= 0):
        return None
    return rot, t.ravel(), int(kept.sum())


def transfer(bank, im, matches):
    """Single homography comparison with deterministic trimmed least squares."""
    if matches is None:
        return np.full(im.shape[:2], -1, np.int32)
    xy, _, uv = matches
    keep = np.arange(len(xy))
    for _ in range(4):
        M, _ = cv2.findHomography(xy[keep], uv[keep], 0)
        if M is None:
            return np.full(im.shape[:2], -1, np.int32)
        err = np.linalg.norm(
            cv2.perspectiveTransform(xy[:, None, :], M)[:, 0] - uv, axis=1
        )
        keep = np.where(err <= max(2.5, 1.8 * np.median(err)))[0]
        if len(keep) < 5:
            return np.full(im.shape[:2], -1, np.int32)
    return cv2.warpPerspective(
        bank["region"].astype("int16"),
        M,
        im.shape[1::-1],
        flags=cv2.INTER_NEAREST,
        borderValue=-1,
    ).astype("int32")


def retrieve(bank, im):
    if im.ndim != 3 or im.shape[-1] != 3 or im.dtype != np.uint8:
        raise ValueError("Expected an RGB image")
    h, w = im.shape[:2]
    empty = np.full((h, w), -1, np.int32)
    fail = dict(
        status="UNRESOLVED", region=empty, layer=empty, unchecked=empty, matched=0
    )
    if bank is None:
        return fail
    if im.shape != bank["reference"].shape:
        raise ValueError("Expected the same camera raster")
    K = bank["K"]
    corr = correspond(bank, im)
    pose = pose_from_matches(corr, K)
    if pose is None:
        return fail
    R, t, n = pose
    inv = np.linalg.inv(K)
    out = empty.copy()
    layer = empty.copy()
    best = np.full((h, w), np.inf, np.float32)
    projected = np.zeros_like(im)
    for i, normal in enumerate(bank["normal"]):
        M = K @ (R + np.outer(t, normal)) @ inv
        mask = (bank["layer"] == i).astype("uint8")
        if not mask.any():
            continue
        foreground = cv2.warpPerspective(mask, M, (w, h), flags=cv2.INTER_NEAREST) > 0
        y, x = np.where(foreground)
        rays = np.column_stack((x, y, np.ones(len(y)))) @ inv.T
        z = (1 + normal @ R.T @ t) / (rays @ (R @ normal))
        ok = (z > 0) & (z < best[y, x])
        y, x = y[ok], x[ok]
        best[y, x] = z[ok]
        part = cv2.warpPerspective(
            bank["region"].astype("int16"),
            M,
            (w, h),
            flags=cv2.INTER_NEAREST,
            borderValue=-1,
        )
        out[y, x] = part[y, x]
        layer[y, x] = i
        ref = cv2.warpPerspective(bank["reference"], M, (w, h))
        projected[y, x] = ref[y, x]
    unchecked = out.copy()
    # Refuse inconsistent local texture or colour, including newly occluded patches.
    err = cv2.absdiff(im, projected).astype("f").mean(2)
    support = (layer >= 0).astype("f")
    cost = cv2.blur(np.minimum(70.0, err) * support, (5, 5)) / np.maximum(
        cv2.blur(support, (5, 5)), 0.01
    )
    out[cost > 22] = -1
    layer[cost > 22] = -1
    return dict(
        status="REGISTERED",
        region=out,
        layer=layer,
        unchecked=unchecked,
        matched=n,
        R=R,
        t=t,
    )


def propose_complete(mask, unchecked):
    """Optional forced partition. This is a hypothesis, not new measured evidence."""
    if np.all(mask < 0):
        return mask.copy()
    from scipy.ndimage import distance_transform_edt

    _, idx = distance_transform_edt(mask < 0, return_indices=True)
    out = mask[tuple(idx)]
    # Large gaps around the field edge can be continued by a support spanning multiple sides.
    keys, count = np.unique(
        np.r_[out[0], out[-1], out[:, 0], out[:, -1]], return_counts=True
    )
    if count.max() > 0.75 * count.sum():
        bg = keys[count.argmax()]
        gap = (mask < 0).astype("uint8")
        _, cc = cv2.connectedComponents(gap, 8)
        border = np.unique(np.r_[cc[0], cc[-1], cc[:, 0], cc[:, -1]])
        out[(gap > 0) & np.isin(cc, border) & (unchecked < 0)] = bg
    return out


def changes(result):
    """Coherent contradictions inside remembered support, without assuming an object class.

    Unseen areas alone do not count as evidence for a new object.
    Negative IDs have no hypothesis. IDs are local to this output.
    """
    conflict = (result["unchecked"] >= 0) & (result["region"] < 0)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    core = cv2.morphologyEx(conflict.astype("uint8"), cv2.MORPH_OPEN, k)
    joined = cv2.morphologyEx(core, cv2.MORPH_CLOSE, k, iterations=2)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
    eligible = np.where(stats[1:, 4] >= max(36, conflict.size * 0.002))[0] + 1
    ids = np.full(n, -1, np.int32)
    ids[eligible] = np.arange(len(eligible))
    return np.where(conflict, ids[labels], -1)
