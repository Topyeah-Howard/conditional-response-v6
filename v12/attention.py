"""A stateful RGB-only foreground estimator. Each instance owns one stream."""

import numpy as np, cv2
from sensors import N, T, GRID, weights, load, sense, coarse, probes, forward
from segment import component, resize


def tiles(a):
    return cv2.resize(a, (GRID, GRID), interpolation=cv2.INTER_AREA)


def expand(m):
    return cv2.resize(m.astype("uint8"), (N, N), interpolation=cv2.INTER_NEAREST) > 0


def rank_tiles(priority, eligible, count):
    order = np.argsort(-np.where(eligible, priority, -np.inf).ravel(), kind="stable")
    chosen = np.zeros_like(eligible)
    chosen.flat[order[: min(int(eligible.sum()), count)]] = True
    return chosen


def schedule(p, conflict, change, cached, age, policy, limit, t, threshold):
    # Salience is based on the dominant connected region and possible additional regions.
    obj = component(p, threshold)
    near = tiles(cv2.dilate(obj, np.ones((17, 17), np.uint8)).astype("f"))
    support = tiles(p)
    unclear = tiles(np.maximum(0, 1 - np.abs(p - threshold) / 0.48))
    edge = tiles(cv2.dilate(p, None, iterations=4) - cv2.erode(p, None, iterations=4))
    uncertainty = np.clip(0.7 * unclear + 0.35 * edge + 0.5 * conflict, 0, 1)
    interest = 0.23 + 0.45 * near + 0.32 * support
    known = (uncertainty < 0.24) & (support > 0.65)
    novelty = np.minimum(1, change / 22)
    score = interest * (uncertainty + 0.15 * support) + novelty * (
        0.32 + 0.53 * interest
    )
    score *= np.where(known & (novelty < 0.15), 0.25, 1.0)
    if policy == "coarse":
        keep = np.zeros_like(known)
    elif policy == "dense":
        keep = np.ones_like(known)
    else:
        eligible = ~cached
        if t:
            # Allow stable but unresolved evidence to accrue fine probes over time.
            quota = max(1, round(0.14 * limit)) if limit else 0
            limit = min(limit, quota + int(((novelty > 0.12) & eligible).sum()))
        if policy == "uniform":
            pos = np.arange(GRID * GRID).reshape(known.shape)
            keep = rank_tiles(
                ((pos * 97 + t * 59) % 256).astype(float), eligible, limit
            )
        else:
            patrol = max(1, limit // 10) if limit > 2 else 0
            keep = rank_tiles(score, eligible, limit - patrol)
            keep |= rank_tiles(age + score * 0.1, eligible & ~keep, patrol)
    return keep, score, known, uncertainty


class Attention:
    def __init__(self, policy="adaptive", budget=0.25):
        if policy not in ("coarse", "uniform", "adaptive", "dense"):
            raise ValueError(policy)
        if not 0 <= budget <= 1:
            raise ValueError("budget outside [0,1]")
        self.policy = policy
        self.limit = int(256 * budget)
        self.w = weights()
        self.net = load("fine.npz")
        self.reset()

    def reset(self):
        self.alternatives = None
        self.t = 0
        self.source = None
        self.age = np.zeros((GRID, GRID), np.float32)
        self.measured = np.zeros((N, N, 3), np.uint8)
        self.prior = np.zeros((N, N), np.float32)
        self.cache = np.zeros((N, N), np.float32)
        self.valid = np.zeros((GRID, GRID), bool)

    def __call__(self, rgb):
        if (
            rgb.ndim != 3
            or rgb.shape[-1] != 3
            or rgb.dtype != np.uint8
            or min(rgb.shape[:2]) < 8
        ):
            raise ValueError("RGB uint8, at least 8 x 8")
        if self.t and self.shape != rgb.shape:
            self.reset()
        self.shape = rgb.shape
        im = resize(rgb, N)
        change = np.zeros_like(self.age)
        if self.t:
            change = tiles(cv2.absdiff(im, self.source).astype("f").mean(2))
            if np.mean(change > 16) > 0.55:
                self.reset()
        if not self.t:
            self.source = im.copy()
            change.fill(0)
        reuse = (
            self.t
            and change.max() < 1.5
            and self.skip < 5
            and self.policy in ("adaptive", "uniform")
        )
        if reuse:
            p, conflict, domain = self.history
            self.skip += 1
        else:
            _, p, conflict, domain = coarse(sense(rgb), self.w)
            if self.t:
                delta = tiles(np.abs(p - self.prior))
                self.valid &= delta < 0.055
            self.history = (p, conflict, domain)
            self.skip = 0
            self.source = im.copy()
        threshold = 0.50 if domain > 0.5 else 0.385
        if self.t and self.policy in ("adaptive", "uniform"):
            self.valid &= (
                tiles(cv2.absdiff(im, self.measured).astype("f").mean(2)) < 2.5
            )
        self.age += 1
        self.valid &= self.age < 12
        keep, score, known, uncertainty = schedule(
            p,
            conflict,
            change,
            self.valid,
            self.age,
            self.policy,
            self.limit,
            self.t,
            threshold,
        )
        idx = np.flatnonzero(expand(keep))
        if len(idx):
            response = forward(probes(im, p, idx, domain), self.net)
            self.cache.ravel()[idx] = response
            self.measured.reshape(-1, 3)[idx] = im.reshape(-1, 3)[idx]
            self.prior.ravel()[idx] = p.ravel()[idx]
            self.valid |= keep
            self.age[keep] = 0
        q = np.where(expand(self.valid), self.cache, p)
        smooth = cv2.GaussianBlur(q, (5, 5), 0.8)
        self.alternatives = (smooth, threshold)
        mask = component(smooth, threshold)
        self.t += 1
        self.trace = dict(
            count=int(keep.sum()),
            cached=int(self.valid.sum() - keep.sum()),
            reuse=bool(reuse),
            rendered=float(domain),
            stable_target=int(known.sum()),
            stable_selected=int((known & keep).sum()),
            ambiguous=int((uncertainty > 0.5).sum()),
            ambiguous_selected=int(((uncertainty > 0.5) & keep).sum()),
            changed=int((change > 3).sum()),
            changed_selected=int(((change > 3) & keep).sum()),
        )
        self.maps = dict(
            selected=keep,
            priority=score,
            change=change,
            known=known,
            uncertainty=uncertainty,
            coarse=p,
        )
        return cv2.resize(mask, rgb.shape[1::-1], interpolation=cv2.INTER_NEAREST_EXACT)

    def multiple(self):
        """Optional foreground union. No instance identities or class labels are inferred."""
        if self.alternatives is None:
            raise ValueError("Process a frame first")
        p, threshold = self.alternatives
        mask = (p >= threshold).astype("uint8")
        n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
        if n < 2:
            return np.zeros(self.shape[:2], "uint8")
        mass = np.bincount(lab.ravel(), weights=p.ravel(), minlength=n)
        mass[0] = 0.0
        keep = (mass >= 0.09 * mass.max()) & (stats[:, 4] >= 0.003 * N * N)
        keep[np.argmax(mass)] = True
        return cv2.resize(
            keep[lab].astype("uint8"),
            self.shape[1::-1],
            interpolation=cv2.INTER_NEAREST_EXACT,
        )
