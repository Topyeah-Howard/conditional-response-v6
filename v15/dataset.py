"""Train only on observed signals and a withheld RGB exposure."""

import numpy as np

from response import tokens
from scenes import sequence

TRAIN = 320


def training():
    rng = np.random.default_rng(763)
    xs = []
    cs = []
    ys = []
    for seed in range(TRAIN):
        rgb, t, v, *_ = sequence(seed)
        x, c = tokens(rgb[:-1], t, v)
        take = rng.choice(len(x), 640, replace=False)
        xs.append(x[take])
        cs.append(c[take])
        ys.append(rgb[-1].reshape(-1, 3)[take].astype("f") / 255)
    return tuple(np.concatenate(a) for a in (xs, cs, ys))
