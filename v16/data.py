"""Sensor-side examples and synthetic missing-readout schedules."""

import numpy as np

from online import Learner, Observation, Stream, samples
from scenes import W, sequence


def clip(seed, mode="shift", extra=0, drop=False):
    f, t, v, l, d = sequence(seed, mode, extra)
    valid = np.ones(f.shape[:3], bool)
    if drop:
        rng = np.random.default_rng(seed + 859)
        for i in range(5, len(t)):
            if i == 7:
                valid[i] = False
            elif i in (5, 8):
                x = int(rng.integers(0, W - 23))
                valid[i, :, x : x + 24] = False
    return f, t, v, valid, l, d


def measured(clip):
    f, t, v, m, *_ = clip
    return [Observation(ti, a, b) for ti, a, b in zip(t, f, m)]


def warm(net, recording):
    stream = Stream(net, recording[2])
    for obs in measured(recording)[:5]:
        stream.observe(obs)
    return stream


def example(seed, mode):
    a = clip(seed, mode)
    s = warm(Learner([]), a)
    x, c, support = s._inputs(a[1][5])
    return x, c, support, measured(a)[5], a[4][5], a[5]


def archive(seeds):
    stored = []
    for seed in seeds:
        x, c, ok, obs, *_ = example(seed, "standard")
        batch = samples(x, c, obs, ok)
        take = np.random.default_rng(seed).choice(len(batch[0]), 256, replace=False)
        stored.append(tuple(v[take] for v in batch))
    return tuple(np.concatenate(items) for items in zip(*stored))
