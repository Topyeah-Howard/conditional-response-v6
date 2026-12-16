"""Only observed measurements can enter the rolling history or supply targets."""

import hashlib
from dataclasses import dataclass

import numpy as np

from model import decode, forward, loss
from response import D, T, tokens


@dataclass(frozen=True)
class Observation:
    time: float
    rgb: np.ndarray
    valid: np.ndarray


@dataclass(frozen=True)
class Expectation:
    time: float
    rgb: np.ndarray
    response: np.ndarray
    supported: np.ndarray


def clean(obs):
    if not isinstance(obs, Observation):
        raise TypeError("Only a sensor Observation can be committed")
    if (
        not np.isfinite(obs.time)
        or obs.rgb.ndim != 3
        or obs.rgb.shape[2] != 3
        or obs.rgb.dtype != np.uint8
    ):
        raise ValueError("Invalid RGB observation")
    if obs.valid.shape != obs.rgb.shape[:2] or obs.valid.dtype != bool:
        raise ValueError("A Boolean validity map is required")
    a = np.where(obs.valid[..., None], obs.rgb, 0)
    m = obs.valid.copy()
    a.flags.writeable = m.flags.writeable = False
    return Observation(float(obs.time), a, m)


def samples(x, c, target, support):
    take = np.flatnonzero(target.valid & support)
    return x[take], c[take], target.rgb.reshape(-1, 3)[take].astype("f") / 255


def checksum(arrays):
    digest = hashlib.sha256()
    for a in arrays:
        digest.update(np.ascontiguousarray(a).tobytes())
    return digest.hexdigest()


class Learner:
    """One neural state across clips. Optional replay contains earlier measured examples."""

    def __init__(self, weights, *, replay=None, steps=8, lr=0.00045, seed=133):
        self.weights = [a.copy() for a in weights]
        self.m = [np.zeros_like(w) for w in weights]
        self.v = [np.zeros_like(w) for w in weights]
        self.step = 0
        self.steps = steps
        self.lr = lr
        self.replay = replay
        self.rng = np.random.default_rng(seed)

    def digest(self):
        state = [
            *self.weights,
            *self.m,
            *self.v,
            np.array([self.step]),
            np.array(str(self.rng.bit_generator.state)),
        ]
        if self.replay is not None:
            state.extend(self.replay)
        return checksum(state)

    def _fit(self, batch):
        if len(batch[0]) == 0 or not self.steps:
            return
        for _ in range(self.steps):
            n = 96 if self.replay is not None else 192
            ids = self.rng.integers(len(batch[0]), size=n)
            data = [a[ids] for a in batch]
            if self.replay is not None:
                old = self.rng.integers(len(self.replay[0]), size=192 - n)
                data = [np.concatenate((a, b[old])) for a, b in zip(data, self.replay)]
            _, grads = loss(*data, self.weights)
            self.step += 1
            for j, g in enumerate(grads):
                self.m[j] = 0.9 * self.m[j] + 0.1 * g
                self.v[j] = 0.999 * self.v[j] + 0.001 * g * g
                self.weights[j] -= (
                    self.lr
                    / (1 - 0.9**self.step)
                    * self.m[j]
                    / (np.sqrt(self.v[j] / (1 - 0.999**self.step)) + 1e-8)
                )


class Stream:
    """Per-camera history. Forecasting is a pure read, including during a dropout."""

    def __init__(self, learner, motion):
        self.net = learner
        self.velocity = np.asarray(motion, float).copy()
        if self.velocity.shape != (2,) or not np.isfinite(self.velocity).all():
            raise ValueError("Invalid velocity")
        self.history = []

    def digest(self):
        return checksum(
            [np.array(self.net.digest()), self.velocity]
            + [a for s in self.history for a in (np.asarray(s.time), s.rgb, s.valid)]
        )

    def _inputs(self, time):
        if len(self.history) != T:
            raise ValueError("Need five measured frames")
        if not np.isfinite(time) or time <= self.history[-1].time:
            raise ValueError("Expected a future time")
        x, c = tokens(
            np.stack([f.rgb for f in self.history]),
            np.array([f.time for f in self.history] + [time]),
            self.velocity,
            np.stack([f.valid for f in self.history]),
        )
        # At least two valid source samples for one candidate, independent of predictions.
        support = (x[:, :, 3 * D : 4 * D].sum(1).max(1) >= 2).reshape(
            self.history[-1].valid.shape
        )
        return x, c, support

    def expect(self, time):
        x, c, support = self._inputs(time)
        rgb, d = decode(forward(x, self.net.weights)[0], c)
        return Expectation(
            time, rgb.reshape(*support.shape, 3), d.reshape(support.shape), support
        )

    def observe(self, observation):
        obs = clean(observation)
        if self.history and (
            obs.time <= self.history[-1].time
            or self.history[-1].rgb.shape != obs.rgb.shape
        ):
            raise ValueError("Non-increasing time or changed resolution")
        if not obs.valid.any():
            return dict(status="NO_OBSERVATION", measured=0, eligible=0, steps=0)
        before = self.net.step
        count = 0
        state = "WARMUP"
        if len(self.history) == T:
            x, c, support = self._inputs(obs.time)
            valid = samples(x, c, obs, support)
            count = len(valid[0])
            self.net._fit(valid)
            state = "UPDATED" if self.net.step > before else "OBSERVED_ONLY"
        self.history = (self.history + [obs])[-T:]
        return dict(
            status=state,
            measured=int(obs.valid.sum()),
            eligible=count,
            steps=self.net.step - before,
        )


def choose(stream, base, margin=0.10):
    """Read-only model selection using a measured past frame, with no future input."""
    if len(stream.history) != T:
        raise ValueError("Incomplete measured history")
    hist = stream.history
    # Insert an empty exposure in the largest time gap among the first four
    # observations. This preserves the decoder's input width without pseudo data.
    idx = int(np.argmax(np.diff([s.time for s in hist[:-1]]))) + 1
    blank = clean(
        Observation(
            (hist[idx - 1].time + hist[idx].time) / 2,
            np.zeros_like(hist[0].rgb),
            np.zeros_like(hist[0].valid),
        )
    )
    probe = Stream(stream.net, stream.velocity)
    probe.history = hist[:idx] + [blank] + hist[idx:-1]
    x, c, support = probe._inputs(hist[-1].time)
    x, c, y = samples(x, c, hist[-1], support)
    if len(x) < 64:
        return False, None, None
    take = np.linspace(0, len(x) - 1, min(len(x), 512), dtype=int)

    def error(w):
        rgb = decode(forward(x[take], w)[0], c[take])[0]
        return float(np.abs(rgb - y[take]).mean() * 255)

    old, new = error(base), error(stream.net.weights)
    return new + margin < old, old, new


class Observer(Stream):
    """A fixed reference and an online neural state. Only observe changes the state."""

    def __init__(self, net, motion, base):
        super().__init__(net, motion)
        self.base = [w.copy() for w in base]
        for w in self.base:
            w.flags.writeable = False

    def digest(self):
        return checksum([np.array(super().digest()), *self.base])

    def expect(self, time):
        active, _, _ = choose(self, self.base)
        if active:
            return super().expect(time)
        fixed = Stream(Learner(self.base, steps=0), self.velocity)
        fixed.history = self.history
        return fixed.expect(time)
