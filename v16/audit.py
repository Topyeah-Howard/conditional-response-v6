"""Replay with altered missing bytes and arbitrary forecasts. Verify learned state equality."""

import numpy as np

from bench import ADAPT, INIT, OUT, save
from data import clip, measured
from model import load
from online import Learner, Observation, Observer, checksum


def run():
    rows = []
    rng = np.random.default_rng(22)
    for seed in INIT:
        w = load(f"weights/decoder{seed}.npz")
        left = Learner(w)
        right = Learner(w)
        for i in ADAPT:
            data = clip(i, "shift", 4, True)
            a, b = [Observer(net, data[2], w) for net in (left, right)]
            for j, obs in enumerate(measured(data)):
                trash = rng.integers(0, 256, obs.rgb.shape, dtype=np.uint8)
                missing = ~obs.valid
                safe = Observation(
                    obs.time, np.where(missing[..., None], 0, obs.rgb), obs.valid
                )
                corrupt = Observation(
                    obs.time, np.where(missing[..., None], trash, obs.rgb), obs.valid
                )
                before = a.digest()
                if j == 7:
                    # Predictions are mutable outputs. Their values may never be fed back.
                    forecast = b.expect(obs.time + 0.6)
                    forecast.rgb[:] = 1
                    forecast.response[:] = 0
                    assert b.digest() == before
                a.observe(safe)
                b.observe(corrupt)
                assert a.digest() == b.digest()
                if missing.all():
                    assert a.digest() == before
                if j >= 5:
                    rows.append(
                        dict(
                            init=seed,
                            scene=i,
                            frame=j,
                            hidden_pixels=int(missing.sum()),
                            before=before,
                            after=a.digest(),
                            altered_after=b.digest(),
                            same=int(a.digest() == b.digest()),
                        )
                    )
        assert checksum(left.weights) == checksum(load(OUT / f"direct{seed}.npz"))
        print(seed, "exact checkpoint match", flush=True)
    save("invariance", rows)


if __name__ == "__main__":
    run()
