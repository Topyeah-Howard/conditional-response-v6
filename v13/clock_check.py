"""Clock audit on additional scenes using a different camera path."""

from simulate import scene, render, T, FUTURE
from evaluate import labels, save
from spatial import infer
from sync import offset
from time import perf_counter
import numpy as np
import simulate


def run():
    rows = []
    for seed in range(18001, 18013):
        rng = np.random.default_rng(seed)
        model = scene(seed, "mixed")
        times = T.copy()
        times[1:-1] += rng.uniform(-0.013, 0.013, len(T) - 2)
        mode = "alternate"
        views = [render(model, t, mode) for t in times]
        frames = [item[0] for item in views]

        def depth_error(state):
            if state.get("depth") is None:
                return None
            ok = state["valid"]
            points = state["reference"][ok]
            lab = labels(points, views[0][1])
            normal = np.array([a[2] for a in model[1]])[lab]
            q = (
                np.column_stack((points, np.ones(len(points))))
                @ np.linalg.inv(model[0]).T
            )
            return np.median(
                np.abs(state["depth"][ok] * np.sum(q * normal, axis=1) - 1)
            )

        for truth in [0.0, rng.uniform(0.008, 0.088), rng.uniform(-0.088, -0.008)]:
            m = simulate.motion_stream(mode)
            m[:, 0] += truth
            plain = infer(frames, times, m)
            start = perf_counter()
            delta = offset(frames, times, m)
            ms = 1000 * (perf_counter() - start)
            out = infer(frames, times + delta, m) if delta is not None else {}
            rows.append(
                dict(
                    seed=seed,
                    true_ms=truth * 1000,
                    estimated_ms=None if delta is None else delta * 1000,
                    error_ms=None if delta is None else abs(truth - delta) * 1000,
                    search_ms=ms,
                    corrected_depth_error=depth_error(out),
                    raw_depth_error=depth_error(plain),
                    raw=plain.get("accepted", 0),
                    corrected=out.get("accepted", 0),
                )
            )
        print(seed, flush=True)
    save("clock", rows)


if __name__ == "__main__":
    run()
