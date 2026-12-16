"""Intermediate range with more overlap between the old and new conditions."""

from bench import INIT, OUT, evaluate, save, summary
from data import clip, measured, warm
from model import load
from online import Learner


def run():
    rows = []
    for i in INIT:
        base = load(f"weights/decoder{i}.npz")
        direct = load(OUT / f"direct{i}.npz")
        for seed in range(6500, 6524):
            record = clip(seed, "between")
            f, t, v, m, l, d = record
            states = {
                name: warm(Learner(w, steps=0), record)
                for name, w in [("frozen", base), ("direct", direct)]
            }
            rows.extend(
                evaluate(
                    states,
                    measured(record)[5],
                    f[5],
                    l[5],
                    d,
                    dict(init=i, seed=seed, mode="between"),
                )
            )
    save("stress", rows)
    save("stress_means", summary(rows, ["method"], ["mae", "iou", "used_online"]))


if __name__ == "__main__":
    run()
