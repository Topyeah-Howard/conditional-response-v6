import csv
import time
from pathlib import Path

import numpy as np

from dataset import training
from model import init, loss


def fit(data, kind, seed=71, steps=3000, batch=192):
    rng = np.random.default_rng(199)
    w = init(kind, seed)
    m = [np.zeros_like(x) for x in w]
    v = [np.zeros_like(x) for x in w]
    start = time.perf_counter()
    curve = []
    err = []
    for i in range(1, steps + 1):
        ids = rng.integers(0, len(data[0]), batch)
        value, grads = loss(*(a[ids] for a in data), w)
        err.append(value)
        lr = 0.002 * min(1.0, 0.12 + 3 * (1 - i / steps))
        for j, g in enumerate(grads):
            m[j] = 0.9 * m[j] + 0.1 * g
            v[j] = 0.999 * v[j] + 0.001 * g * g
            w[j] -= lr / (1 - 0.9**i) * m[j] / (np.sqrt(v[j] / (1 - 0.999**i)) + 1e-8)
        if i % 100 == 0:
            row = (kind, seed, i, float(np.mean(err)), time.perf_counter() - start)
            print(*row, flush=True)
            err.clear()
            curve.append(row)
            np.savez_compressed("weights/" + kind + str(seed), *w)
    return curve


if __name__ == "__main__":
    Path("weights").mkdir(exist_ok=True)
    data = training()
    with open("training.csv", "w") as fp:
        wr = csv.writer(fp)
        wr.writerow(["kind", "seed", "steps", "loss", "elapsed_s"])
        for seed in (71, 72, 73):
            for kind in ("decoder", "mean"):
                wr.writerows(fit(data, kind, seed))
                fp.flush()
