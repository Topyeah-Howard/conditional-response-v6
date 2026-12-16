"""Create a small, synthetic evidence collection. Labels go to the scorer only."""

import json
from pathlib import Path

import numpy as np

from model import load
from network import attend, describe
from scene import Scene, measure


def make(seed, kind):
    s = Scene(seed)
    h = s.history(8)
    b = measure(s.scan(s.base, -1))
    f = measure(s.event(kind, 0))
    reverse = measure(s.event(kind, 0, reverse=True))
    score = float(attend(load("relation.npz"), describe(h[None]))[0][0] @ (f - b)[1:])
    return dict(
        source="measurement",
        history=h.tolist(),
        baseline=b.tolist(),
        current=f.tolist(),
        reverse=reverse.tolist(),
    ), score


def run():
    cases = (
        ["joint"] * 24
        + ["independent"] * 8
        + ["local_fault"] * 8
        + ["shared_fault"] * 8
    )
    rng = np.random.default_rng(423)
    rng.shuffle(cases)
    records = []
    types = {}
    for i, case in enumerate(cases):
        row, score = make(16100 + i, case)
        row.update(id=f"R{i + 1:03}", session=f"capture-{16100 + i}")
        records.append(row)
        types[row["id"]] = str(case)
    for i in range(4):
        pred = dict(
            records[i],
            source="prediction",
            id=f"P{i + 1:03}",
            reverse=None,
            session=f"forecast-{i}",
        )
        pred["current"] = pred["current"].copy()
        pred["current"][0] = float(pred["baseline"][0] + 1)
        records.append(pred)
        types[pred["id"]] = "prediction"
    Path("observations.json").write_text(json.dumps(records, sort_keys=True))
    Path("results/simulator_labels.json").write_text(json.dumps(types, indent=2))
    # An independent test split for the continuous response error.
    evalset = []
    for i in range(32):
        kind = "independent" if i % 2 else "joint"
        row, _ = make(17100 + i, kind)
        evalset.append(dict(row, case=kind))
    Path("results/evaluation.json").write_text(json.dumps(evalset))


if __name__ == "__main__":
    run()
