"""Forecast the central region from surrounding signals. Always score both types of ambiguity."""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from attention import Memory
from model import load
from network import attend, describe
from scene import Scene, measure

CASES = ("joint", "local_fault", "independent", "shared_fault")
TRUE = {"joint", "independent"}
RULE = 0.85


def decision(base, front, history, weights, reverse=None):
    """Each decision uses real readings only. Deferral leaves long-term memory alone."""
    delta = front - base
    p = attend(weights, describe(history[None]))[0][0]
    proposal = delta[:, 1:] @ p
    agree = np.abs(proposal - delta[:, 0]) < RULE
    pair = np.any(agree[1:] & agree[:-1])
    if reverse is None:
        return bool(pair), float(proposal.mean()), p
    # The nuisance has constant sensor sign under this intervention.
    fixed = (front[:, 0] + reverse[:, 0]) / 2
    coherent = np.ptp(fixed) < RULE
    if not coherent:
        return "defer"
    return "write" if abs(np.mean(fixed) - base[0]) >= RULE else "keep"


def save(name, rows):
    with open(f"results/{name}.csv", "w") as f:
        a = csv.DictWriter(f, fieldnames=rows[0].keys())
        a.writeheader()
        a.writerows(rows)


def one(seed, weights):
    scene = Scene(seed)
    h = scene.history()
    baseline = [scene.scan(scene.base, t) for t in [-2, -1]]
    base = np.mean([measure(r) for r in baseline], 0)
    target_init = Memory(str(seed), 9)
    for r in baseline:
        target_init.observe(r, 9)
    readings = {c: [scene.event(c, t) for t in range(4)] for c in CASES}
    for t in range(4):
        a, b, c, d = [readings[k][t] for k in CASES]
        assert np.array_equal(a.frames[0], b.frames[0])
        assert np.array_equal(b.frames, c.frames)
        assert np.array_equal(a.frames, d.frames)
    front_data = {k: np.stack([measure(r) for r in readings[k]]) for k in CASES[:2]}
    local = Memory(str(seed), 9, backbone=target_init.backbone)
    for r in baseline:
        local.observe(r, 9)
    for r in readings["joint"]:
        local.observe(r, 1, focus=np.arange(9) == 0)
    rows = []
    for k in CASES:
        front = front_data["joint" if k in ("joint", "shared_fault") else "local_fault"]
        reverse = np.stack([measure(scene.event(k, t, reverse=True)) for t in range(4)])
        rev = decision(base, front, h, weights, reverse)
        for method in (
            "v17_local",
            "uniform",
            "history2",
            "history4",
            "history8",
            "history16",
            "shuffled",
            "reverse",
        ):
            proposal = None
            if method == "v17_local":
                value = "write" if local.generation[0] else "defer"
            elif method == "reverse":
                value = rev
            else:
                length = (
                    0
                    if method == "uniform"
                    else 16
                    if method == "shuffled"
                    else int(method[7:])
                )
                hist = h[:length].copy()
                if method == "shuffled":
                    hist[:, 1:] = np.roll(hist[:, 1:], 1, axis=1)
                pair, proposal, p = decision(base, front, hist, weights)
                value = "write" if pair else "defer"
            rows.append(
                dict(
                    seed=seed,
                    case=k,
                    method=method,
                    actual_change=int(k in TRUE),
                    decision=value,
                    write=int(value == "write"),
                    defer=int(value == "defer"),
                    target_shift=float((front[:, 0] - base[0]).mean()),
                    surround_prediction=proposal,
                    mean_reciprocal_shift=float(
                        ((front[:, 0] + reverse[:, 0]) * 0.5 - base[0]).mean()
                    ),
                )
            )
    return rows


def run():
    Path("results").mkdir(exist_ok=True)
    weights = load("relation.npz")
    rows = []
    for i in range(13000, 13064):
        rows.extend(one(i, weights))
        if i % 16 == 15:
            print(i, flush=True)
    save("details", rows)
    groups = defaultdict(list)
    for r in rows:
        groups[(r["method"], r["case"])].append(r)
    metrics = [
        dict(
            method=m,
            case=c,
            n=len(items),
            writes=sum(a["write"] for a in items),
            deferred=sum(a["defer"] for a in items),
            write_rate=np.mean([a["write"] for a in items]),
        )
        for (m, c), items in groups.items()
    ]
    save("summary", metrics)


if __name__ == "__main__":
    run()
