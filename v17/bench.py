"""Evaluate policies with the same data. Ground truth is read only by the scorer and the controlled focus intervention."""

import csv
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from attention import Memory, projection
from model import forward, softmax
from simulation import N, trial

POLICIES = {
    "frozen": (0, "priority", 2),
    "one": (1, "priority", 2),
    "three": (3, "priority", 2),
    "six": (6, "priority", 2),
    "full": (24, "priority", 2),
    "round": (3, "round", 2),
    "immediate": (3, "priority", 1),
    "four_checks": (3, "priority", 4),
    "focus_off": (3, "priority", 2),
    "refocus": (3, "priority", 2),
}


def save(name, rows):
    Path("results").mkdir(exist_ok=True)
    with open(f"results/{name}.csv", "w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def initial(stream):
    m = Memory(stream[0].scene)
    for r in stream[:2]:
        m.observe(r, N)
    return m


def trajectory(stream, roles, policy, m, *, min_gap=0.0):
    b, mode, confirm = POLICIES[policy]
    for i, r in enumerate(stream[2:-1]):
        focused = np.ones(N, dtype=bool)
        if policy == "focus_off" or (policy == "refocus" and i < 6):
            focused[roles == "change"] = False
        before = [m.digest(k) for k in range(N)]
        start = time.perf_counter()
        record = m.observe(
            r, b, focus=focused, mode=mode, confirm=confirm, min_gap=min_gap
        )
        ms = (time.perf_counter() - start) * 1e3
        unchanged = np.array([m.digest(k) == before[k] for k in range(N)])
        assert np.all(unchanged[~record["look"]])
        assert not (record["look"] & (~focused | ~r.valid)).any()
        assert record["look"].sum() <= b
        yield dict(
            **record,
            focus=focused,
            unchanged=unchanged,
            ms=ms,
            recall=m.recall(),
            generation=m.generation.copy(),
            votes=m.votes.copy(),
        )


def calculate(seed, stress):
    stream, roles, old, truth = trial(seed, stress)
    scene = stream[-1]
    m = initial(stream)
    x, c, y = projection(scene, np.arange(N))
    z = forward(x.reshape(-1, *x.shape[2:]), m.backbone)[0].reshape(N, x.shape[1], -1)

    def rgb_mae(logits):
        prediction = (softmax(logits)[..., None] * c).sum(2)
        return np.abs(prediction - y).mean((1, 2)) * 255

    neural = rgb_mae(z)
    summaries = []
    events = []
    for policy in POLICIES:
        state = Memory(scene.scene, backbone=m.backbone)
        for k in m.fields:
            setattr(state, k, getattr(m, k).copy())
        traces = list(trajectory(stream, roles, policy, state))
        generation = np.stack([s["generation"] for s in traces])
        recalled = np.stack([s["recall"] for s in traces])
        checks = np.stack([s["look"] for s in traces])
        writes = np.stack(
            [np.isin(s["event"], ["revised", "superseded"]) for s in traces]
        )
        fixed = (generation > 0) & (abs(recalled - truth) < 0.65)
        valid = roles != "unseen"
        flash = roles == "flash"
        corr = roles == "error"
        change = roles == "change"
        affected = corr | change

        def avg(a):
            return float(np.mean(a))

        rgb = rgb_mae(z + state.bias[:, None, :])
        d = abs(recalled[-1] - truth)
        row = dict(
            seed=seed,
            case="stress" if stress else "standard",
            policy=policy,
            changes=avg(fixed[-1, change]),
            corrections=avg(fixed[-1, corr]),
            early=avg(fixed[3, affected]),
            flash_writes=avg(writes[:, flash].any(0)),
            flash_remaining=avg(d[flash] > 0.65),
            stable_writes=avg(writes[:, roles == "stable"].any(0)),
            missed_changes=avg(d[change] > 0.65),
            active_mae=avg(d[valid]),
            all_mae=avg(d),
            unseen_writes=int(writes[:, ~valid].sum()),
            unseen_mae=avg(d[~valid]),
            attended=int(checks.sum()),
            writes=int(writes.sum()),
            ms=avg([s["ms"] for s in traces]),
            detached=int((~checks).sum()),
            detached_writes=int((writes & ~checks).sum()),
            rgb_relevant=avg(rgb[affected]),
            neural_relevant=avg(neural[affected]),
            rgb_all=avg(rgb),
            neural_all=avg(neural),
            rgb_unseen=avg(rgb[~valid]),
            neural_unseen=avg(neural[~valid]),
        )
        summaries.append(row)
        for j, s in enumerate(traces):
            events.append(
                dict(
                    seed=seed,
                    case=row["case"],
                    policy=policy,
                    step=j,
                    attended=int(s["look"].sum()),
                    changed_fixed=int(fixed[j, change].sum()),
                    errors_fixed=int(fixed[j, corr].sum()),
                    flash_writes=int(writes[j, flash].sum()),
                    pending=int(np.sum(s["votes"] > 0)),
                    off_budget_writes=int((writes[j] & ~checks[j]).sum()),
                )
            )
    return summaries, events


def aggregate(rows):
    by = defaultdict(list)
    for r in rows:
        by[(r["case"], r["policy"])].append(r)
    return [
        dict(
            case=c,
            policy=k,
            scenes=len(items),
            **{f: np.mean([v[f] for v in items]) for f in list(rows[0])[3:]},
        )
        for (c, k), items in by.items()
    ]


def run():
    rows = []
    events = []
    for stress in [False, True]:
        for seed in range(8100, 8132):
            rec, steps = calculate(seed, stress)
            rows.extend(rec)
            events.extend(steps)
            if seed % 8 == 7:
                print(stress, seed, flush=True)
        save("trials", rows)
        save("events", events)
        save("summary", aggregate(rows))


if __name__ == "__main__":
    run()
