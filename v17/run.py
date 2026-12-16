"""Run a synthetic experiment and save the register of local output weights."""

import argparse
import csv
from pathlib import Path

import numpy as np

from bench import POLICIES, initial, trajectory
from simulation import trial


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=9300)
    p.add_argument(
        "--case", choices=["standard", "stress", "extended"], default="stress"
    )
    p.add_argument("--policy", choices=list(POLICIES) + ["spaced"], default="spaced")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if any(a.out.iterdir()):
        p.error("Supply an empty output folder")
    s, roles, _, truth = trial(a.seed, a.case != "standard", a.case == "extended")
    m = initial(s)
    m.save(a.out / "initial.npz")
    rows = []
    for step, rec in enumerate(
        trajectory(
            s,
            roles,
            "three" if a.policy == "spaced" else a.policy,
            m,
            min_gap=3 if a.policy == "spaced" else 0,
        )
    ):
        for j in range(m.n):
            rows.append(
                dict(
                    round=step + 1,
                    region=j + 1,
                    available=int(s[step + 2].valid[j]),
                    permitted=int(rec["focus"][j]),
                    checked=int(rec["look"][j]),
                    event=rec["event"][j],
                    pending=m.votes[j],
                    response=m.recall()[j],
                    generation=m.generation[j],
                    evaluation_role=roles[j],
                )
            )
    with open(a.out / "history.csv", "w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    m.save(a.out / "final.npz")
    r = s[-1]
    pred, network = m.expect(r.frames[:, :5], r.times, r.velocity, r.scene)
    np.savez_compressed(a.out / "forecast.npz", guarded=pred, backbone=network)
    print("Fine checks", sum(r["checked"] for r in rows))
    print("Replacements", m.generation.sum())
    print(
        "Response MAE on observable regions",
        float(np.mean(abs(m.recall() - truth)[roles != "unseen"])),
    )


if __name__ == "__main__":
    main()
