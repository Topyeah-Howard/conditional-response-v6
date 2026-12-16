"""Exploratory follow-up. A waiting interval is never an observation."""

import numpy as np

from bench import initial, save, trajectory
from simulation import trial


def evaluate():
    rows = []
    policies = [("three", 0), ("four_checks", 0), ("three", 3)]
    for seed in range(9300, 9332):
        for scenario in ["stress", "extended"]:
            stream, roles, _, t = trial(seed, True, extended=scenario == "extended")
            for policy, gap in policies:
                mem = initial(stream)
                tr = list(trajectory(stream, roles, policy, mem, min_gap=gap))
                gen = np.stack([a["generation"] for a in tr])
                rec = np.stack([a["recall"] for a in tr])
                ok = (gen > 0) & (abs(rec - t) < 0.65)
                flash = roles == "flash"
                rows.append(
                    dict(
                        seed=seed,
                        case=scenario,
                        policy="spaced" if gap else policy,
                        final_change=ok[-1, roles == "change"].mean(),
                        final_correction=ok[-1, roles == "error"].mean(),
                        early=ok[3, roles == "change"].mean(),
                        interference=(gen[:, flash].max(0) > 0).mean(),
                        remaining=(abs(rec[-1, flash] - t[flash]) > 0.65).mean(),
                        attended=sum(int(a["look"].sum()) for a in tr),
                    )
                )
    save("spacing", rows)
    summary = []
    for scenario in ["stress", "extended"]:
        for name in ["three", "four_checks", "spaced"]:
            items = [r for r in rows if r["case"] == scenario and r["policy"] == name]
            summary.append(
                dict(
                    case=scenario,
                    policy=name,
                    n=len(items),
                    **{k: np.mean([r[k] for r in items]) for k in list(items[0])[3:]},
                )
            )
    save("spacing_summary", summary)


if __name__ == "__main__":
    evaluate()
