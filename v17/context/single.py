"""Exploratory follow-up. Test a single review on new scenes."""

import numpy as np

from experiment import CASES, RULE, decision, save
from model import load
from scene import Scene, measure


def run():
    out = []
    w = load("relation.npz")
    for i in range(14050, 14082):
        s = Scene(i)
        h = s.history(8)
        baseline = np.mean([measure(s.scan(s.base, t)) for t in (-2, -1)], axis=0)
        for k in CASES:
            f = measure(s.event(k, 0))[None, :]
            # No second forward review is supplied.
            _, expected, _ = decision(baseline, f, h, w)
            accept = abs(f[0, 0] - baseline[0] - expected) < RULE
            rev = measure(s.event(k, 0, True))[None, :]
            result = decision(baseline, f, h, w, rev) == "write"
            out.append(
                dict(
                    seed=i,
                    case=k,
                    context_write=int(accept),
                    with_reverse_write=int(result),
                )
            )
    save("single", out)
    for k in CASES:
        print(
            k,
            [
                sum(v[key] for v in out if v["case"] == k)
                for key in ["context_write", "with_reverse_write"]
            ],
        )


if __name__ == "__main__":
    run()
