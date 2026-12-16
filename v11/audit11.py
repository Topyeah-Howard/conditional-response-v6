"""Check whether cross-part disagreement is useful beyond confidence alone."""

from results11 import photos, write, hit
from response11 import needs_detail
import numpy as np


def run():
    rows = []
    for group in ["new11", "unseen"]:
        d = photos(group)
        a = d["V11_adaptive"]
        b = d["V11_relations"]
        stage = {}
        for i, r in a.items():
            s = b[i]
            assert r["trace"][: min(3, len(s["trace"]))] == s["trace"][:3]
            if s["upgraded"]:
                pre = s["trace"][-2][1]
                assert r["upgraded"] == needs_detail(pre, r["agreement"])
                if r["upgraded"]:
                    assert r["trace"] == s["trace"]
                stage[i] = abs(pre)
        n = sum(r["upgraded"] for r in a.values())
        baseline = set(sorted(stage, key=stage.get)[:n])

        def replay(selected):
            total = 0
            for i, r in b.items():
                margin = (
                    r["trace"][-2][1]
                    if i in stage and i not in selected
                    else r["margin"]
                )
                total += int(("van" if margin > 0 else "bus") == r["label"])
            return total

        used = {i for i, r in a.items() if r["upgraded"]}
        assert replay(used) == sum(map(hit, a.values()))
        rows.append(
            dict(
                group=group,
                n=len(a),
                eligible=len(stage),
                upgrades=n,
                changed=len(used ^ baseline),
                adaptive_correct=replay(used),
                margin_only_correct=replay(baseline),
                always_correct=replay(set(stage)),
                never_correct=replay(set()),
            )
        )
    write("routing", rows)


if __name__ == "__main__":
    run()
