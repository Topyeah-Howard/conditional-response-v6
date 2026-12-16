"""Replay budget and confirmation interventions on one fixed set of measurements."""

import json
from pathlib import Path

from bench import initial, trajectory
from simulation import trial


def generate():
    data = {}
    for case in ["standard", "stress", "extended"]:
        s, roles, _, truth = trial(9300, case != "standard", case == "extended")
        m = initial(s)
        data[case] = dict(
            labels=roles.tolist(),
            start=m.recall().round(2).tolist(),
            truth=truth.round(2).tolist(),
            traces={},
        )
        for name in (
            "frozen",
            "one",
            "three",
            "round",
            "immediate",
            "four_checks",
            "spaced",
            "full",
            "focus_off",
            "refocus",
        ):
            stream = trajectory(
                s,
                roles,
                "three" if name == "spaced" else name,
                initial(s),
                min_gap=3 if name == "spaced" else 0,
            )
            rows = []
            for record in stream:
                rows.append(
                    {
                        k: (v.round(2) if k == "recall" else v).tolist()
                        for k, v in record.items()
                        if k
                        in ("event", "look", "focus", "recall", "votes", "generation")
                    }
                )
            data[case]["traces"][name] = rows
    Path("attention.html").write_text(
        Path("viewer.in").read_text().replace("__DATA__", json.dumps(data))
    )


if __name__ == "__main__":
    generate()
