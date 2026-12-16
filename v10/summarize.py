"""Calculate forced and selective recognition accuracy, CPU cost and paired tests."""

import json, csv
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
from precision import ROLES, SCALES


def table(name, rows):
    with open("results/" + name + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def load(group):
    d = {}
    with open("results/" + group + ".jsonl") as f:
        for line in f:
            r = json.loads(line)
            k = d.setdefault(r["method"], {})
            assert r["id"] not in k
            k[r["id"]] = r
    return d


def hit(r):
    return int(r["top"] == r["label"])


def run():
    summary = []
    diff = []
    roles = []
    for group, n in [
        ("unseen", 400),
        ("replication", 200),
        ("previous", 500),
        ("economy", 400),
    ]:
        data = load(group)
        for k in sorted(data, key=lambda k: (int(k[1:].split("_")[0]), k)):
            d = data[k]
            assert len(d) == n and d.keys() == data["v10_adaptive"].keys()
            r = list(d.values())
            correct = sum(map(hit, r))
            ci = binomtest(correct, n).proportion_ci(method="wilson")

            def recall(label):
                return np.mean([hit(a) for a in r if a["label"] == label])

            def avg(fn):
                return np.mean([fn(a) for a in r])

            clear = [a for a in r if a["verdict"] in ("bus", "van")]
            stats = dict(
                group=group,
                method=k,
                n=n,
                correct=correct,
                accuracy=correct / n,
                lo=ci.low,
                hi=ci.high,
                bus=recall("bus"),
                van=recall("van"),
                mean_ms=avg(lambda a: a["ms"]),
                p95_ms=np.percentile([a["ms"] for a in r], 95),
                cpu_ms=avg(lambda a: a["cpu"]),
                segmented=sum(a["roi"] is not None for a in r),
                detail_calls=avg(lambda a: len(a["selected"])),
                overlap=sum(a["verdict"] == "overlap" for a in r),
                unresolved=sum(a["verdict"] == "unresolved" for a in r),
                single=len(clear),
                single_accuracy=np.mean(list(map(hit, clear))) if clear else "",
            )
            summary.append(stats)
            print(
                group,
                k,
                correct,
                round(stats["mean_ms"], 2),
                round(stats["cpu_ms"], 2),
                stats["segmented"],
                stats["single"],
            )
            if k.startswith("v10"):
                for role in ROLES:
                    counts = {
                        str(s): sum(
                            any(
                                b["zone"] == role and b["S"] == s for b in a["selected"]
                            )
                            for a in r
                        )
                        for s in SCALES
                    }
                    accepted = sum(
                        any(b["zone"] == role for b in a["selected"]) for a in r
                    )
                    skip = sum(any(b["role"] == role for b in a["skipped"]) for a in r)
                    roles.append(
                        dict(
                            group=group,
                            method=k,
                            role=role,
                            accepted=accepted,
                            rejected=skip,
                            not_reached=n - accepted - skip,
                            **counts,
                        )
                    )
        pairs = [
            ("v9_adaptive", "v10_economy"),
            ("v10_adaptive", "v10_economy"),
            ("v8_adaptive", "v10_adaptive"),
            ("v9_adaptive", "v10_adaptive"),
            ("v8_adaptive", "v10_fast"),
            ("v8_fast", "v10_fast"),
            ("v10_ungated", "v10_mixed"),
            ("v10_body", "v10_mixed"),
            ("v10_mixed", "v10_adaptive"),
            ("v10_s6", "v10_s12"),
            ("v10_s12", "v10_s18"),
            ("v10_s18", "v10_mixed"),
        ]
        for a, b in pairs:
            if a not in data or b not in data:
                continue
            change = np.array([hit(data[b][i]) - hit(data[a][i]) for i in data[a]])
            win = int(sum(change > 0))
            loss = int(sum(change < 0))
            diff.append(
                dict(
                    group=group,
                    baseline=a,
                    challenger=b,
                    corrected=win,
                    regressed=loss,
                    delta=change.mean(),
                    p=binomtest(win, win + loss).pvalue if win + loss else 1.0,
                )
            )
    table("summary", summary)
    table("paired", diff)
    table("routing", roles)


if __name__ == "__main__":
    run()
