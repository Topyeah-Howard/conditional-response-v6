"""Descriptive rates, paired tests and location checks computed from frozen traces."""

import json, csv, numpy as np
from pathlib import Path
from scipy.stats import binomtest
from collections import defaultdict

METHODS = (
    "v8_rank3",
    "v9_parts3",
    "v9_graph3",
    "v8_rank6",
    "v9_parts6",
    "v9_graph6",
    "v8_all",
    "v8_adaptive",
    "v9_adaptive",
    "v9_hybrid",
    "v8_fast",
    "v9_fast",
)
PAIRS = [
    ("v8_adaptive", "v9_adaptive"),
    ("v8_fast", "v9_fast"),
    ("v8_adaptive", "v9_hybrid"),
    ("v8_rank3", "v9_parts3"),
    ("v9_parts3", "v9_graph3"),
    ("v8_rank3", "v9_graph3"),
    ("v8_rank6", "v9_parts6"),
    ("v9_parts6", "v9_graph6"),
    ("v8_rank6", "v9_graph6"),
]


def load(path):
    rows = defaultdict(dict)
    with open("results/" + path + ".jsonl") as f:
        for line in f:
            r = json.loads(line)
            k = r["method"]
            assert k not in rows[r["id"]]
            rows[r["id"]][k] = r
    assert all(set(z) == set(METHODS) for z in rows.values())
    return rows


def write(name, rows):
    with open("results/" + name + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def correct(r):
    return r["label"] == r["top"]


def summarize(name, k, rows):
    ok = sum(map(correct, rows))
    n = len(rows)
    ci = binomtest(ok, n).proportion_ci(method="wilson")
    clear = [r for r in rows if r["verdict"] in ("van", "bus")]

    def recall(lab):
        return np.mean([correct(r) for r in rows if r["label"] == lab])

    def avg(f):
        return np.mean([f(r) for r in rows])

    return dict(
        cohort=name,
        method=k,
        n=n,
        correct=ok,
        accuracy=ok / n,
        lo=ci.low,
        hi=ci.high,
        bus=recall("bus"),
        van=recall("van"),
        mean_ms=avg(lambda r: r["ms"]),
        p95_ms=np.percentile([r["ms"] for r in rows], 95),
        cpu_ms=avg(lambda r: r["cpu_ms"]),
        windows=avg(lambda r: len(r["selected"])),
        located=sum(r.get("nodes") is not None for r in rows),
        area=avg(lambda r: r["area"]),
        overlap=sum(r["verdict"] == "overlap" for r in rows),
        unresolved=sum(r["verdict"] == "unresolved" for r in rows),
        clear=len(clear),
        clear_acc=np.mean(list(map(correct, clear))) if clear else "",
    )


def compare(name, a, b, rows):
    win = sum(correct(d[b]) and not correct(d[a]) for d in rows)
    loss = sum(correct(d[a]) and not correct(d[b]) for d in rows)
    return dict(
        cohort=name,
        baseline=a,
        challenger=b,
        corrected=win,
        regressed=loss,
        delta=(win - loss) / len(rows),
        p=binomtest(win, win + loss).pvalue if win + loss else 1.0,
    )


def locations(name, rows, refs):
    d = np.load("detectors.npz")
    for z in rows:
        r = z["v9_graph3"]
        item = refs.get(r["id"], {})
        for j, k in enumerate(("wheel", "plate")):
            if not item.get(k):
                continue

            def hit(x, y):
                return int(any(l <= x <= u and t <= y <= v for l, t, u, v in item[k]))

            l, t, u, v = r["roi"]

            def point(x, y):
                return ((l + x * (u - l)) / r["width"], (t + y * (v - t)) / r["height"])

            x, y = point(*r["nodes"][j][1:3])
            fx, fy = point(*d[k + "_fixed"])
            yield dict(
                cohort=name,
                id=r["id"],
                kind=k,
                x=x,
                y=y,
                fixed_x=fx,
                fixed_y=fy,
                fixed=hit(fx, fy),
                located=hit(x, y),
                raw=r["nodes"][j][-1],
            )


def run():
    a = load("traces")
    b = load("replication")
    assert len(a) == 500 and len(b) == 200 and not set(a) & set(b)
    summary = []
    pairs = []
    loc = []
    for name, rows in [
        ("replication", list(b.values())),
        ("previous", list(a.values())),
    ] + [
        (k, [d for d in a.values() if d["v8_adaptive"]["group"] == k])
        for k in ("test", "holdout", "new")
    ]:
        for k in METHODS:
            summary.append(summarize(name, k, [r[k] for r in rows]))
        for x, y in PAIRS:
            pairs.append(compare(name, x, y, rows))
        if name in ("previous", "replication"):
            refs = json.load(
                open(("eval" if name == "previous" else name) + "_parts.json")
            )
            loc.extend(locations(name, rows, refs))
    write("summary", summary)
    write("pairs", pairs)
    write("points", loc)
    for r in summary[:24]:
        print(
            r["cohort"],
            r["method"],
            r["correct"],
            round(r["mean_ms"], 2),
            round(r["cpu_ms"], 2),
            round(r["windows"], 2),
        )
    for main in ("replication", "previous"):
        for kind in ("wheel", "plate"):
            data = [r for r in loc if r["cohort"] == main and r["kind"] == kind]
            print(
                main,
                kind,
                len(data),
                sum(r["fixed"] for r in data),
                sum(r["located"] for r in data),
            )


if __name__ == "__main__":
    run()
