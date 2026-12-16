"""Filter Open Images boxes and associate parts with the largest labelled vehicle offline."""

from pathlib import Path
import json, sys
from collections import defaultdict

LABELS = {
    "/m/083wq": "wheel",
    "/m/0h9mv": "wheel",
    "/m/01jfm_": "plate",
    "/m/01bjv": "bus",
    "/m/0h2r6": "van",
}


def area(b):
    return (b[2] - b[0]) * (b[3] - b[1])


def overlap(a, b):
    v = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )
    return v / (area(a) + area(b) - v + 1e-12)


def collect(paths, train, replication=False):
    targets = {
        r["id"]: r["label"]
        for r in json.load(open("manifest.json"))
        if (r["split"] == "train") == train
    }
    if replication:
        targets = {r["id"]: r["label"] for r in json.load(open("replication.json"))}
    rows = defaultdict(lambda: defaultdict(list))
    for path in paths:
        with open(path) as f:
            for line in f:
                if line[:16] not in targets:
                    continue
                a = line.strip().split(",")
                if a[2] not in LABELS or any(int(v) > 0 for v in a[10:13]):
                    continue
                l, x, t, y = map(float, a[4:8])
                if x > l and y > t:
                    rows[a[0]][LABELS[a[2]]].append([l, t, x, y])
    out = {}
    for i, label in targets.items():
        if not rows[i][label]:
            continue
        vehicle = max(rows[i][label], key=area)
        l, t, x, y = vehicle
        item = dict(vehicle=vehicle, wheel=[], plate=[])
        for k in ("wheel", "plate"):
            for b in sorted(rows[i][k], key=area, reverse=True):
                a, c, d, e = b
                if (
                    l <= (a + d) / 2 <= x
                    and t <= (c + e) / 2 <= y
                    and area(b) < area(vehicle) * 0.18
                    and not any(overlap(b, z) > 0.55 for z in item[k])
                ):
                    item[k].append(b)
        if item["wheel"] or item["plate"]:
            out[i] = item
    print(
        len(targets),
        len(out),
        {
            k: [
                sum(bool(r[k]) for r in out.values()),
                sum(len(r[k]) for r in out.values()),
            ]
            for k in ["wheel", "plate"]
        },
    )
    return out


if __name__ == "__main__":
    assert sys.argv[1] in ("train", "eval", "replication")
    Path(sys.argv[1] + "_parts.json").write_text(
        json.dumps(
            collect(sys.argv[2:], sys.argv[1] == "train", sys.argv[1] == "replication"),
            sort_keys=True,
        )
    )
