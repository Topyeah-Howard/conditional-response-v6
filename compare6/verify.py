"""Cross-check every recorded prediction against the frozen release where available."""

import csv, json, hashlib, sys
from pathlib import Path
from collections import Counter

root = Path(__file__).resolve().parent
repo = root.parent
b = repo / "benchmark"
v = repo / "v6"


def check(folder, src, prefix):
    count = 0
    for line in (folder / src).read_text().splitlines():
        digest, path = line.split()
        if path.startswith(prefix):
            with (folder / path).open("rb") as f:
                assert hashlib.file_digest(f, "sha256").hexdigest() == digest, path
            count += 1
    print(src, count, "verified")
    assert count


if "--offline" not in sys.argv:
    check(root, "siglip2.sha256", "SigLIP2/")
    check(b, "assets.sha256", ("L14/", "B32/", "SigLIP/"))
    check(b, "pixels.sha256", "rgb/")


def read(file):
    with open(file) as f:
        return list(csv.DictReader(f))


rows = json.loads((b / "manifest.json").read_text())
assert len({r["hash"] for r in rows}) == 500
test = {r["id"]: r["label"] for r in rows if r["split"] == "test"}
assert Counter(test.values()) == {"bus": 150, "van": 150}
v6 = json.loads((v / "manifest.json").read_text())
assert {r["id"] for r in v6 if r["part"] != "vehicle"}.isdisjoint(test)
assert {r["sha"] for r in v6 if r["part"] != "vehicle"}.isdisjoint(
    r["hash"] for r in rows if r["split"] == "test"
)
old = read(v / "runs.csv")
for m in (
    "vehicle400",
    "mixed800",
    "B32",
    "SigLIP",
    "L14",
    "SigLIP2",
    "vehicle400_matched",
    "mixed800_matched",
):
    data = read(root / "data" / (m + ".csv"))
    assert len(data) == 300 and {r["id"]: r["label"] for r in data} == test
    new = {r["id"]: r["pred"] for r in data}
    assert set(new.values()) <= set(("bus", "van", ""))
    if m in ["vehicle400", "mixed800"]:
        ref = {
            r["id"]: r["pred"].lower()
            for r in old
            if r["part"] == "vehicle" and r["seed"] == "0" and r["model"] == m
        }
    elif m in ["B32", "SigLIP", "L14"]:
        ref = {
            r["id"]: r["pred"]
            for r in read(b / "runs" / (m + "-rgb.csv"))
            if r["split"] == "test"
        }
    else:
        print(m, "new experiment")
        continue
    diff = sum(new[k] != ref[k] for k in test)
    print(m, "changes from released predictions", diff)
    assert diff == 0, m
