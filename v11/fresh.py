"""Optional independent replication cohort from the unused Open Images training pool."""

from collections import defaultdict, Counter
import hashlib, json, io, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image


def sha(b):
    return hashlib.sha256(b).hexdigest()


def select(path, exclude):
    by = defaultdict(list)
    labs = {"/m/01bjv": "bus", "/m/0h2r6": "van"}
    with open(path) as f:
        for line in f:
            a = line.split(",", 8)
            if a[2] not in labs or a[1] in exclude or a[1][0] in "012":
                continue
            x, u, y, v = map(float, a[4:8])
            by[a[1]].append(((u - x) * (v - y), labs[a[2]]))
    rows = [
        dict(id=k, label=max(b)[1], part="new11", split="train")
        for k, b in by.items()
        if len(set(t[1] for t in b)) == 1 and max(b)[0] >= 0.20
    ]
    return sorted(rows, key=lambda r: sha(("new-v11-" + r["id"]).encode()))


def fetch(r):
    for domain in (
        "s3.amazonaws.com/open-images-dataset",
        "open-images-dataset.s3.amazonaws.com",
    ):
        try:
            with urllib.request.urlopen(
                "https://" + domain + "/train/" + r["id"] + ".jpg", timeout=20
            ) as f:
                data = f.read()
            im = Image.open(io.BytesIO(data)).convert("RGB")
            im.thumbnail((512, 512), Image.Resampling.LANCZOS)
            b = io.BytesIO()
            im.save(b, format="PNG", compress_level=1)
            return dict(**r, sha=sha(data), png=sha(b.getvalue())), b.getvalue()
        except OSError:
            pass
    return None


if __name__ == "__main__":
    old = (
        json.load(open("manifest.json"))
        + json.load(open("replication.json"))
        + json.load(open("unseen.json"))
        + json.load(open(sys.argv[2]))
    )
    used = {r["id"] for r in old}
    pool = select(sys.argv[1], used)
    print(Counter(r["label"] for r in pool), flush=True)
    if "--download" in sys.argv:
        seen = {r["sha"] for r in old} | {r.get("png") for r in old}
        target = min(200, min(Counter(r["label"] for r in pool).values()))
        items = []
        Path("new_rgb").mkdir(exist_ok=True)
        for k in ("bus", "van"):
            left = target
            eligible = [r for r in pool if r["label"] == k]
            while left and eligible:
                batch, eligible = eligible[:left], eligible[left:]
                with ThreadPoolExecutor(6) as workers:
                    for val in workers.map(fetch, batch):
                        if val is None:
                            continue
                        r, b = val
                        if seen.intersection([r["sha"], r["png"]]):
                            continue
                        seen.update([r["sha"], r["png"]])
                        Path("new_rgb", r["id"] + ".png").write_bytes(b)
                        items.append(r)
                        left -= 1
                        if left % 20 == 0:
                            print(k, left, flush=True)
            assert left == 0
        Path("new11.json").write_text(json.dumps(items, indent=1))
