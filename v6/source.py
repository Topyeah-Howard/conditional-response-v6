"""Open Images V5. The selection script uses the bundled benchmark manifest and optional annotation files. Replay only needs manifest.json."""

import csv, json, hashlib, io, zipfile, time, collections
import urllib.request as u
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
import numpy as np

VEH = ["Bus", "Van"]
DIVERSE = ["Cat", "Dog", "Bird", "Horse", "Flower", "Bottle", "Guitar", "Coffee cup"]
NEW = ["Fish", "Fixed-wing aircraft", "Truck", "Cake"]


def key(x):
    return hashlib.sha256(("v6-local-" + x).encode()).hexdigest()


def pool(filename):
    names = dict(list(csv.reader(open("names.csv")))[1:])
    use = set(VEH + DIVERSE + NEW)
    single = {}
    for r in csv.DictReader(open(filename)):
        label = names.get(r["LabelName"])
        if label not in use:
            continue
        area = (float(r["BoxXMax"]) - float(r["BoxXMin"])) * (
            float(r["BoxYMax"]) - float(r["BoxYMin"])
        )
        if area < 0.2:
            continue
        k = r["ImageID"]
        val = (area, label, r["MaskPath"])
        if k not in single or val > single[k]:
            single[k] = val
    groups = collections.defaultdict(list)
    for k in sorted(single, key=key):
        _, label, m = single[k]
        groups[label].append(dict(id=k, label=label, mask=m))
    print({n: len(groups[n]) for n in use}, flush=True)
    return groups


def select():
    rows = []
    used = set()
    for r in json.load(open("../benchmark/manifest.json")):
        used.add(r["id"])
        if r["split"] == "test":
            rows.append(
                dict(
                    id=r["id"],
                    label=r["label"].title(),
                    mask=r["mask"],
                    part="vehicle",
                    idx=len(rows),
                )
            )
    for fn, labels in [
        ("objects.csv", VEH + DIVERSE),
        ("../benchmark/test-seg.csv", DIVERSE + NEW),
    ]:
        groups = pool(fn)
        for label in labels:
            subset = [r for r in groups[label] if r["id"] not in used]
            n = (220 if label in VEH else 55) if fn == "objects.csv" else 20
            assert len(subset) >= n, (label, len(subset))
            for j, r in enumerate(subset[:n]):
                if fn == "objects.csv":
                    part = "train" if j < (200 if label in VEH else 50) else "cal"
                else:
                    part = "diverse" if label in DIVERSE else "unseen"
                r.update(part=part, idx=j)
                rows.append(r)
                used.add(r["id"])
    return rows


def split(r):
    return "train" if r["part"] in ["train", "cal"] else "test"


def fetch(r):
    name = r["id"]
    path = Path("images", name + ".png")
    if path.exists():
        return
    src = Path("../benchmark/photos", name + ".jpg")
    for attempt in range(4):
        try:
            host = [
                "s3.amazonaws.com/open-images-dataset",
                "open-images-dataset.s3.amazonaws.com",
            ][attempt % 2]
            if src.exists():
                raw = src.read_bytes()
            else:
                with u.urlopen(
                    "https://" + host + "/" + split(r) + "/" + name + ".jpg", timeout=20
                ) as f:
                    raw = f.read()
            h = hashlib.sha256(raw).hexdigest()
            if "sha" in r and r["sha"] != h:
                raise ValueError("hash mismatch")
            im = Image.open(io.BytesIO(raw)).convert("RGB")
            im.thumbnail((512, 512), Image.Resampling.LANCZOS)
            im.save(path, compress_level=1)
            Path("images", name + ".sha").write_text(h)
            return
        except Exception as e:
            if attempt == 3:
                raise
            time.sleep(1 + attempt)


def build(rows):
    Path("images").mkdir(exist_ok=True)
    Path("masks").mkdir(exist_ok=True)
    with ThreadPoolExecutor(12) as pool:
        for i, _ in enumerate(pool.map(fetch, rows)):
            if i % 100 == 0:
                print("photos", i, flush=True)
    groups = collections.defaultdict(list)
    for r in rows:
        h = Path("images", r["id"] + ".sha").read_text()
        if "sha" in r:
            assert r["sha"] == h
        r["sha"] = h
        groups[(split(r), r["id"][0])].append(r)
    assert len({r["sha"] for r in rows}) == len(rows)
    for (s, k), batch in groups.items():
        file = (
            Path("train" + k + ".zip")
            if s == "train"
            else Path("../benchmark/masks", k + ".zip")
        )
        if not file.exists():
            file = Path(s + k + ".zip")
        with zipfile.ZipFile(file) as z:
            for r in batch:
                payload = z.read(r["mask"])
                h = hashlib.sha256(payload).hexdigest()
                if "mask_sha" in r:
                    assert r["mask_sha"] == h
                r["mask_sha"] = h
                Path("masks", r["id"] + ".png").write_bytes(payload)
    Path("manifest.json").write_text(json.dumps(rows, indent=1))
    print("ready", len(rows))


if __name__ == "__main__":
    if Path("manifest.json").exists():
        rows = json.load(open("manifest.json"))
    else:
        rows = select()
        Path("selection.json").write_text(json.dumps(rows))
    build(rows)
