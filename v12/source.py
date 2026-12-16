"""Restore the fixed Open Images V5 selection."""

import csv, json, hashlib, io, zipfile, time, collections
import urllib.request as u
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
import numpy as np


def split(r):
    return "train" if r["part"] in ["train", "cal"] else "test"


def fetch(r):
    name = r["id"]
    path = Path("images", name + ".png")
    if path.exists():
        return
    src = Path("../bench/photos", name + ".jpg")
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
            else Path("../bench/masks", k + ".zip")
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
