"""Rebuild the fixed input set from Open Images or validate local copies."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image
import json, io, hashlib, urllib.request as u, time


def download(r):
    dest = Path(
        {"new11": "new_rgb", "unseen": "unseen_rgb", "replication": "fresh_rgb"}.get(
            r["part"], "rgb"
        )
    ) / (r["id"] + ".png")
    digest = lambda b: hashlib.sha256(b).hexdigest()
    if dest.exists():
        if digest(dest.read_bytes()) != r["png"]:
            raise ValueError("Existing PNG changed: " + dest.name)
        return
    for i in range(4):
        domain = (
            "s3.amazonaws.com/open-images-dataset",
            "open-images-dataset.s3.amazonaws.com",
        )[i % 2]
        try:
            with u.urlopen(
                "https://" + domain + "/" + r["split"] + "/" + r["id"] + ".jpg",
                timeout=40,
            ) as f:
                data = f.read()
            break
        except OSError:
            if i == 3:
                raise
            time.sleep(i + 1)
    if digest(data) != r["sha"]:
        raise ValueError("JPEG changed: " + dest.name)
    image = Image.open(io.BytesIO(data)).convert("RGB")
    image.thumbnail((512, 512), Image.Resampling.LANCZOS)
    raw = io.BytesIO()
    image.save(raw, format="PNG", compress_level=1)
    if digest(raw.getvalue()) != r["png"]:
        raise ValueError("PNG encoding changed: " + dest.name)
    dest.write_bytes(raw.getvalue())


if __name__ == "__main__":
    Path("rgb").mkdir(exist_ok=True)
    Path("fresh_rgb").mkdir(exist_ok=True)
    Path("unseen_rgb").mkdir(exist_ok=True)
    Path("new_rgb").mkdir(exist_ok=True)
    inputs = (
        json.load(open("manifest.json"))
        + json.load(open("replication.json"))
        + json.load(open("unseen.json"))
        + json.load(open("new11.json"))
    )
    with ThreadPoolExecutor(6) as workers:
        list(workers.map(download, inputs))
    print("Verified", len(inputs), "RGB inputs")
