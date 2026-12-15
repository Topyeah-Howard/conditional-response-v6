"""Restore the pinned RGB inputs from Open Images."""

from pathlib import Path
import hashlib
from PIL import Image
import urllib.request as u


def fetch(row):
    split = row["split"]
    img = row["id"]
    p = Path(f"photos/{img}.jpg")
    for host in [
        "s3.amazonaws.com/open-images-dataset",
        "open-images-dataset.s3.amazonaws.com",
    ]:
        try:
            if not p.exists():
                with u.urlopen(f"https://{host}/{split}/{img}.jpg", timeout=25) as r:
                    data = r.read()
                Image.open(io.BytesIO(data)).verify()
                p.write_bytes(data)
            with Image.open(p) as raw:
                im = raw.convert("RGB")
                row.update(
                    w=im.width,
                    h=im.height,
                    hash=hashlib.sha256(p.read_bytes()).hexdigest(),
                )
                im.thumbnail((512, 512), Image.Resampling.LANCZOS)
                im.save(f"rgb/{img}.png", compress_level=1)
            return row
        except Exception as e:
            msg = str(e)[:120]
    print("unavailable", img, msg, flush=True)
    return None
