"""Replay the pinned selection, without the full annotation CSV."""

from source import *
from fetch_ann import root
import shutil


def archive(pair):
    s, k = pair
    dest = Path(s + k + ".zip")
    if dest.exists():
        return
    url = root + f"{s}-masks/{s}-masks-{k}.zip"
    with u.urlopen(url, timeout=240) as r, open(str(dest) + ".part", "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    Path(str(dest) + ".part").rename(dest)


if __name__ == "__main__":
    rows = json.loads(Path("manifest.json").read_text())
    with ThreadPoolExecutor(3) as e:
        list(e.map(archive, sorted(set((split(r), r["id"][0]) for r in rows))))
    build(rows)
