from pathlib import Path
import urllib.request as u
import shutil
import time

MODELS = {
    "B32": "clip-vit-base-patch32",
    "SigLIP": "siglip-base-patch16-224",
    "L14": "clip-vit-large-patch14",
}


def get(task):
    fn, url = task
    p = Path(fn)
    if p.is_file():
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    for i in range(2):
        try:
            with u.urlopen(url, timeout=120) as r:
                with open(str(p) + ".part", "wb") as f:
                    shutil.copyfileobj(r, f, 1 << 20)
                if r.headers.get("Content-Length"):
                    assert (
                        int(r.headers["Content-Length"])
                        == Path(str(p) + ".part").stat().st_size
                    )
            Path(str(p) + ".part").replace(p)
            print(p, p.stat().st_size, flush=True)
            return
        except Exception as e:
            print(fn, str(e)[:90], flush=True)
            time.sleep(2)

    raise RuntimeError(f"Download failed: {fn}")
