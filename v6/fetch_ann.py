from pathlib import Path
import urllib.request as u, shutil, time
from concurrent.futures import ThreadPoolExecutor

root = "https://storage.googleapis.com/openimages/v5/"


def fetch(i):
    url = root + (
        f"train-masks/train-masks-{i}.zip"
        if i != "labels"
        else "train-annotations-object-segmentation.csv"
    )
    target = Path("train" + i + ".zip") if i != "labels" else Path("objects.csv")
    if target.exists():
        return
    for attempt in range(3):
        try:
            with (
                u.urlopen(url, timeout=160) as data,
                open(str(target) + ".part", "wb") as f,
            ):
                print(url, data.headers.get("Content-Length"), flush=True)
                if i == "labels":
                    f.write(data.readline())
                    for l in data:
                        if l[:1] in [b"0", b"1", b"2"]:
                            f.write(l)
                else:
                    shutil.copyfileobj(data, f, 1 << 20)
            Path(str(target) + ".part").rename(target)
            print("ok", i, flush=True)
            return
        except Exception as e:
            print(e)
            time.sleep(1)
    raise RuntimeError(url)


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as e:
        list(e.map(fetch, ["labels", "0", "1", "2"]))
