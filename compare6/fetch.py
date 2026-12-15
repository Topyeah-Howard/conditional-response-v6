from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import urllib.request as u, shutil, hashlib

base = "https://huggingface.co/onnx-community/siglip2-base-patch16-224-ONNX/resolve/"


def download(fn):
    p = Path("SigLIP2") / Path(fn).name
    for revision in ["dedd1e35000301332db9d8d769b3c0f9d5af72ad", "main", "main"]:
        try:
            with (
                u.urlopen(base + revision + "/" + fn, timeout=90) as r,
                open(str(p) + ".part", "wb") as f,
            ):
                shutil.copyfileobj(r, f, 1 << 20)
                if r.headers.get("Content-Length"):
                    assert int(r.headers["Content-Length"]) == f.tell()
            Path(str(p) + ".part").replace(p)
            print(
                p,
                p.stat().st_size,
                hashlib.sha256(p.read_bytes()).hexdigest(),
                flush=True,
            )
            return
        except Exception as e:
            print(fn, str(e)[:100], flush=True)
    raise RuntimeError(fn)


if __name__ == "__main__":
    Path("SigLIP2").mkdir(exist_ok=True)
    with ThreadPoolExecutor(4) as ex:
        list(
            ex.map(
                download,
                [
                    "tokenizer.json",
                    "preprocessor_config.json",
                    "config.json",
                    "tokenizer_config.json",
                    "onnx/text_model_quantized.onnx",
                    "onnx/vision_model_quantized.onnx",
                ],
            )
        )
