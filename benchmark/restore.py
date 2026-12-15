"""Fetch model assets and reproduce the exact recorded sample, without resampling."""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from download import get, MODELS
from prepare import fetch
import json, hashlib


def digest(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(file):
    for line in Path(file).read_text().splitlines():
        h, name = line.split()
        if digest(name) != h:
            raise RuntimeError("Checksum mismatch: " + name)


def restore():
    jobs = [
        (
            "u2netp.onnx",
            "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx",
        )
    ]
    revisions = {
        "B32": "6b7c523703ae26e39be4b03774966f8571c7f523",
        "SigLIP": "4649052661e53c7000355844105f8a1792088239",
        "L14": "c307790166907339eed5a9a53a249af534102536",
    }
    for name, repo in MODELS.items():
        for f in [
            "tokenizer.json",
            "preprocessor_config.json",
            "config.json",
            "tokenizer_config.json",
            "onnx/text_model_quantized.onnx",
            "onnx/vision_model_quantized.onnx",
        ]:
            jobs.append(
                (
                    name + "/" + f.split("/")[-1],
                    f"https://huggingface.co/Xenova/{repo}/resolve/{revisions[name]}/{f}",
                )
            )
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(get, jobs))
    check("assets.sha256")
    for folder in ("photos", "rgb"):
        Path(folder).mkdir(exist_ok=True)
    manifest = json.loads(Path("manifest.json").read_text())

    def recover(r):
        x = fetch(dict(r))
        if not x or x["hash"] != r["hash"]:
            raise RuntimeError("Missing or altered photo " + r["id"])

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(recover, manifest))
    check("pixels.sha256")
    print("All assets and common input images match.")


if __name__ == "__main__":
    restore()
