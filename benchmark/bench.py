"""Batch 1, CPU, one run per subprocess, input = decoded common RGB image."""

import os, sys, time, json, csv, gc, resource
from pathlib import Path

os.environ.update(
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    NUMBA_NUM_THREADS="1",
    RAYON_NUM_THREADS="1",
    TOKENIZERS_PARALLELISM="false",
)
if hasattr(os, "sched_setaffinity"):
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
import numpy as np
from PIL import Image

LABELS = ["bus", "van"]
PROMPTS = ["a photo of a bus.", "a photo of a van."]


def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def resident():
    return (
        int(Path("/proc/self/statm").read_text().split()[1])
        * os.sysconf("SC_PAGE_SIZE")
        / 1048576
    )


def clock():
    return time.perf_counter_ns(), time.process_time_ns()


def elapsed(t):
    w, c = clock()
    return (w - t[0]) * 1e-6, (c - t[1]) * 1e-6


def vision(name):
    from tokenizers import Tokenizer
    import onnxruntime as ort

    ort.set_default_logger_severity(3)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    folder = Path(name)

    def make(which):
        return ort.InferenceSession(
            str(folder / (which + "_model_quantized.onnx")),
            opts,
            providers=["CPUExecutionProvider"],
        )

    sig = name == "SigLIP"
    cfg = json.loads((folder / "preprocessor_config.json").read_text())
    tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
    if sig:
        tok.enable_padding(length=64, pad_id=1, pad_token="</s>")
    ids = np.array([tok.encode(p).ids for p in PROMPTS], dtype=np.int64)
    text = make("text")
    vectors = text.run(["pooler_output" if sig else "text_embeds"], {"input_ids": ids})[
        0
    ]
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    del text, tok
    gc.collect()
    v = make("vision")
    mean = np.array(cfg["image_mean"], dtype=np.float32)
    std = np.array(cfg.get("image_std", [0.5] * 3), dtype=np.float32)

    def infer(pic):
        w, h = pic.size
        if sig:
            pic = pic.resize((224, 224), Image.Resampling.BICUBIC)
        else:
            size = (224, 224 * h // w) if w <= h else (224 * w // h, 224)
            pic = pic.resize(size, Image.Resampling.BICUBIC)
            x = (size[0] - 224) // 2
            y = (size[1] - 224) // 2
            pic = pic.crop((x, y, x + 224, y + 224))
        pixels = (np.asarray(pic, dtype=np.float32) / 255 - mean) / std
        x = np.ascontiguousarray(pixels.transpose(2, 0, 1)[None])
        vec = v.run(["pooler_output" if sig else "image_embeds"], {"pixel_values": x})[
            0
        ][0]
        scores = vectors @ (vec / np.linalg.norm(vec))
        assert np.isfinite(scores).all()
        pred = LABELS[int(scores.argmax())]
        return pred, pred, "", float(scores[0] - scores[1]), ""

    return infer, sum(p.stat().st_size for p in folder.glob("*.onnx"))
