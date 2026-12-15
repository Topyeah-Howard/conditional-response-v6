"""Fixed 224 x 224 SigLIP 2 inference, separate text and image encoders."""

import gc, json
import numpy as np
from PIL import Image
from tokenizers import Tokenizer
import onnxruntime as ort
from bench import PROMPTS, LABELS


def load(path):
    ort.set_default_logger_severity(3)

    def session(modality):
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        return ort.InferenceSession(
            str(path / (modality + "_model_quantized.onnx")),
            options,
            providers=["CPUExecutionProvider"],
        )

    tok = Tokenizer.from_file(str(path / "tokenizer.json"))
    tok.enable_padding(length=64, pad_id=0, pad_token="<pad>")
    ids = np.asarray([tok.encode(s.lower()).ids for s in PROMPTS], dtype=np.int64)
    assert ids.shape == (2, 64)
    txt = session("text")
    emb = txt.run(["pooler_output"], {"input_ids": ids})[0]
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    del txt, tok
    gc.collect()
    model = session("vision")
    cfg = json.loads((path / "preprocessor_config.json").read_text())
    mean = np.asarray(cfg["image_mean"], dtype=np.float32)
    std = np.asarray(cfg["image_std"], dtype=np.float32)
    resample = Image.Resampling(cfg["resample"])
    wh = (cfg["size"]["width"], cfg["size"]["height"])

    def infer(pic):
        px = (np.asarray(pic.resize(wh, resample), dtype=np.float32) / 255 - mean) / std
        inp = np.ascontiguousarray(px.transpose(2, 0, 1)[None])
        vec = model.run(["pooler_output"], {"pixel_values": inp})[0][0]
        scores = emb @ (vec / np.linalg.norm(vec))
        assert np.isfinite(scores).all()
        return (LABELS[int(scores.argmax())],)

    return infer, sum(
        (path / (part + "_model_quantized.onnx")).stat().st_size
        for part in ["text", "vision"]
    )
