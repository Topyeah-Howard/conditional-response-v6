"""Raw image to saliency mask. No label, pose or box passed to the network."""

import numpy as np, json, csv, time, sys
from pathlib import Path
from PIL import Image
import onnxruntime as ort


class Photo:
    def __init__(self, path):
        op = ort.SessionOptions()
        op.intra_op_num_threads = op.inter_op_num_threads = 1
        self.net = ort.InferenceSession(
            str(path), op, providers=["CPUExecutionProvider"]
        )

    def mask(self, pic):
        x = np.array(pic.resize((320, 320), Image.Resampling.LANCZOS), np.float32)
        x = (
            (x / max(x.max(), 1) - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
        ).astype("float32")
        m = self.net.run(
            [self.net.get_outputs()[0].name],
            {
                self.net.get_inputs()[0].name: np.ascontiguousarray(
                    x.transpose(2, 0, 1)[None]
                )
            },
        )[0][0, 0]
        r = Image.fromarray((m > (m.min() + m.max()) / 2).astype("uint8")).resize(
            pic.size, Image.Resampling.NEAREST
        )
        return np.asarray(r)


def run(weights):
    rows = json.loads(
        Path(
            "selection.json" if Path("selection.json").exists() else "manifest.json"
        ).read_text()
    )
    root = Path("reference")
    root.mkdir(exist_ok=True)
    engine = Photo(weights)
    for _ in range(3):
        engine.mask(Image.new("RGB", (512, 384), "gray"))
    with open("reference_cost.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "ms", "cpu_ms"])
        for i, r in enumerate(x for x in rows if x["part"] not in ["train", "cal"]):
            im = Image.open("images/" + r["id"] + ".png").convert("RGB")
            t = time.perf_counter()
            c = time.process_time()
            mask = engine.mask(im)
            w.writerow(
                [
                    r["id"],
                    1000 * (time.perf_counter() - t),
                    1000 * (time.process_time() - c),
                ]
            )
            Image.fromarray(mask).save(root / (r["id"] + ".png"))
            if i % 40 == 0:
                print(i, flush=True)
                f.flush()


if __name__ == "__main__":
    run(sys.argv[1])
