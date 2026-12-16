"""Counterfactual replay. Keep image-level budgets fixed and change only window order."""

import json, csv, base64
from pathlib import Path
from unittest.mock import patch
import cv2, numpy as np
from train_local import read as image
from report8 import read, write, SPLITS
from engine8 import LocalEngine
from local import crop, locate


def replay():
    index = {r["id"]: r for r in json.loads(Path("manifest.json").read_text())}
    net = LocalEngine()
    fixed = np.argsort(-net.prior, kind="stable")
    outputs = []
    for split in SPLITS:
        rows = read(split)
        maps = {
            k: {r["id"]: r for r in rows if r["method"] == k}
            for k in ("base", "adaptive", "fast", "v7", "rank3")
        }
        for uid, r in maps["adaptive"].items():
            rgb = image(index[uid])
            mask = net.seg(rgb)
            template = cv2.resize(
                crop(mask, locate(mask)), (80, 48), interpolation=cv2.INTER_NEAREST
            )
            bits = base64.b64encode(np.packbits(template).tobytes()).decode()
            out = dict(
                split=split,
                id=uid,
                label=r["label"],
                v7=maps["v7"][uid]["pred"],
                mask=bits,
            )
            for key in ["adaptive", "fast"]:
                src = maps[key][uid]
                ans = net.classify(rgb, key)
                assert src["pred"] == ans["top"] and src["verdict"] == ans["verdict"]
                assert src["positions"] == " ".join(
                    str(x["index"]) for x in ans["selected"]
                )
                k = int(src["count"])
                out[key] = src["pred"]
                out[key + "_positions"] = src["positions"]
                out[key + "_verdict"] = src["verdict"]
                out[key + "_segment"] = int(src["segment"])
                out[key + "_ms"] = float(src["ms"])
                out[key + "_area"] = float(src["area"])
                out[key + "_preview"] = maps["base"][uid]["pred"] if k else src["pred"]
                if k:
                    # Both policies below use the very same trained head, coordinates
                    # and number of fine windows. No reference to the image label.
                    with patch("engine8.ranking", return_value=fixed):
                        other = net.classify(rgb, "rank" + str(k))
                    assert len(other["selected"]) == k
                    out[key + "_static"] = other["top"]
                else:
                    out[key + "_static"] = src["pred"]
            outputs.append(out)
        print("replayed", split, flush=True)
    write("matched", outputs)


if __name__ == "__main__":
    replay()
