"""Export five observations and an offline interactive signal inspector."""

import base64
import json
from pathlib import Path

import numpy as np

from bench import MODES
from metrics import score
from model import decode, forward, load, softmax
from response import analytic, partition, tokens
from scenes import H, W, sequence, unseen


def raw(a):
    return base64.b64encode(
        np.rint(np.clip(a, 0, 255)).astype("uint8").tobytes()
    ).decode()


def generate():
    out = {}
    for mode in MODES[:-1]:
        f, t, v, l, d = sequence(2000, mode)
        if mode == "standard":
            np.savez_compressed("recording", frames=f[:-1], time=t[:-1], motion=v)
        x, c = tokens(f[:-1], t, v)
        mask = unseen(l, t, v, d)
        data = dict(
            rgb=raw(f),
            hidden=raw(mask),
            truth=raw(l[-1]),
            t=t.tolist(),
            v=v.tolist(),
            methods={},
        )
        for kind in ["decoder", "mean", "geometry"]:
            logits = (
                40 * analytic(x)
                if kind == "geometry"
                else forward(x, load("weights/" + kind + "71.npz"))[0]
            )
            rgb, depth = decode(logits, c)
            rgb = rgb.reshape(H, W, 3) * 255
            labels = partition(depth.reshape(H, W))
            data["methods"][kind] = dict(
                rgb=raw(rgb),
                groups=raw(labels),
                p=raw(255 * softmax(logits)),
                error=float(abs(rgb - f[-1]).mean()),
                iou=float(score(l[-1], labels)["matched_iou"]),
            )
        out[mode] = data
    Path("signals.html").write_text(
        Path("viewer.in").read_text().replace("__DATA__", json.dumps(out))
    )


if __name__ == "__main__":
    generate()
