"""Forecast a requested view or partition the last observation."""

import argparse
from pathlib import Path

import numpy as np

from model import decode, forward, load
from response import analytic, partition, tokens


def predict(frames, times, v, w=None, method="decoder"):
    if method == "last":
        return dict(rgb=frames[-1].astype("f") / 255)
    if method == "no_motion":
        v = np.zeros(2)
    if method == "uniform_time":
        times = np.r_[np.linspace(times[0], times[-2], len(times) - 1), times[-1]]
    if method == "repeat":
        frames = np.repeat(frames[-1:], len(frames), axis=0)
    x, c = tokens(frames, times, v)
    if method == "geometry":
        logits = 40 * analytic(x)
    elif w is not None:
        logits = forward(x, w)[0]
    else:
        raise ValueError("Provide learned weights")
    rgb, d = decode(logits, c)
    d = d.reshape(frames.shape[1:3])
    return dict(rgb=rgb.reshape(frames.shape[1:]), response=d, groups=partition(d))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recording", type=Path)
    p.add_argument("--weights", default="weights/decoder71.npz")
    p.add_argument(
        "--target",
        type=float,
        help="Query time in seconds. Default is the last observation.",
    )
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    with np.load(a.recording, allow_pickle=False) as f:
        t = f["time"]
        if t.shape != (5,):
            raise ValueError("Provide five observation times")
        times = np.r_[t, t[-1] if a.target is None else a.target]
        result = predict(f["frames"], times, f["motion"], load(a.weights))
    np.savez_compressed(a.out, **result)
    print("Query time", times[-1], "Region count", len(np.unique(result["groups"])))


if __name__ == "__main__":
    main()
