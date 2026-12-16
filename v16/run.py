"""Process an ordered sensor recording. Forecast files are never used as observations."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from model import load
from online import Learner, Observation, Observer, choose, clean


def save_state(path, agent):
    net = agent.net
    if net.replay is not None:
        raise ValueError("Checkpoint export is for guarded mode")
    data = dict(
        velocity=agent.velocity,
        steps=net.steps,
        step=net.step,
        lr=net.lr,
        rng=json.dumps(net.rng.bit_generator.state),
        time=np.array([o.time for o in agent.history]),
        frames=np.array([o.rgb for o in agent.history]),
        valid=np.array([o.valid for o in agent.history]),
        n=len(net.weights),
    )
    for key, items in [
        ("w", net.weights),
        ("base", agent.base),
        ("m", net.m),
        ("v", net.v),
    ]:
        data.update({key + str(i): a for i, a in enumerate(items)})
    np.savez_compressed(path, **data)


def restore(path):
    with np.load(path, allow_pickle=False) as f:

        def block(k):
            return [f[k + str(i)] for i in range(int(f["n"]))]

        net = Learner(block("w"), steps=int(f["steps"]), lr=float(f["lr"]))
        net.step = int(f["step"])
        net.rng.bit_generator.state = json.loads(str(f["rng"]))
        net.m = block("m")
        net.v = block("v")
        a = Observer(net, f["velocity"], block("base"))
        a.history = [
            clean(Observation(t, r, valid))
            for t, r, valid in zip(f["time"], f["frames"], f["valid"], strict=True)
        ]
        return a


def process(agent, frames, times, valid, folder):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    if any(folder.iterdir()):
        raise ValueError("Output folder must be empty")
    if len(times) < 1 or np.any(np.diff(times) <= 0) or not np.isfinite(times).all():
        raise ValueError("Invalid time order")
    if (
        frames.ndim != 4
        or frames.shape[0] != len(times)
        or valid.shape != frames.shape[:3]
    ):
        raise ValueError("Inconsistent frame dimensions")
    rows = []
    for i, (f, t, mask) in enumerate(zip(frames, times, valid, strict=True)):
        obs = clean(Observation(t, f, mask))
        start = agent.digest()
        selected = "none"
        residual = None
        if len(agent.history) == 5:
            forecast = agent.expect(t)
            selected = "online" if choose(agent, agent.base)[0] else "reference"
            assert agent.digest() == start
            np.savez_compressed(
                folder / f"expectation-{i:03}.npz",
                time=t,
                predicted_rgb=forecast.rgb,
                predicted_response=forecast.response,
                prior_support=forecast.supported,
            )
            if mask.any():
                residual = float(
                    np.abs(forecast.rgb[mask] * 255 - obs.rgb[mask]).mean()
                )
        report = agent.observe(obs)
        # This file represents measured data only. Unknown RGB values are redacted.
        if mask.any():
            np.savez_compressed(
                folder / f"observation-{i:03}.npz", time=t, rgb=obs.rgb, valid=obs.valid
            )
        end = agent.digest()
        if not mask.any() and start != end:
            raise RuntimeError("Unexpected state change")
        rows.append(
            dict(
                index=i,
                time=t,
                forecast=selected,
                observed_mae=residual,
                **report,
                before=start,
                after=end,
            )
        )
    with (folder / "audit.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    save_state(folder / "state.npz", agent)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recording", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resume", type=Path)
    p.add_argument(
        "--forecast", type=float, help="Extra future query without a measurement"
    )
    a = p.parse_args()
    with np.load(a.recording, allow_pickle=False) as f:
        if a.resume:
            agent = restore(a.resume)
            if not np.array_equal(agent.velocity, f["motion"]):
                raise ValueError("Changed camera velocity")
        else:
            w = load("weights/decoder71.npz")
            agent = Observer(Learner(w), f["motion"], w)
        rows = process(agent, f["frames"], f["time"], f["valid"], a.out)
    if a.forecast is not None:
        if a.forecast <= rows[-1]["time"]:
            raise ValueError("Specify a future time")
        digest = agent.digest()
        future = agent.expect(a.forecast)
        np.savez_compressed(
            a.out / "expectation-only.npz",
            time=a.forecast,
            predicted_rgb=future.rgb,
            predicted_response=future.response,
            prior_support=future.supported,
        )
        assert agent.digest() == digest
    for r in rows:
        print(r["index"], r["status"], r["measured"], r["steps"], r["forecast"])


if __name__ == "__main__":
    main()
