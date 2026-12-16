"""Independent scene evaluation. Score full simulator frames only outside the learner."""

import csv
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from data import archive, clip, measured, warm
from metrics import score
from model import decode, forward, load
from online import Learner, Observation, checksum, choose
from response import partition

INIT = (71, 72, 73)
ADAPT = range(5100, 5112)
PROBE = range(6100, 6132)
REPLAY = range(4100, 4112)
OUT = Path("results")


def save(key, rows):
    with (OUT / (key + ".csv")).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def summary(rows, keys, fields):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    out = []
    for group, values in groups.items():
        fields_out = {}
        for field in fields:
            a = [v[field] for v in values if v[field] is not None]
            fields_out[field] = np.mean(a) if a else None
        out.append(dict(zip(keys, group)) | dict(n=len(values)) | fields_out)
    return out


def evaluate(streams, obs, truth, labels, d, meta):
    # The learner gets no future readout at forecast time.
    start = time.perf_counter()
    x, c, ok = streams["frozen"]._inputs(obs.time)
    prep = time.perf_counter() - start
    base = streams["frozen"].net.weights
    start = time.perf_counter()
    use, old, new = choose(streams["direct"], base)
    gate = time.perf_counter() - start
    rows = {}
    for key, s in streams.items():
        start = time.perf_counter()
        rgb, r = decode(forward(x, s.net.weights)[0], c)
        rgb = rgb.reshape(truth.shape)
        response = r.reshape(labels.shape)
        groups = partition(response)
        ms = (time.perf_counter() - start + prep) * 1000
        a = score(labels, groups)
        err = np.abs(rgb * 255 - truth).mean(2)
        rows[key] = meta | dict(
            method=key,
            mae=float(err.mean()),
            observed_mae=float(err[obs.valid].mean()) if obs.valid.any() else None,
            absent_mae=float(err[~obs.valid].mean()) if not obs.valid.all() else None,
            response_mae=float(np.abs(response - d[labels]).mean()),
            iou=a["matched_iou"],
            pair_f1=a["pair_f1"],
            forecast_ms=ms,
            used_online=int(key != "frozen"),
            base_check=None,
            new_check=None,
        )
    candidate = rows["direct" if use else "frozen"]
    rows["guarded"] = candidate | dict(
        method="guarded",
        forecast_ms=candidate["forecast_ms"] + gate * 1000,
        base_check=old,
        new_check=new,
    )
    return list(rows.values())


def run():
    OUT.mkdir(exist_ok=True)
    memory = archive(REPLAY)
    rolling = []
    changes = []
    test = []
    for init in INIT:
        w = load(f"weights/decoder{init}.npz")
        nets = {
            "frozen": Learner(w, steps=0),
            "direct": Learner(w),
            "replay": Learner(w, replay=memory),
        }
        for seed in ADAPT:
            record = clip(seed, "shift", extra=4, drop=True)
            f, t, v, m, labels, d = record
            streams = {k: warm(net, record) for k, net in nets.items()}
            for i, obs in enumerate(measured(record)[5:], 5):
                meta = dict(
                    init=init,
                    seed=seed,
                    frame=i,
                    kind="missing"
                    if not obs.valid.any()
                    else ("full" if obs.valid.all() else "partial"),
                )
                # The simulator retains the truth separately. The sensor returns only valid bytes.
                blanked = Observation(
                    obs.time, np.where(obs.valid[..., None], obs.rgb, 0), obs.valid
                )
                before = {k: s.digest() for k, s in streams.items()}
                rolling.extend(evaluate(streams, blanked, f[i], labels[i], d, meta))
                for key, s in streams.items():
                    assert before[key] == s.digest()
                    prev = checksum(s.net.weights)
                    start = time.perf_counter()
                    report = s.observe(blanked)
                    ms = (time.perf_counter() - start) * 1000
                    same = before[key] == s.digest()
                    if not obs.valid.any():
                        assert same
                    changes.append(
                        meta
                        | dict(
                            method=key,
                            **report,
                            unchanged=int(same),
                            weights_changed=int(prev != checksum(s.net.weights)),
                            observe_ms=ms,
                        )
                    )
        for key in ["direct", "replay"]:
            np.savez_compressed(OUT / f"{key}{init}", *nets[key].weights)
        print(init, "trained", flush=True)
        for mode in ["standard", "shift", "shape"]:
            for seed in PROBE:
                record = clip(seed, mode)
                f, t, v, m, labels, d = record
                streams = {k: warm(net, record) for k, net in nets.items()}
                obs = measured(record)[5]
                test.extend(
                    evaluate(
                        streams,
                        obs,
                        f[-1],
                        labels[-1],
                        d,
                        dict(init=init, seed=seed, mode=mode),
                    )
                )
            print(init, mode, flush=True)
        save("readouts", changes)
        save("rolling", rolling)
        save("held_out", test)
        keys = [
            "mae",
            "observed_mae",
            "absent_mae",
            "response_mae",
            "iou",
            "pair_f1",
            "forecast_ms",
            "used_online",
        ]
        save("stream_means", summary(rolling, ["kind", "method"], keys))
        save("summary", summary(test, ["mode", "method"], keys))
        save("by_init", summary(test, ["init", "mode", "method"], keys))


if __name__ == "__main__":
    run()
