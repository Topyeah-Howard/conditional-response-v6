"""Offline replay. Evaluation-only truths are embedded in the inspector, never the recording."""

import base64
import json
from pathlib import Path

import numpy as np

from data import clip, measured
from model import load
from online import Learner, Observation, Observer, choose


def raw(a):
    return base64.b64encode(
        np.clip(np.rint(a), 0, 255).astype("uint8").tobytes()
    ).decode()


def generate():
    record = clip(5100, "shift", 4, True)
    f, t, v, m, *_ = record
    redacted = np.where(m[..., None], f, 0)
    np.savez_compressed("recording.npz", frames=redacted, time=t, motion=v, valid=m)
    w = load("weights/decoder71.npz")
    agent = Observer(Learner(w), v, w)
    rows = []
    for i, obs in enumerate(measured(record)):
        r = Observation(t[i], redacted[i], m[i])
        if i < 5:
            agent.observe(r)
            continue
        before = agent.digest()
        active, _, _ = choose(agent, w)
        predicted = agent.expect(t[i])
        assert before == agent.digest()
        report = agent.observe(r)
        rows.append(
            dict(
                frame=i,
                t=t[i],
                forecast=raw(255 * predicted.rgb),
                sensor=raw(r.rgb),
                valid=raw(r.valid),
                prior=raw(predicted.supported),
                hidden_truth=raw(obs.rgb),
                active=active,
                before=before,
                after=agent.digest(),
                **report,
            )
        )
    Path("evidence.html").write_text(
        Path("viewer.in").read_text().replace("__PAYLOAD__", json.dumps(rows))
    )


if __name__ == "__main__":
    generate()
