"""Local, single-writer supervision for the V17 relation learner."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from model import load
from network import attend, describe, objective

STATES = ("hold", "record", "train", "reject", "revoke")
BASE = Path(__file__).with_name("relation.npz")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(obj):
    return sha(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    )


def weight_hash(w):
    return sha(b"".join(a.tobytes() for a in w))


def measured(d):
    return d["source"] == "measurement"


def example(d):
    h = np.array(d["history"], dtype=float)
    delta = np.asarray(d["current"], float) - np.asarray(d["baseline"], float)
    if (
        h.shape != (8, 9)
        or delta.shape != (9,)
        or not np.isfinite(h).all()
        or not np.isfinite(delta).all()
    ):
        raise ValueError("Invalid feature array")
    return describe(h[None]), delta[None, 1:], delta[None, 0]


def inspect(d):
    if not measured(d):
        return dict(predicted=None, forward=None, reverse=None)
    z, x, y = example(d)
    predicted = float(attend(load(BASE), z)[0][0] @ x[0])
    reverse = (
        None if d["reverse"] is None else float(d["reverse"][0] - d["baseline"][0])
    )
    return dict(predicted=predicted, forward=float(y[0]), reverse=reverse)


def apply_training(samples):
    """Rebuild from the untouched parent, even when a middle example was revoked."""
    w = load(BASE)
    uses = []
    for d in sorted(samples, key=lambda d: d["id"]):
        if not measured(d):
            raise ValueError("Predictions cannot supply targets")
        data = example(d)
        prior = weight_hash(w)
        for _ in range(4):
            _, g = objective(w, *data)
            for a, b in zip(w, g):
                a -= 0.02 * b
        if not all(np.isfinite(v).all() for v in w):
            raise ValueError("Non-finite training result")
        uses.append(
            dict(id=d["id"], sample=digest(d), before=prior, after=weight_hash(w))
        )
    return w, uses


class Review:
    def __init__(self, items, events=()):
        self.items = {r["id"]: r for r in items}
        if len(self.items) != len(items):
            raise ValueError("Duplicate ID")
        self.fingerprints = {k: digest(r) for k, r in self.items.items()}
        self.anchor = digest(
            dict(dataset=self.fingerprints, base=sha(BASE.read_bytes()))
        )
        self.head = self.anchor
        self.state = {k: "hold" for k in self.items}
        self.log = []
        for e in events:
            if self._append(e["decision"]) != e:
                raise ValueError("Invalid event chain")

    def _append(self, d):
        k = d["id"]
        record = self.items[k]
        action = d["action"]
        if action not in STATES or not d["reason"].strip() or not d["reviewer"].strip():
            raise ValueError("Missing action, reason or reviewer")
        if d["sample"] != self.fingerprints[k] or digest(record) != d["sample"]:
            raise ValueError("Observation changed")
        if action in ("train", "record") and not measured(record):
            raise ValueError("Forecast excluded")
        if action == "revoke" and self.state[k] not in ("train", "record"):
            raise ValueError("No previous approval")
        if self.state[k] == action:
            raise ValueError("Duplicate decision")
        event = dict(previous=self.head, decision=d)
        self.head = digest(event)
        self.state[k] = action
        self.log.append(event)
        return event

    def export(self):
        if self.anchor != digest(
            dict(
                dataset={k: digest(d) for k, d in self.items.items()},
                base=sha(BASE.read_bytes()),
            )
        ):
            raise ValueError("Inputs changed")
        selected = [d for k, d in self.items.items() if self.state[k] == "train"]
        w, uses = apply_training(selected)
        cases = [k for k in self.items if self.state[k] in ("record", "train")]
        return w, dict(
            anchor=self.anchor,
            head=self.head,
            events=self.log,
            states=self.state,
            cases=cases,
            training=uses,
            model_hash=weight_hash(w),
        )

    def updated(self, batch):
        if batch["head"] != self.head:
            raise ValueError("Stale review. Regenerate review page.")
        updated = Review(list(self.items.values()), self.log)
        ids = set()
        for d in batch["decisions"]:
            if d["id"] in ids:
                raise ValueError("Repeated ID in batch")
            ids.add(d["id"])
            updated._append(d)
        if not ids:
            raise ValueError("No decisions")
        return updated


def read(items, path):
    if not path.exists():
        return Review(items)
    with np.load(path, allow_pickle=False) as f:
        manifest = json.loads(str(f["manifest"]))
        weights = [f["arr_0"], f["arr_1"]]
    r = Review(items, manifest["events"])
    _, rebuilt = r.export()
    if manifest != rebuilt or weight_hash(weights) != rebuilt["model_hash"]:
        raise ValueError("Checkpoint mismatch")
    return r


def commit(r, path):
    w, manifest = r.export()
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, *w, manifest=json.dumps(manifest))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return manifest


def page(r, path):
    data = [
        dict(
            id=k,
            sample=r.fingerprints[k],
            source=d["source"],
            session=d["session"],
            state=r.state[k],
            values=inspect(d),
        )
        for k, d in r.items.items()
    ]
    raw = json.dumps(dict(head=r.head, items=data)).replace("<", r"\u003c")
    path.write_text(
        Path(__file__).with_name("review.in").read_text().replace("__PAYLOAD__", raw)
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--apply", type=Path)
    p.add_argument("--state", type=Path, default=Path("active.npz"))
    p.add_argument("--page", type=Path, default=Path("review.html"))
    a = p.parse_args()
    r = read(json.loads(Path("observations.json").read_text()), a.state)
    if a.apply:
        r = r.updated(json.loads(a.apply.read_text()))
        commit(r, a.state)
    _, manifest = r.export()
    print(
        "Recorded",
        len(manifest["cases"]),
        "Trained",
        len(manifest["training"]),
        "Model",
        manifest["model_hash"],
    )
    page(r, a.page)


if __name__ == "__main__":
    main()
