"""Simulation of review decisions using independent measurements, without human raters."""

import csv
import json
from pathlib import Path

import numpy as np

from review import Review, apply_training, attend, example, inspect, weight_hash


def propose(r, actions):
    decisions = [
        dict(
            id=i,
            action=a,
            reviewer="simulated-review",
            sample=r.fingerprints[i],
            reason="Controlled experiment",
        )
        for i, a in actions.items()
        if r.state[i] != a
    ]
    return dict(head=r.head, decisions=decisions)


def validate(d):
    v = inspect(d)
    if v["forward"] is None or v["reverse"] is None:
        return "hold"
    if abs(v["forward"] - v["reverse"]) > 0.85:
        return "reject"
    if abs(v["predicted"] - v["forward"]) > 0.85:
        return "record"
    return "train"


def run():
    items = json.loads(Path("observations.json").read_text())
    evaluation = json.loads(Path("results/evaluation.json").read_text())
    review = Review(items)
    regular = {i: validate(d) for i, d in review.items.items()}
    train_all = {
        i: "train" for i, d in review.items.items() if d["source"] == "measurement"
    }
    admit_novel = {i: ("train" if a == "record" else a) for i, a in regular.items()}
    context = {
        i: "train"
        for i, d in review.items.items()
        if d["source"] == "measurement"
        and abs(inspect(d)["predicted"] - inspect(d)["forward"]) < 0.85
    }
    # The scoring file is read only once the independent review policy is fixed.
    truth = json.loads(Path("results/simulator_labels.json").read_text())
    bad = next(i for i, v in truth.items() if v == "local_fault" and i > "R015")
    clean = review.updated(propose(review, regular))
    mistaken = review.updated(propose(review, regular | {bad: "train"}))
    revoked = mistaken.updated(propose(mistaken, {bad: "revoke"}))
    novel = review.updated(propose(review, admit_novel))
    variants = dict(
        parent=review,
        all_measurements=review.updated(propose(review, train_all)),
        context_only=review.updated(propose(review, context)),
        two_scope=clean,
        including_rare=novel,
        mistaken=mistaken,
        revoked=revoked,
    )
    rows = []
    for name, r in variants.items():
        w, m = r.export()
        ids = [z["id"] for z in m["training"]]
        err = {"joint": [], "independent": []}
        for d in evaluation:
            z, x, y = example(d)
            err[d["case"]].append(abs(float(attend(w, z)[0][0] @ x[0] - y[0])))
        rows.append(
            dict(
                policy=name,
                trained=len(ids),
                faults_trained=sum("fault" in truth[i] for i in ids),
                rare_recorded=sum(truth[i] == "independent" for i in m["cases"]),
                rare_trained=sum(truth[i] == "independent" for i in ids),
                joint_mae=np.mean(err["joint"]),
                independent_mae=np.mean(err["independent"]),
                model_hash=m["model_hash"],
            )
        )
    check = lambda rr: rr.export()[1]["model_hash"]
    assert check(clean) == check(revoked) != check(mistaken)
    assert check(novel) != check(clean)
    replay = [d for d in items if regular[d["id"]] == "train"]
    assert weight_hash(apply_training(replay)[0]) == check(revoked)
    with open("results/summary.csv", "w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    Path("results/withdrawal.json").write_text(
        json.dumps(
            dict(
                id=bad,
                first=check(clean),
                mistake=check(mistaken),
                withdrawn=check(revoked),
                subsequent_examples=sum(d["id"] > bad for d in replay),
            ),
            indent=2,
        )
    )
    with open("results/decisions.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(
            ["id", "simulator_case", "context_only", "two_scope", "including_rare"]
        )
        for i, k in truth.items():
            w.writerow([i, k, context.get(i, "hold"), regular[i], admit_novel[i]])


if __name__ == "__main__":
    run()
