"""Hold observed history length fixed when varying training duration."""

import numpy as np

from experiment import decision, save
from model import load
from network import fit
from scene import Scene, measure


def run():
    histories = [Scene(i).history(18) for i in range(12000, 12048)]
    weights = {}
    weights[800], _ = fit(histories, checkpoints=weights)
    for a, b in zip(weights[800], load("relation.npz")):
        np.testing.assert_allclose(a, b, atol=1e-6)
    rows = []
    for i in range(13000, 13064):
        scene = Scene(i)
        h = scene.history()
        base = np.mean([measure(scene.scan(scene.base, t)) for t in [-2, -1]], 0)
        for case in ("joint", "local_fault"):
            front = np.stack([measure(scene.event(case, t)) for t in range(4)])
            for steps, w in weights.items():
                choose, estimated, _ = decision(base, front, h, w)
                observed = front[:, 0].mean() - base[0]
                rows.append(
                    dict(
                        seed=i,
                        case=case,
                        steps=steps,
                        write=int(choose),
                        discrepancy=abs(observed - estimated),
                    )
                )
    save("training_ablation", rows)
    for n in weights:
        print(
            n,
            [
                sum(r["write"] for r in rows if r["steps"] == n and r["case"] == c)
                for c in ("joint", "local_fault")
            ],
        )


if __name__ == "__main__":
    run()
