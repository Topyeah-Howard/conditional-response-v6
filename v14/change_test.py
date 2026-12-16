"""A secondary test of proposals for new regions after the main benchmark."""

import numpy as np

from bench import CASES, obstruction, save
from memory import changes, propose_complete, remember, retrieve
from partition import build
from scenes import observe


def evaluate():
    rows = []
    for seed in range(31000, 31018):
        for case in CASES:
            frames, t, m, _, im, _ = observe(seed, case)
            b = remember(build(frames, t, m))
            src = changes(retrieve(b, im))
            q, gt = obstruction(im, seed)
            r = retrieve(b, q)
            groups = changes(r)
            proposed = groups >= 0
            filled = propose_complete(r["region"], r["unchecked"])
            best = max(
                [
                    ((groups == k) & gt).sum() / ((groups == k) | gt).sum()
                    for k in np.unique(groups[proposed])
                ],
                default=0.0,
            )
            rows.append(
                dict(
                    seed=seed,
                    case=case,
                    clean_alarm=int((src >= 0).any()),
                    clean_area=(src >= 0).mean(),
                    coverage=proposed[gt].mean(),
                    precision=(gt & proposed).sum() / max(1, proposed.sum()),
                    best_iou=best,
                    count=len(np.unique(groups[proposed])),
                    filled_old_on_new=(filled[gt] >= 0).mean(),
                )
            )
    save("changes", rows)


if __name__ == "__main__":
    evaluate()
