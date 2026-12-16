"""Pooled real-photo comparisons with fixed paired bootstrap draws."""

from summarize import read, groups, mean, save
import numpy as np


def run():
    photos = [
        r for r in read("still") if r["group"] in ["vehicle", "diverse", "unseen"]
    ]
    d = groups(photos, lambda r: r["method"])
    rng = np.random.default_rng(113)
    rows = []
    for k in ["v11", "coarse", "uniform", "dense", "adaptive"]:
        row = dict(method=k, n=len(d[k]), ms=mean(d[k], "ms"), cpu=mean(d[k], "cpu"))
        for metric in ["iou", "bf"]:
            x = np.array(
                [
                    float(a[metric]) - float(b[metric])
                    for a, b in zip(d["adaptive"], d[k])
                    if a["key"] == b["key"]
                ]
            )
            assert len(x) == 540
            row[metric] = mean(d[k], metric)
            row[metric + "_gain"] = x.mean()
            row[metric + "_low"], row[metric + "_high"] = np.percentile(
                x[rng.integers(len(x), size=(3000, len(x)))].mean(1), [2.5, 97.5]
            )
        rows.append(row)
    save("pooled", rows)
    rows = []
    for (k, t), d in groups(read("arrival"), lambda r: (r["mode"], r["t"])).items():
        rows.append(
            dict(mode=k, t=t, n=len(d), **{f: mean(d, f) for f in list(d[0])[4:]})
        )
    save("arrival_summary", rows)


if __name__ == "__main__":
    run()
