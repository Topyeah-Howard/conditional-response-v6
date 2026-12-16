"""Derive all reported metrics from the frozen per-image runs."""

import csv, json
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
from collections import Counter
from statistics import mean

NAMES = {
    "v6": "V6 vehicle",
    "shape600": "Refitted mask only",
    "adaptive200": "V7 adaptive (200)",
    "full600": "V7 all stages (600)",
    "visual600": "V7 adaptive 2D (600)",
    "adaptive600": "V7 adaptive + review (600)",
}
SPLIT = {"test": "Previous test set", "holdout": "Fresh validation set"}


def read(name):
    with open("results/" + name + ".csv") as f:
        return list(csv.DictReader(f))


def export(name, rows):
    with open("results/" + name + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def run():
    curves = []
    metrics = []
    pages = []
    for split, title in SPLIT.items():
        data = read(split + "_predictions")
        base = {r["id"]: r["label"] == r["pred"] for r in data if r["method"] == "v6"}
        n = len(base)
        pages.extend(
            [
                f"## {title} ({n} photos)",
                "",
                "| Pipeline | Hits | Accuracy | Bus recall | Van recall | Mean ms | P95 ms | CPU ms |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for model, label in NAMES.items():
            rows = [r for r in data if r["method"] == model]
            assert len(rows) == n and {r["id"] for r in rows} == set(base)
            correct = [r["label"] == r["pred"] for r in rows]
            hits = sum(correct)
            win = sum(c and not base[r["id"]] for r, c in zip(rows, correct))
            lose = sum((not c) and base[r["id"]] for r, c in zip(rows, correct))
            lower, upper = binomtest(hits, n).proportion_ci(method="wilson")
            p = binomtest(win, win + lose).pvalue if win + lose else 1
            accepted = [r for r in rows if r["verdict"] in ["bus", "van"]]
            vals = Counter(r["verdict"] for r in rows)
            bus = sum(r["pred"] == r["label"] == "bus" for r in rows) * 200 / n
            van = sum(r["pred"] == r["label"] == "van" for r in rows) * 200 / n
            latency = [float(r["ms"]) for r in rows]
            cpu = mean(float(r["cpu_ms"]) for r in rows)
            m = dict(
                split=split,
                model=model,
                n=n,
                hits=hits,
                accuracy=hits / n,
                lower95=lower,
                upper95=upper,
                bus_recall=bus / 100,
                van_recall=van / 100,
                mean_ms=mean(latency),
                p95_ms=np.percentile(latency, 95),
                cpu_ms=cpu,
                fps=1000 / mean(latency),
                single=len(accepted),
                single_correct=sum(r["verdict"] == r["label"] for r in accepted),
                overlap=vals["overlap"],
                unresolved=vals["unresolved"],
                wins=win,
                losses=lose,
                paired_p=p,
                reviews=sum(int(r["review"]) for r in rows),
                forced_hits=sum(r["forced"] == r["label"] for r in rows),
            )
            metrics.append(m)
            pages.append(
                f"| {label} | {hits} | {hits / n:.2%} | {bus:.1f}% | {van:.1f}% | {m['mean_ms']:.2f} | {m['p95_ms']:.2f} | {cpu:.2f} |"
            )
        pages.extend(
            [
                "",
                f"Compared with V6, the 600-image adaptive model corrected {win} predictions and introduced {lose} errors. The paired exact McNemar p-value is {p:.3g}. Its Wilson 95% accuracy interval is {lower:.1%} to {upper:.1%}.",
                "",
                f"The model returned one label on {m['single']}/{n} photos ({m['single_correct']} correct), accepted both labels on {m['overlap']} and left {m['unresolved']} unresolved. The table scores a forced first choice on every photo, including ambiguous cases.",
                "",
                f"Geometric review ran on {m['reviews']} photos. Forcing the geometry-augmented score on those cases yielded {m['forced_hits']} correct predictions overall. No automatic label override was enabled. Exit counts by S were "
                + ", ".join(
                    f"{s} ({k} images)"
                    for s, k in sorted(Counter(int(r["stage"]) for r in rows).items())
                )
                + ".",
                "",
            ]
        )
        sweep = read(split + "_sweep")
        timings = read(split + "_timings")
        for level in [
            "coarse",
            "shape",
            "s_4",
            "s_6",
            "s_8",
            "s_12",
            "s_16",
            "s_24",
            "s_32",
        ]:
            subset = [r for r in sweep if r["level"] == level and r["n"] == "600"]
            times = [float(r["ms"]) for r in timings if r["level"] == level]
            assert len(subset) == len(times) == n
            b = sum(r["label"] == r["pred"] == "bus" for r in subset)
            v = sum(r["label"] == r["pred"] == "van" for r in subset)
            curves.append(
                dict(
                    split=split,
                    level=level,
                    bus_recall=2 * b / n,
                    van_recall=2 * v / n,
                    bus_intrusion=1 - 2 * v / n,
                    van_intrusion=1 - 2 * b / n,
                    accuracy=(b + v) / n,
                    mean_ms=mean(times),
                    p95_ms=np.percentile(times, 95),
                )
            )
    export("metrics", metrics)
    export("grid", curves)
    pages.extend(
        [
            "## Isolated scale sweep",
            "",
            "Each numeric setting adds one local image grid to the silhouette descriptor. Increasing S raises spatial resolution. The multi-stage policy combines several settings. The sweep uses the 600-image fit. Each timing includes a fresh segmentation.",
            "",
            "| Level | Test accuracy | Test ms | Validation accuracy | Validation ms |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for r, t in zip(curves[:9], curves[9:]):
        pages.append(
            f"| {r['level']} | {r['accuracy']:.2%} | {r['mean_ms']:.2f} | {t['accuracy']:.2%} | {t['mean_ms']:.2f} |"
        )
    pages.extend(
        [
            "",
            "The observed grid is discrete. The best scale can change across samples. These data do not establish a universal threshold or prove that excessive precision always causes within-class fragmentation.",
            "",
            "## Simulation only",
            "",
            "The inverse model takes silhouettes of 30 held-out simulated vehicle bodies from 300 viewpoints. It predicts candidate shapes and angles, then projects the best hypothesis at two unseen azimuths (±35°). Masks are centered and normalized before scoring.",
            "",
            "| Input | Mean absolute yaw error | Mean novel-view IoU | Mean projections |",
            "|---|---:|---:|---:|",
        ]
    )
    for c in ["full", "partial"]:
        a = [r for r in read("simulation") if r["case"] == c]
        avg = lambda k: mean(float(r[k]) for r in a)
        pages.append(
            f"| {c} | {avg('yaw_error_deg'):.2f}° | {avg('novel_iou'):.2%} | {avg('rendered'):.2f} |"
        )
    intro = [
        "# V7 adaptive vehicle recognition",
        "",
        "V7 reads image gradients inside the estimated vehicle region and across the full frame. Both versions retain the V6 vehicle segmenter. The largest observed gain comes from using the RGB image beyond the initial mask. The 3D branch checks the fit of ambiguous cases and exposes candidate views. It did not improve forced classification here.",
        "",
        "Each split contains equal numbers of Bus and Van. The 200-image head uses the previous classification training set. The 600-image head adds 400 labeled images already used to train the frozen segmenter. The 100-image validation set comes from a separate Open Images split with distinct IDs and digests. No images from either evaluation set are used for fitting or routing.",
        "",
    ]
    end = [
        "",
        "Real photographs have no pose or hidden-view ground truth in this experiment. The simulated IoU does not measure real-world reconstruction fidelity.",
        "",
        "## Measurement protocol",
        "",
        "Intel Xeon Platinum 8573C, Linux, Python 3.12, one logical CPU, batch size one. The methods run in randomized order on each decoded image after warm-up. Wall time includes segmentation, feature extraction, conditional review and decision. It excludes I/O, decoding, initialization and compilation. One timing per image, subject to shared-host variation. CPU time measures execution time, not energy. The isolated grid was timed separately.",
        "",
        "The original test set has been examined in prior work. The new 100 images provide a second check within the same dataset. Near duplicates, collection biases and contextual cues in the full frame remain possible. See [the method](README.md) and [machine-readable results](results/metrics.csv).",
    ]
    Path("TEST_RESULTS.md").write_text("\n".join(intro + pages + end) + "\n")
    print(Path("TEST_RESULTS.md").read_text())


if __name__ == "__main__":
    run()
