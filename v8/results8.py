"""Recompute the text report, dashboard and paired analyses without original photos."""

import json, base64
from pathlib import Path
from report8 import read, write, summarize, measure, NAMES, SPLITS, binomtest


def paired(data, mode, ref):
    wins = sum(x[mode] == x["label"] != x[ref] for x in data)
    losses = sum(x[ref] == x["label"] != x[mode] for x in data)
    return dict(
        corrected=wins,
        introduced=losses,
        p=binomtest(wins, wins + losses).pvalue if wins + losses else 1.0,
    )


def main():
    stats, zones, pairs = summarize()
    pooled, pooled_z, pooled_p = measure("pooled", sum([read(k) for k in SPLITS], []))
    write("pooled", pooled)
    data = read("matched")
    cfg = json.loads(Path("policy8.json").read_text())
    targets = dict(pooled="All three groups, descriptive only", **SPLITS)
    payload = {}
    matched = []
    tables = []
    for split, title in targets.items():
        group = {r["method"]: r for r in stats + pooled if r["split"] == split}
        records = [x for x in data if x["split"] == split or split == "pooled"]
        mainrow = group["adaptive"]
        ref = group["v7"]
        q = paired(records, "adaptive", "v7")
        n = len(records)
        payload[split] = dict(group=group, title=title, n=n)
        tables += [
            "",
            f"## {title} ({n} photographs)",
            "",
            "| Method | Correct | First choice | Bus recall | Van recall | Mean ms | P95 ms | CPU ms |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for k, label in NAMES.items():
            m = group[k]
            tables.append(
                f"| {label} | {m['hits']} | {m['accuracy']:.2%} | {m['bus_recall']:.1%} | {m['van_recall']:.1%} | {m['mean_ms']:.2f} | {m['p95_ms']:.2f} | {m['cpu_ms']:.2f} |"
            )
        tables += [
            "",
            f"Relative to V7, V8 adaptive corrected {q['corrected']} images and introduced {q['introduced']} errors (paired p = {q['p']:.3g}). Mean latency fell by {1 - mainrow['mean_ms'] / ref['mean_ms']:.1%}. The Wilson 95% accuracy interval for V8 adaptive is {mainrow['ci_low']:.1%} to {mainrow['ci_high']:.1%}.",
            "",
            f"V8 adaptive processed an average of {mainrow['tiles']:.2f} detailed windows, covering {mainrow['area']:.1%} of the proposed region after accounting for overlap. It processed zero, three and six windows on {mainrow['no_tiles']}, {mainrow['three']} and {mainrow['six']} images respectively. On the {n - mainrow['no_tiles']} images with fine processing, the mean union covered {mainrow['area_when_used']:.1%} of the proposed region.",
            "",
            f"V8 adaptive made {mainrow['single']} single-label decisions ({mainrow['single_hits']} correct), returned overlap {mainrow['overlap']} times and left {mainrow['unresolved']} unresolved. Geometry was checked on {mainrow['reviews']} images. The table includes every first choice, even for uncertain decisions.",
            "",
            "| Paired replay | Corrected | Introduced | Two-sided p |",
            "|---|---:|---:|",
        ]
        for mode in ("adaptive", "fast"):
            for other, label in [
                ("preview", "early exits kept, no fine windows"),
                ("static", "same window count, static order"),
            ]:
                row = paired(records, mode, mode + "_" + other)
                matched.append(dict(split=split, mode=mode, reference=other, **row))
                tables.append(
                    f"| {NAMES[mode]} vs. {label} | {row['corrected']} | {row['introduced']} | {row['p']:.3g} |"
                )
    write("controls", matched)
    intro = [
        "# V8 · Selective local refinement",
        "",
        "V8 first reads a small image, then uses a foreground estimate and nine low-resolution previews if needed. Only selected windows receive detailed processing. The 600 training photographs match the V7 classification training set. No evaluation image was used to fit the policy.",
        "",
        "**Read the fresh test separately.** The original test and previous validation sets were examined during earlier work. The final 100 images were reserved for this release. Each group has equal numbers of Bus and Van photographs. A pooled result describes these particular 500 images and does not serve as independent validation.",
        "",
        "The first-choice comparison is a forced binary task. A separate verdict permits two plausible labels or an unresolved result. The local descriptor measures directional texture and contrast. The windows have geometric names and no part-level human labels.",
    ]
    end = [
        "",
        "## How to interpret the controls",
        "",
        "The preview replay keeps the exact same early exits. For images routed to fine windows it substitutes the preview decision. The static replay spends the same number of windows per image and uses the same combination weights. It replaces only their order with the training prior, breaking ties in row-major order. Both are retrospective controls. Neither is a claim about an independently optimized alternative. The fixed-three comparison in the main tables uses a separately fitted combination head.",
        "",
        "Each image was measured once per method, in randomized order, on one logical Intel Xeon Platinum 8573C CPU after warm-up. Timings include feature extraction, any segmentation and geometric checks, and the decision. They exclude file I/O, image decoding, model initialization and visualization. CPU execution time is a resource proxy. No energy measurements were taken. The V7 timing here is from the same run.",
        "",
        "Paired p-values use two-sided exact McNemar tests without multiple-comparison correction. Near duplicates, contextual correlations and sampling biases can remain. See [method and reproduction](README.md), [per-group metrics](results/summary.csv), [window counts](results/zones.csv) and [paired controls](results/controls.csv).",
    ]
    Path("TEST_RESULTS.md").write_text("\n".join(intro + tables + end) + "\n")
    if Path("viewer.in").exists():
        payload["cases"] = data
        payload["names"] = NAMES
        Path("comparison.html").write_text(
            Path("viewer.in")
            .read_text()
            .replace("PAYLOAD", json.dumps(payload, separators=(",", ":")))
        )


if __name__ == "__main__":
    main()
