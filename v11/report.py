"""Create standalone English tables from the archived measurements."""

from pathlib import Path
from results11 import read


def pct(x):
    return f"{float(x):.2%}"


def fmt(x):
    return f"{float(x):.2f}"


def md(cols, rows):
    f = lambda a: "| " + " | ".join(map(str, a)) + " |"
    return "\n".join(
        [f(cols), f(["---"] + ["---:"] * (len(cols) - 1))] + [f(r) for r in rows]
    )


def build():
    text = Path("report.in").read_text()

    def replace(k, val):
        nonlocal text
        text = text.replace("[[" + k + "]]", val)

    r = read("legacy_audit")
    replace(
        "legacy",
        md(
            [
                "Model",
                "Eligible",
                "Changed input",
                "Old hits",
                "Removed completely",
                "Corrected rate",
            ],
            [
                [
                    x["version"],
                    x["eligible"],
                    x["affected"],
                    x["legacy_hits"],
                    x["clean_hits"],
                    pct(int(x["clean_hits"]) / int(x["eligible"])),
                ]
                for x in r
            ],
        ),
    )
    for g in ["new11", "unseen"]:
        rs = [x for x in read("summary") if x["group"] == g]
        replace(
            g,
            md(
                [
                    "Method",
                    "Hits",
                    "Accuracy",
                    "Bus recall",
                    "Van recall",
                    "Mean ms",
                    "P95 ms",
                    "CPU ms",
                ],
                [
                    [
                        x["method"].replace("_", " "),
                        x["correct"] + "/" + x["n"],
                        *[pct(x[k]) for k in ["accuracy", "bus", "van"]],
                        *[fmt(x[k]) for k in ["mean_ms", "p95_ms", "cpu_ms"]],
                    ]
                    for x in rs
                ],
            ),
        )
    replace(
        "pairs",
        md(
            ["Reference", "Candidate", "Corrected", "Regressed", "Change", "Paired p"],
            [
                [
                    x["baseline"].replace("_", " "),
                    x["challenger"].replace("_", " "),
                    x["corrected"],
                    x["regressed"],
                    pct(x["delta"]),
                    f"{float(x['p']):.4f}",
                ]
                for x in read("pairs")
                if x["group"] == "new11"
            ],
        ),
    )
    replace(
        "routing",
        md(
            [
                "Cohort",
                "Eligible",
                "Upgraded",
                "Different selections",
                "Adaptive hits",
                "Margin-only hits",
                "All eligible",
                "None",
            ],
            [
                [
                    "New" if x["group"] == "new11" else "Previous",
                    *[
                        x[k]
                        for k in (
                            "eligible",
                            "upgrades",
                            "changed",
                            "adaptive_correct",
                            "margin_only_correct",
                            "always_correct",
                            "never_correct",
                        )
                    ],
                ]
                for x in read("routing")
            ],
        ),
    )
    replace(
        "geometry",
        md(
            [
                "Input",
                "Method",
                "Hits",
                "Rate",
                "At 0.05",
                "Size MAE",
                "Visibility",
                "Median azimuth error",
            ],
            [
                [
                    x["condition"],
                    x["method"],
                    x["hits"] + "/" + x["eligible"],
                    pct(x["rate"]),
                    pct(x["strict"]),
                    pct(x["size_mae"]) if x["size_mae"] else "—",
                    pct(x["visibility"]),
                    fmt(x["azimuth_median"]) + "°",
                ]
                for x in read("geometry_summary")
            ],
        ),
    )
    replace(
        "bounds",
        md(
            [
                "Input",
                "Reference",
                "Candidate",
                "Change",
                "95% interval",
                "Bodies better",
                "Bodies worse",
            ],
            [
                [
                    x["condition"],
                    x["baseline"],
                    x["challenger"],
                    pct(x["delta"]),
                    pct(x["low"]) + " to " + pct(x["high"]),
                    x["bodies_better"],
                    x["bodies_worse"],
                ]
                for x in read("geometry_pairs")
                if x["baseline"] in ("V10", "cues", "misaligned")
                or (x["baseline"] == "outline" and x["challenger"] == "relations")
            ],
        ),
    )
    replace(
        "rgb",
        md(
            ["Input", "Method", "Hits", "Rate", "Mean mask IoU"],
            [
                [
                    r["condition"],
                    r["method"],
                    r["hits"] + "/" + r["eligible"],
                    pct(r["rate"]),
                    fmt(r["mean_mask_iou"]),
                ]
                for r in read("rgb_summary")
            ],
        ),
    )
    replace(
        "challenge",
        md(
            ["Background", "Method", "Hits", "Rate", "Mean mask IoU"],
            [
                [
                    r["scene"].replace("_", " "),
                    r["method"],
                    r["hits"] + "/" + r["n"],
                    pct(r["rate"]),
                    f"{float(r['iou']):.4f}",
                ]
                for r in read("deployment_summary")
            ],
        ),
    )
    assert "[[" not in text
    Path("TEST_RESULTS.md").write_text(text)


if __name__ == "__main__":
    build()
