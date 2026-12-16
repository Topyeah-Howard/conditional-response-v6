"""Build tables from the recorded results. The discussion refers to the archived experiment."""

import csv
from pathlib import Path


def read(name):
    return list(
        csv.DictReader(Path("results/" + name + ".csv").read_text().splitlines())
    )


def photos(group):
    s = [
        "| Method | Hits | Accuracy | Bus recall | Van recall | Mean ms | P95 ms | CPU ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in read("summary"):
        if r["group"] != group:
            continue
        cells = (
            [
                r["method"].replace("_", " ").replace("v", "V", 1),
                r["correct"] + "/" + r["n"],
            ]
            + [f"{float(r[k]):.2%}" for k in ("accuracy", "bus", "van")]
            + [f"{float(r[k]):.2f}" for k in ("mean_ms", "p95_ms", "cpu_ms")]
        )
        s.append("| " + " | ".join(cells) + " |")
    return "\n".join(s)


def geometry():
    s = [
        "| Input | Method | Hits | Hit rate | At 0.05 | Median error | Median azimuth error |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in read("geometry_summary"):
        if r["group"] != "unseen":
            continue
        cells = [
            r["condition"],
            "V9" if r["method"] == "v9" else "V10 " + r["method"],
            r["hits"] + "/" + r["eligible"],
            f"{float(r['hit_rate']):.2%}",
            f"{float(r['strict']):.2%}",
            f"{float(r['median']):.4f}",
            f"{float(r['az_median']):.2f}°",
        ]
        s.append("| " + " | ".join(cells) + " |")
    return "\n".join(s)


if __name__ == "__main__":
    doc = Path("report.in").read_text().replace("[[geometry]]", geometry())
    for g in ["unseen", "replication", "previous", "economy"]:
        doc = doc.replace("[[" + g + "]]", photos(g))
    Path("TEST_RESULTS.md").write_text(doc)
