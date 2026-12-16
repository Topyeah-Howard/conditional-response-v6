"""Create the English report from the frozen benchmark tables."""

from pathlib import Path
import csv


def table(group):
    rows = list(csv.DictReader(Path("results/summary.csv").read_text().splitlines()))
    lines = [
        "| Method | Hits | Accuracy | Bus recall | Van recall | Mean ms | P95 ms | CPU ms | Windows |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        if r["cohort"] != group:
            continue
        nums = (
            [r["method"].replace("v", "V", 1).replace("_", " "), r["correct"]]
            + [f"{float(r[k]):.1%}" for k in ["accuracy", "bus", "van"]]
            + [f"{float(r[k]):.2f}" for k in ["mean_ms", "p95_ms", "cpu_ms", "windows"]]
        )
        lines.append("| " + " | ".join(nums) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    Path("TEST_RESULTS.md").write_text(
        Path("report.in")
        .read_text()
        .replace("[[NEW]]", table("replication"))
        .replace("[[OLD]]", table("previous"))
    )
