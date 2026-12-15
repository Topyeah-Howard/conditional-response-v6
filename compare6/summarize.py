"""Recompute all statistics from the recorded 300 image-level pairs without a network."""

from pathlib import Path
import csv, json
from scipy.stats import binomtest
import numpy as np

root = Path(__file__).resolve().parent
names = {
    "vehicle400": "V6 vehicle",
    "mixed800": "V6 mixed (default)",
    "B32": "CLIP ViT-B/32",
    "SigLIP": "SigLIP B/16",
    "SigLIP2": "SigLIP 2 B/16",
    "L14": "CLIP ViT-L/14",
    "vehicle400_matched": "V6 vehicle, refitted",
    "mixed800_matched": "V6 mixed, refitted",
}
metrics = {}
pred = {}
samples = None
for key, name in names.items():
    meta = json.loads((root / "data" / (key + ".json")).read_text())
    with open(root / "data" / (key + ".csv")) as f:
        rows = list(csv.DictReader(f))
    if samples is None:
        samples = [(r["id"], r["label"]) for r in rows]
    assert [(r["id"], r["label"]) for r in rows] == samples
    assert len(rows) == len(set(x[0] for x in samples)) == 300
    assert all(sum(r["label"] == c for r in rows) == 150 for c in ("bus", "van"))
    assert all(r["pred"] in ("bus", "van", "") for r in rows)
    pred[key] = ok = np.array([r["label"] == r["pred"] for r in rows])
    ms = np.array([float(r["ms"]) for r in rows])
    cpu = np.array([float(r["cpu_ms"]) for r in rows])
    assert np.all(ms > 0) and np.all(cpu > 0)
    hits = int(ok.sum())
    a, b = binomtest(hits, len(rows)).proportion_ci(method="wilson")
    ref = pred["vehicle400"]
    wins = int((ok & ~ref).sum())
    losses = int((~ok & ref).sum())
    p = binomtest(wins, wins + losses).pvalue if wins + losses else 1
    metrics[key] = dict(
        name=name,
        n=len(rows),
        hits=hits,
        accuracy_pct=ok.mean() * 100,
        low95=100 * a,
        high95=100 * b,
        bus_hits=sum(r["label"] == r["pred"] == "bus" for r in rows),
        van_hits=sum(r["label"] == r["pred"] == "van" for r in rows),
        abstain=sum(not r["pred"] for r in rows),
        mean_ms=ms.mean(),
        p50_ms=np.median(ms),
        p95_ms=np.percentile(ms, 95),
        fps=1000 / ms.mean(),
        correct_per_s=hits * 1000 / ms.sum(),
        cpu_ms=cpu.mean(),
        cpu_s=cpu.sum() / 1000,
        peak_MiB=meta["peak_MiB"],
        weight_MiB=meta["weight_bytes"] / 2**20,
        only_model=wins,
        only_v6=losses,
        paired_p=p,
    )
    print(key, hits, round(ms.mean(), 2), round(cpu.mean(), 2), wins, losses, p)

with open(root / "summary.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=["key"] + list(metrics["vehicle400"]))
    w.writeheader()
    for k, r in metrics.items():
        w.writerow({"key": k, **r})

v = metrics["vehicle400"]
mix = metrics["mixed800"]
l = metrics["L14"]
base = metrics["B32"]


def table(keys):
    lines = [
        "| Model | Correct | Accuracy | 95% CI | Bus recall | Van recall | Mean ms | P95 ms | Images/s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k in keys:
        z = metrics[k]
        lines.append(
            f"| {z['name']} | {z['hits']} | {z['accuracy_pct']:.2f}% | {z['low95']:.1f}–{z['high95']:.1f}% | {z['bus_hits'] / 1.5:.1f}% | {z['van_hits'] / 1.5:.1f}% | {z['mean_ms']:.2f} | {z['p95_ms']:.2f} | {z['fps']:.2f} |"
        )
    return "\n".join(lines)


cost = [
    "| Model | CPU ms/image | CPU s for 300 | Peak MiB | Weights MiB | Latency vs. V6 vehicle |",
    "|---|---:|---:|---:|---:|---:|",
]
paired = [
    "| Model vs. V6 vehicle | Only model correct | Only V6 vehicle correct | Gap in points | Two-sided p |",
    "|---|---:|---:|---:|---:|",
]
for k, z in metrics.items():
    cost.append(
        f"| {z['name']} | {z['cpu_ms']:.2f} | {z['cpu_s']:.2f} | {z['peak_MiB']:.1f} | {z['weight_MiB']:.3f} | {z['mean_ms'] / v['mean_ms']:.2f}× |"
    )
    if k != "vehicle400":
        paired.append(
            f"| {z['name']} | {z['only_model']} | {z['only_v6']} | {z['accuracy_pct'] - v['accuracy_pct']:+.2f} | {z['paired_p']:.3g} |"
        )
retrained = []
for k in ["vehicle400", "mixed800"]:
    new = pred[k + "_matched"]
    old = pred[k]
    better = int((new & ~old).sum())
    worse = int((old & ~new).sum())
    prob = binomtest(better, better + worse).pvalue if better + worse else 1
    retrained.append(
        f"Refitting {names[k]} corrected {better} predictions and introduced {worse} errors (paired p = {prob:.3f})."
    )
doc = f"""# V6 vehicle recognition on real photographs

The vehicle model classified **{v["hits"]} of 300 images correctly** in {v["mean_ms"]:.2f} ms per image. It processed {base["mean_ms"] / v["mean_ms"]:.1f} times as many images per second as CLIP ViT-B/32 and used {100 * (1 - v["cpu_ms"] / base["cpu_ms"]):.1f}% less CPU time, but made {base["hits"] - v["hits"]} more errors. The vehicle model missed {150 - v["van_hits"]} of 150 vans. CLIP ViT-L/14 classified {l["hits"]} images correctly.

## Recognition accuracy and speed

{table(list(names)[:6])}

Both V6 pipelines use a seed 0 foreground model and the same frozen classifier trained on U²-NetP masks. The classifier uses the outer contour and local features. Timing includes segmentation and classification. This experiment omits 3D reconstruction. See the [segmentation study](../v6/README.md) for mask quality and mask-only timing.

## Resource use

{chr(10).join(cost)}

- The mean and 95th percentile measure elapsed wall time per image. Throughput is the reciprocal of mean latency. Timing starts with decoded RGB and includes model-specific preprocessing and the final decision. Downloads, file reads, decoding, initialization, compilation, warm-up and text encoding are outside the timed region.
- CPU time measures time spent executing the process. Peak resident memory includes the Python interpreter, libraries, model loading and warm-up. File sizes include compressed V6 weights or both ONNX encoders. We did not measure energy, GPU cost or pretraining compute.
- The three dense layers on the 48 × 48 grid perform 16,293,888 multiply-accumulates per image. This count excludes color features, path costs, filtering, contour extraction and tree traversal. Use measured CPU time to compare complete pipelines.

## Does matching the training masks help?

We held each segmentation model fixed and generated masks for the same 200 training photos, 100 per class. Each classifier used 180 extra trees, maximum depth 12 and seed 420. The test images were excluded from fitting. These two diagnostic runs leave the released classifier unchanged.

{table(list(names)[6:])}

The net changes were {metrics["vehicle400_matched"]["hits"] - v["hits"]:+d} correct predictions for the vehicle model and {metrics["mixed800_matched"]["hits"] - mix["hits"]:+d} for the mixed model. {" ".join(retrained)} Neither paired test establishes an improvement at the 5% level.

## Paired errors on identical images

{chr(10).join(paired)}

Every row here uses the original V6 vehicle model as the reference. The gap is the row model's accuracy minus the reference accuracy in percentage points. Two-sided exact McNemar tests use discordant pairs without correction for multiple comparisons. Accuracy intervals use the Wilson method. Earlier experiments examined these images repeatedly, so independent external validation is still needed.

## Scope and protocol

- The [Open Images V5](https://storage.googleapis.com/openimages/web/download_v5.html) subset contains 150 Bus and 150 Van test images with segmentation annotations and a target bounding box covering at least 20% of the frame. The longer image dimension is at most 512 pixels. All methods retain the background and receive no ground-truth mask, label or camera metadata. Labels describe vehicle categories. These results cannot establish service use, open-world accuracy or performance on distant objects.
- [CLIP B/32](https://huggingface.co/Xenova/clip-vit-base-patch32), [CLIP L/14](https://huggingface.co/Xenova/clip-vit-large-patch14), [SigLIP B/16](https://huggingface.co/Xenova/siglip-base-patch16-224) and [SigLIP 2 B/16](https://huggingface.co/onnx-community/siglip2-base-patch16-224-ONNX) use quantized ONNX encoders with 224-pixel inputs. We selected the higher cosine similarity for the fixed prompts “a photo of a bus.” and “a photo of a van.” Pretraining overlap is unknown. No commercial cloud inference services were tested.
- Linux, Python 3.12, Intel Xeon Platinum 8573C. Each model ran in a separate process pinned to one logical CPU, with batch size one, four warm-up calls and one timed call per image. Up to two processes ran on separate cores. Scheduling and contention can affect the results. We did not estimate variation across repeated timing runs.
- [Per-image records](data/), [summary CSV](summary.csv) and [reproduction instructions](README.md) are included. Run `python summarize.py` from this directory to regenerate the report offline.
"""
(root / "V6_COMPARISON.md").write_text(doc)
