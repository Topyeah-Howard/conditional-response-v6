"""Run from a sibling of benchmark/ and v6/ with restored data. One process per model."""

import os, sys, json, csv
from pathlib import Path

root = Path(__file__).resolve().parent
repo = root.parent
benchdir = repo / "benchmark"
sys.path[:0] = [str(benchdir), str(repo / "v6")]
import bench
from bench import Image, np, clock, elapsed, peak, resident


def local(name):
    from segment import Segmenter
    from vehicle import outline, detailed, features
    from drawing import Index, scores

    path = repo / "v6"
    weights = name.removesuffix("_matched") + "_0.npz"
    net = Segmenter(weights)
    head_path = (
        root / (name + ".npz") if name.endswith("_matched") else path / "transfer.npz"
    )
    head = Index(head_path)

    def run(pic):
        mask = net(np.asarray(pic))
        try:
            x = detailed(features(mask)[0], outline(mask))
            v = scores(head, x)[1]
            return ("van" if v > 0.5 else "bus",)
        except ValueError:
            return ("",)

    return run, (path / weights).stat().st_size + head_path.stat().st_size


def main(name):
    os.chdir(benchdir)
    rows = [
        r for r in json.loads(Path("manifest.json").read_text()) if r["split"] == "test"
    ]
    check = [
        (r["id"], r["label"].lower())
        for r in json.loads((repo / "v6/manifest.json").read_text())
        if r["part"] == "vehicle"
    ]
    assert (
        check == [(r["id"], r["label"]) for r in rows]
        and len(set(x[0] for x in check)) == len(rows) == 300
    )
    start = clock()
    if name == "SigLIP2":
        from sig2 import load

        infer, size = load(root / "SigLIP2")
    elif name.removesuffix("_matched") in ("vehicle400", "mixed800"):
        infer, size = local(name)
    else:
        infer, size = bench.vision(name)
    init_ms = elapsed(start)[0]
    warm = Image.open("frozen/example.png").convert("RGB")
    start = clock()
    infer(warm)
    first = elapsed(start)[0]
    for _ in range(3):
        infer(warm)
    data = root / "data"
    data.mkdir(exist_ok=True)
    with (data / (name + ".csv")).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "label", "pred", "ms", "cpu_ms"])
        for i, r in enumerate(rows, 1):
            with Image.open("rgb/" + r["id"] + ".png") as p:
                pic = p.convert("RGB")
            t = clock()
            pred = infer(pic)[0]
            wall, cpu = elapsed(t)
            w.writerow([r["id"], r["label"], pred, wall, cpu])
            if i % 25 == 0:
                print(name, i, wall, flush=True)
                f.flush()
    meta = dict(
        model=name,
        weight_bytes=size,
        peak_MiB=peak(),
        resident_MiB=resident(),
        init_ms=init_ms,
        first_ms=first,
        core=list(os.sched_getaffinity(0)),
    )
    (data / (name + ".json")).write_text(json.dumps(meta, indent=2))
    print(meta)


if __name__ == "__main__":
    main(sys.argv[1])
