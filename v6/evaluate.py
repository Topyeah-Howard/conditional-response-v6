"""Fixed test protocol. Share per-image features only for non-timing repetitions."""

from train import *
from vehicle import outline, detailed, features as descriptors
from drawing import Index, scores
import csv, sys
from collections import Counter


def classify(head, m):
    try:
        x = detailed(descriptors(m)[0], outline(m))
        return "Van" if scores(head, x)[1] > 0.5 else "Bus"
    except ValueError:
        return ""


def boundary(a, b):
    k = np.ones((3, 3), np.uint8)
    x = a - cv2.erode(a, k)
    y = b - cv2.erode(b, k)
    dist = max(1, int(np.ceil(0.01 * min(a.shape))))
    p = (x & cv2.dilate(y, k, iterations=dist)).sum() / max(1, x.sum())
    r = (y & cv2.dilate(x, k, iterations=dist)).sum() / max(1, y.sum())
    return 2 * p * r / max(1e-8, p + r)


def record(r, gt, m, group, seed, head, ms="", cpu=""):
    label = ""
    after = ""
    if r["part"] == "vehicle" and seed == 0:
        t = time.perf_counter()
        label = classify(head, m)
        after = 1000 * (time.perf_counter() - t)
    return dict(
        id=r["id"],
        part=r["part"],
        label=r["label"],
        model=group,
        seed=seed,
        iou=iou(m, gt),
        bf=boundary(m, gt),
        segment_ms=ms,
        cpu_ms=cpu,
        head_ms=after,
        pred=label,
    )


def bench(reference=False):
    head = Index("transfer.npz")
    models = {(g, s): Segmenter(f"{g}_{s}.npz") for g in GROUPS for s in SEEDS}
    fixed = np.load("position.npz")["mask"]
    rows = [
        r for r in json.load(open("manifest.json")) if r["part"] not in ("cal", "train")
    ]
    for _ in range(4):
        a = image(rows[0])
        classify(head, models["mixed800", 0](a))
    cost = (
        {r["id"]: r for r in csv.DictReader(open("reference_cost.csv"))}
        if reference
        else {}
    )
    rng = np.random.default_rng(3)
    with open("reference.csv" if reference else "runs.csv", "w", newline="") as f:
        writer = None
        for j, r in enumerate(rows):
            rgb = image(r)
            gt = truth(r, rgb.shape)
            out = []
            if reference:
                m = cv2.imread("reference/" + r["id"] + ".png", 0)
                c = cost[r["id"]]
                out.append(record(r, gt, m, "U2NetP", 0, head, c["ms"], c["cpu_ms"]))
            else:
                out.append(
                    record(
                        r,
                        gt,
                        cv2.resize(
                            fixed,
                            (rgb.shape[1], rgb.shape[0]),
                            interpolation=cv2.INTER_NEAREST,
                        ),
                        "position",
                        0,
                        head,
                    )
                )
                # One end-to-end execution per photo on the mixed800 seed 0 model.
                t = time.perf_counter_ns()
                c = time.process_time_ns()
                x, g = features(rgb)
                model = models["mixed800", 0]
                p = guide(forward(x, model.p), g)
                m = cv2.resize(
                    component(p, model.threshold),
                    (rgb.shape[1], rgb.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )
                ms = (time.perf_counter_ns() - t) / 1e6
                cpu = (time.process_time_ns() - c) / 1e6
                out.append(record(r, gt, m, "mixed800", 0, head, ms, cpu))
                for group, s in models:
                    if group == "mixed800" and s == 0:
                        continue
                    model = models[group, s]
                    p = guide(forward(x, model.p), g)
                    m = cv2.resize(
                        component(p, model.threshold),
                        (rgb.shape[1], rgb.shape[0]),
                        interpolation=cv2.INTER_NEAREST,
                    )
                    out.append(record(r, gt, m, group, s, head))
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=out[0].keys())
                writer.writeheader()
            writer.writerows(out)
            if j % 50 == 0:
                print(j, flush=True)
                f.flush()


if __name__ == "__main__":
    bench("--ref" in sys.argv)
