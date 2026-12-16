"""Independent, warm CPU executions, equal decoded RGB for every policy."""

import time, hashlib, sys
from data12 import *
from metrics import *
from attention import Attention
from foreground11 import foreground
from segment import Segmenter
from fit_geometry import targets
from joint import Joint


def cases():
    for r in TEST:
        im, m = pair(r)
        yield r["part"], r["id"], r["label"], im, m, None
    for r, full, b in samples("challenge"):
        yield (
            "texture",
            r["key"],
            r["seed"],
            textured(r, b),
            (b[1] > 0).astype("uint8"),
            full,
        )
    for i, (r, full, b) in enumerate(samples("test")):
        if i % 4:
            continue
        bg = cv2.resize(
            photo(TEST[i // 4 * 3]), (224, 224), interpolation=cv2.INTER_AREA
        )
        im = np.where((b[1] > 0)[:, :, None], b[0], bg)
        im = cv2.GaussianBlur(im, (5, 5), 1.0)
        ok, encoded = cv2.imencode(
            ".jpg", cv2.cvtColor(im, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80]
        )
        assert ok
        im = cv2.cvtColor(cv2.imdecode(encoded, 1), cv2.COLOR_BGR2RGB)
        yield (
            "photo_composite",
            r["key"],
            r["seed"],
            im,
            (b[1] > 0).astype("uint8"),
            full,
        )


def check_projection(j, im, m, full):
    if full is None:
        return 0, 0
    w, h = cv2.boundingRect((full[1] > 0).astype("uint8"))[2:]
    try:
        pred = j.infer(m, im)["candidates"][0]["mirrors"]
    except ValueError:
        pred = None
    hits = n = 0
    for s, (x, y, _, _, v) in enumerate(targets(full[1])):
        if v:
            n += 1
            hits += int(
                pred is not None
                and np.linalg.norm((np.array(pred[s]["xy"]) - [x, y]) / [w, h]) <= 0.10
            )
    return hits, n


def run():
    models = {k: Attention(k) for k in ("coarse", "uniform", "adaptive", "dense")}
    seg = Segmenter("vehicle400_0.npz")
    j = Joint()
    rng = np.random.default_rng(811)
    names = ["v11", *models]
    for _ in range(2):
        warm = photo(CAL[0])
        foreground(warm, seg)
        for net in models.values():
            net.reset()
            net(warm)
    rows = []
    for i, (group, key, unit, im, m, full) in enumerate(cases()):
        if i % 50 == 0:
            print(i, group, flush=True)
        for k in rng.permutation(names):
            if k != "v11":
                models[k].reset()
            t = time.perf_counter_ns()
            c = time.process_time_ns()
            out = foreground(im, seg)[0] if k == "v11" else models[k](im)
            cpu = (time.process_time_ns() - c) / 1e6
            ms = (time.perf_counter_ns() - t) / 1e6
            trace = (
                models[k].trace
                if k != "v11"
                else dict.fromkeys(models["adaptive"].trace, "")
            )
            hits, n = check_projection(j, im, out, full)
            rows.append(
                dict(
                    group=group,
                    key=key,
                    unit=unit,
                    method=k,
                    iou=iou(out, m),
                    bf=bf(out, m),
                    hits=hits,
                    n=n,
                    ms=ms,
                    cpu=cpu,
                    **trace,
                )
            )
        if full is not None:
            hits, n = check_projection(j, im, m, full)
            rows.append(
                dict(
                    group=group,
                    key=key,
                    unit=unit,
                    method="oracle",
                    iou=1,
                    bf=1,
                    hits=hits,
                    n=n,
                    ms="",
                    cpu="",
                    **dict.fromkeys(trace, ""),
                )
            )
        if i in [539, 971]:
            save("still", rows)
    save("still", rows)
    env = dict(
        cpu=next(
            s.split(":")[-1].strip()
            for s in Path("/proc/cpuinfo").read_text().splitlines()
            if s.startswith("model name")
        ),
        python=sys.version,
        numpy=np.__version__,
        opencv=cv2.__version__,
        sha256={
            f.name: hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted(Path().glob("*.npz"))
        },
    )
    Path("results/environment.json").write_text(json.dumps(env, indent=2))


if __name__ == "__main__":
    run()
