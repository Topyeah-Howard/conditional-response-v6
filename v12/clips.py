"""Controlled changes applied to stills. Never present these as recorded video."""

from data12 import *
from attention import Attention, expand
from metrics import *
import time


def clips():
    for i, (r, _, b) in enumerate(samples("challenge")):
        if i % 36 != 0:
            continue
        n = i // 36
        a = textured(r, b)
        t = (b[1] > 0).astype("uint8")
        photo0, m0 = pair(TEST[13 * n])
        photo1, m1 = pair(TEST[300 + 19 * n])
        small = lambda im: cv2.resize(im, (224, 224), interpolation=cv2.INTER_AREA)
        mask = lambda m: cv2.resize(
            m, (224, 224), interpolation=cv2.INTER_NEAREST_EXACT
        )
        yield "render", n, frames(a, t, small(photo1), mask(m1), n)
        yield (
            "photo",
            n,
            frames(small(photo0), mask(m0), small(photo1), mask(m1), n + 100),
        )


def frames(a, t, other, other_mask, seed):
    rng = np.random.default_rng(seed)
    yield "start", a, t
    for _ in range(4):
        yield "hold", a, t
    for k in range(2):
        noisy = np.clip(a.astype(float) + rng.normal(0, 0.75, a.shape), 0, 255).astype(
            "uint8"
        )
        yield "noise", noisy, t
    for k in [0, 1, 2]:
        c = a.copy()
        m = t.copy()
        sl = np.s_[52:155, 30 + k * 46 : 69 + k * 46]
        c[sl] = [81, 134, 65]
        m[sl] = 0
        yield "occluder", c, m
    yield "return", a, t
    for k in [4, 10, 19]:
        mat = np.float32([[1, 0, k], [0, 1, 0]])
        yield (
            "pan",
            cv2.warpAffine(a, mat, (224, 224), borderMode=cv2.BORDER_REPLICATE),
            cv2.warpAffine(t, mat, (224, 224), borderMode=cv2.BORDER_REPLICATE),
        )
    yield "cut", other, other_mask
    yield "new_hold", other, other_mask


def run():
    models = {
        k: Attention("adaptive" if k == "fresh" else k)
        for k in ["fresh", "adaptive", "uniform", "dense"]
    }
    rng = np.random.default_rng(712)
    rows = []
    for net in models.values():
        net(photo(CAL[0]))
    for source, key, seq in clips():
        for net in models.values():
            net.reset()
        print(source, key, flush=True)
        for t, (event, im, m) in enumerate(seq):
            for mode in rng.permutation(list(models)):
                net = models[mode]
                if mode == "fresh":
                    net.reset()
                start = time.perf_counter_ns()
                c = time.process_time_ns()
                y = net(im)
                cpu = (time.process_time_ns() - c) * 1e-6
                ms = (time.perf_counter_ns() - start) * 1e-6
                use = expand(net.maps["selected"])
                edge = m - cv2.erode(m, np.ones((3, 3), "uint8"))
                rows.append(
                    dict(
                        source=source,
                        key=key,
                        t=t,
                        event=event,
                        mode=mode,
                        iou=iou(y, m),
                        bf=bf(y, m),
                        ms=ms,
                        cpu=cpu,
                        boundary_coverage=(edge & use).sum() / max(1, edge.sum()),
                        **net.trace,
                    )
                )
    save("clips", rows)


if __name__ == "__main__":
    run()
