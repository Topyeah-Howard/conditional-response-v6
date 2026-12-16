"""Truth is used only here. The estimator has no access to the scene generator."""

from time import perf_counter
from pathlib import Path
import csv, sys, platform, json
import cv2, numpy as np
from spatial import infer, predict, integrate
from simulate import sequence, T, FUTURE, H, W


def save(name, rows):
    Path("results").mkdir(exist_ok=True)
    with open("results/" + name + ".csv", "w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def inputs(seed, case):
    mode = case if case in ("rotate", "roll", "moving", "blank") else "mixed"
    model, obs, motion = sequence(seed, mode)
    rgb = [a[0] for a in obs[:-1]]
    times = T.copy()
    if case == "clock_small":
        motion[:, 0] += 0.010
    if case == "clock_shift":
        motion[:, 0] += 0.080
    if case == "equal_times":
        times = np.linspace(0, T[-1], len(T))
    if case == "speed_x2":
        motion[:, 1:4] *= 2
    if case == "no_motion":
        motion = None
    if case == "no_time":
        times = None
    if case == "no_rotation_channel":
        motion[:, 4:] = 0
    if case == "sensor_noise":
        rng = np.random.default_rng(seed * 99)
        motion[:, 1:] += rng.normal(0, [0.015] * 3 + [0.006] * 3, (len(motion), 6))
        rgb = [
            np.clip(im.astype("f") + rng.normal(0, 3, im.shape), 0, 255).astype("uint8")
            for im in rgb
        ]
    return rgb, times, motion, model, obs


def labels(points, gt):
    x, y = np.rint(points).astype(int).T
    return gt[y.clip(0, H - 1), x.clip(0, W - 1)]


def score(seed, case):
    rgb, t, m, model, obs = inputs(seed, case)
    init = cv2.goodFeaturesToTrack(
        cv2.cvtColor(rgb[0], cv2.COLOR_RGB2GRAY), 600, 0.012, 7, blockSize=5
    )
    start = perf_counter()
    s = infer(rgb, t, m)
    elapsed = (perf_counter() - start) * 1000
    row = dict(
        case=case,
        seed=seed,
        status=s["status"],
        ms=elapsed,
        initial=0 if init is None else len(init),
        tracked=s.get("tracked", 0),
        accepted=s.get("accepted", 0),
        grouped=0,
        domains=0,
        planes=len(model[1]),
        focal_error=None,
        depth_error=None,
        order=None,
        pair_f1=None,
        bound_coverage=None,
        visible_forecasts=0,
        forecast_px=None,
        copy_px=None,
        linear_px=None,
        single_depth_px=None,
        static_accepted=None,
        moving_accepted=None,
    )
    if not s.get("accepted"):
        return row
    K, planes = model
    xy = s["reference"]
    label = labels(xy, obs[0][1])
    q = np.column_stack((xy, np.ones(len(xy))))
    normal = np.array([a[2] for a in planes])[label]
    z = 1 / np.sum((q @ np.linalg.inv(K).T) * normal, axis=1)
    good = s["valid"]
    domain = s["domain"]
    row["grouped"] = int((domain >= 0).sum())
    row["domains"] = len(np.unique(domain[domain >= 0]))
    i, j = np.triu_indices(len(xy), 1)
    cross = (label[i] != label[j]) & good[i] & good[j]
    a, b = i[cross], j[cross]
    if len(a):
        row["order"] = np.mean((s["beta"][a] - s["beta"][b]) * (z[a] - z[b]) < 0)
    same = label[i] == label[j]
    paired = (domain[i] == domain[j]) & (domain[i] >= 0)
    row["pair_f1"] = 2 * (same & paired).sum() / max(1, same.sum() + paired.sum())
    if s["depth"] is not None:
        row["depth_error"] = np.median(np.abs(s["depth"][good] / z[good] - 1))
        row["focal_error"] = abs(s["focal_px"] / K[0, 0] - 1)
    beta = K[0, 0] / z
    row["bound_coverage"] = np.mean(((beta >= s["lo"]) & (beta <= s["hi"]))[good])
    future_pose = integrate(np.r_[t, FUTURE], m)
    pred = predict(s, future_pose)[:, -1]
    flat = predict(dict(s, beta=np.full(len(q), np.nanmedian(s["beta"]))), future_pose)[
        :, -1
    ]
    weights = (t - t.mean()) * (FUTURE - t.mean()) / np.sum(
        (t - t.mean()) ** 2
    ) + 1.0 / len(t)
    linear = np.einsum("t,nti->ni", weights, s["tracks"])
    uv = np.einsum("nij,nj->ni", obs[-1][2][label], q)
    uv = uv[:, :2] / uv[:, 2:]
    visible = (
        good
        & (uv >= 0).all(1)
        & (uv < [W - 1, H - 1]).all(1)
        & (labels(uv, obs[-1][1]) == label)
    )
    row["visible_forecasts"] = int(visible.sum())
    if visible.any():
        row["single_depth_px"] = np.median(
            np.linalg.norm(flat[visible] - uv[visible], axis=1)
        )
        row["linear_px"] = np.median(
            np.linalg.norm(linear[visible] - uv[visible], axis=1)
        )
        row["forecast_px"] = np.median(
            np.linalg.norm(pred[visible] - uv[visible], axis=1)
        )
        row["copy_px"] = np.median(np.linalg.norm(xy[visible] - uv[visible], axis=1))
    if case == "moving":
        for key, flag in [
            ("moving_accepted", label == 1),
            ("static_accepted", label != 1),
        ]:
            if flag.any():
                row[key] = good[flag].mean()
    return row


CASES = [
    "mixed",
    "roll",
    "sensor_noise",
    "moving",
    "clock_small",
    "clock_shift",
    "equal_times",
    "no_rotation_channel",
    "speed_x2",
    "rotate",
    "blank",
    "no_motion",
    "no_time",
]


def run(seeds):
    score(151, "mixed")
    rows = []
    summary = []
    for case in CASES:
        d = [score(seed, case) for seed in seeds]
        rows.extend(d)
        item = dict(
            case=case,
            scenes=len(d),
            solved=sum(r["accepted"] > 0 for r in d),
            correct_count=sum(r["domains"] == r["planes"] for r in d),
        )
        for key in list(d[0])[3:]:
            vals = [r[key] for r in d if r[key] is not None]
            item[key] = float(np.mean(vals)) if vals else None
        for key in ["accepted", "grouped", "visible_forecasts"]:
            base = sum(r["initial"] for r in d)
            item[key + "_fraction"] = sum(r[key] for r in d) / base if base else None
        summary.append(item)
        print(
            case,
            item["solved"],
            *(
                round(item[k], 4) if item[k] is not None else "-"
                for k in [
                    "accepted_fraction",
                    "depth_error",
                    "order",
                    "pair_f1",
                    "forecast_px",
                    "ms",
                ]
            ),
            flush=True,
        )
    save("scenes", rows)
    save("summary", summary)
    Path("results/environment.json").write_text(
        json.dumps(
            dict(
                python=sys.version,
                platform=platform.platform(),
                numpy=np.__version__,
                opencv=cv2.__version__,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    run(range(13001, 13025))
