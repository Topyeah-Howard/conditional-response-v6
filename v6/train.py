from segment import *
from sklearn.neural_network import MLPClassifier
import time

GROUPS = {
    "vehicle100": (50, 0),
    "vehicle200": (100, 0),
    "vehicle400": (200, 0),
    "mixed400": (100, 25),
    "mixed800": (200, 50),
}
SEEDS = (0, 1, 2)


def image(r):
    im = cv2.imread("images/" + r["id"] + ".png")
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def truth(r, shape):
    m = cv2.imread("masks/" + r["id"] + ".png", 0)
    return cv2.resize(
        (m > 0).astype("uint8"),
        (shape[1], shape[0]),
        interpolation=cv2.INTER_NEAREST_EXACT,
    )


def iou(m, y):
    return np.count_nonzero(m & y) / max(1, np.count_nonzero(m | y))


def select(rows, group):
    nv, nn = GROUPS[group]
    return [
        i
        for i, r in enumerate(rows)
        if r["idx"] < (nv if r["label"] in ["Bus", "Van"] else nn)
    ]


def main():
    rows = json.loads(Path("manifest.json").read_text())
    tr = [r for r in rows if r["part"] == "train"]
    cal = [r for r in rows if r["part"] == "cal"]
    batch = []
    tm = []
    priors = []
    t = time.perf_counter()
    for i, r in enumerate(tr):
        x, g = features(image(r))
        m = truth(r, (D, D))
        # One deterministic ordering of candidate sample points per photo.
        order = np.random.default_rng(881 + i).permutation(D * D)[:768]
        batch.append((x[order], m.ravel()[order]))
        priors.append(m)
    calibration = [(*features(image(r)), truth(r, (S, S))) for r in cal]
    print("ready", len(batch), time.perf_counter() - t, flush=True)
    prior = np.mean(priors, axis=0).astype("float32")
    thresholds = np.round(np.arange(0.25, 0.751, 0.025), 3)

    def calibrate(maps):
        scores = [
            np.mean([iou(component(p, s), z[-1]) for p, z in zip(maps, calibration)])
            for s in thresholds
        ]
        return thresholds[np.argmax(scores)], max(scores)

    p = cv2.resize(prior, (S, S))
    tau, score = calibrate([p] * len(calibration))
    np.savez_compressed(
        "position.npz", mask=component(p, tau), threshold=tau, cal_iou=score
    )
    for seed in SEEDS:
        for group in GROUPS:
            t = time.perf_counter()
            ids = select(tr, group)
            n = 76800 // len(ids)
            X = np.vstack([batch[i][0][:n] for i in ids])
            Y = np.hstack([batch[i][1][:n] for i in ids])
            assert len(Y) == 76800
            mu = X.mean(0, dtype=np.float64).astype("float32")
            inv = 1 / np.maximum(0.0001, X.std(0, dtype=np.float64).astype("float32"))
            X = np.clip((X - mu) * inv, -6, 6)
            net = MLPClassifier(
                (64, 32),
                batch_size=512,
                max_iter=10,
                learning_rate_init=0.002,
                random_state=seed,
                n_iter_no_change=12,
                tol=0,
            )
            net.fit(X, Y)
            pars = dict(mu=mu, inv=inv)
            for i, (w, b) in enumerate(zip(net.coefs_, net.intercepts_)):
                pars["w" + str(i)] = w
                pars["b" + str(i)] = b
            pred = [guide(forward(x, pars), g) for x, g, y in calibration]
            tau, score = calibrate(pred)
            np.savez_compressed(
                f"{group}_{seed}.npz", **pars, threshold=tau, cal_iou=score
            )
            tm.append(
                dict(
                    group=group,
                    seed=seed,
                    images=len(ids),
                    threshold=tau,
                    cal_iou=score,
                    seconds=time.perf_counter() - t,
                )
            )
            print(tm[-1], flush=True)
            Path("training.json").write_text(json.dumps(tm, indent=2))


if __name__ == "__main__":
    main()
