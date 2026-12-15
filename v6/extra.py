"""Exploratory control. Add cross-category supervision without reducing points for each vehicle."""

from train import *
import csv


def run():
    allrows = json.loads(Path("manifest.json").read_text())
    tr = [r for r in allrows if r["part"] == "train"]
    cal = [r for r in allrows if r["part"] == "cal"]
    batch = []
    for i, r in enumerate(tr):
        x, g = features(image(r))
        m = truth(r, (D, D))
        order = np.random.default_rng(881 + i).permutation(D * D)[:192]
        batch.append((x[order], m.ravel()[order]))
    calibration = [(*features(image(r)), truth(r, (S, S))) for r in cal]
    a = np.vstack([z[0] for z in batch])
    y = np.hstack([z[1] for z in batch])
    mu = a.mean(0, dtype=np.float64).astype("float32")
    inv = 1 / np.maximum(0.0001, a.std(0, dtype=np.float64).astype("float32"))
    x = np.clip((a - mu) * inv, -6, 6)
    models = []
    for seed in SEEDS:
        net = MLPClassifier(
            (64, 32),
            batch_size=512,
            max_iter=10,
            learning_rate_init=0.002,
            random_state=seed,
            n_iter_no_change=12,
            tol=0,
        ).fit(x, y)
        pars = dict(mu=mu, inv=inv)
        for i, (w, b) in enumerate(zip(net.coefs_, net.intercepts_)):
            pars["w" + str(i)] = w
            pars["b" + str(i)] = b
        pred = [guide(forward(v, pars), g) for v, g, z in calibration]
        thresholds = np.round(np.arange(0.25, 0.751, 0.025), 3)
        scores = [
            np.mean([iou(component(p, s), z[-1]) for p, z in zip(pred, calibration)])
            for s in thresholds
        ]
        tau = thresholds[np.argmax(scores)]
        np.savez_compressed(
            f"extended_{seed}.npz", **pars, threshold=tau, cal_iou=max(scores)
        )
        models.append((tau, pars))
        print(seed, tau, max(scores), flush=True)
    with open("extended.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "part", "seed", "iou"])
        for r in allrows:
            if r["part"] not in ["vehicle", "diverse", "unseen"]:
                continue
            im = image(r)
            gt = truth(r, im.shape)
            x, g = features(im)
            for s, (tau, pars) in enumerate(models):
                m = component(guide(forward(x, pars), g), tau)
                w.writerow(
                    [
                        r["id"],
                        r["part"],
                        s,
                        iou(
                            cv2.resize(
                                m,
                                (im.shape[1], im.shape[0]),
                                interpolation=cv2.INTER_NEAREST,
                            ),
                            gt,
                        ),
                    ]
                )


if __name__ == "__main__":
    run()
