from train import *
from stats import read
import base64


def build():
    manifest = {r["id"]: r for r in json.loads(Path("manifest.json").read_text())}
    rows = read("runs") + read("reference")
    info = {(r["id"], r["model"]): float(r["iou"]) for r in rows if r["seed"] == "0"}
    items = []
    for label in ["vehicle", "diverse", "unseen"]:
        keys = sorted(
            (k for k, r in manifest.items() if r["part"] == label),
            key=lambda k: info[k, "mixed800"],
        )
        for f in [2, 10, 25, 40, 50, 65, 80, 90, 98]:
            key = keys[round((len(keys) - 1) * f / 100)]
            r = manifest[key]
            rgb = image(r)
            gt = truth(r, rgb.shape)
            h, w = gt.shape
            a = [gt]
            models = ["vehicle400", "mixed800", "U2NetP"]
            for n in models:
                m = (
                    Segmenter(n + "_0.npz")(rgb)
                    if n != "U2NetP"
                    else cv2.imread("reference/" + key + ".png", 0)
                )
                assert abs(iou(m, gt) - info[key, n]) < 1e-7
                a.append(m)
            img = np.full(gt.shape, 0, np.uint8)
            for j, m in enumerate(a):
                img |= m << j
            img = cv2.resize(
                img, (200, round(200 * h / w)), interpolation=cv2.INTER_NEAREST
            )
            items.append(
                dict(
                    id=key,
                    label=r["label"],
                    quantile=f,
                    part=label,
                    iou=[info[key, n] for n in models],
                    data=base64.b64encode(img.tobytes()).decode(),
                )
            )
    v = json.loads(Path("results.json").read_text())
    v["samples"] = items
    Path("comparison.html").write_text(
        Path("layout.in")
        .read_text()
        .replace("DATA_HERE", json.dumps(v, separators=(",", ":")))
    )


if __name__ == "__main__":
    build()
