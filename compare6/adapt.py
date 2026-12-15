"""Diagnostic only. Freeze each segmenter and refit only the forest using the original 200 training images."""

from measure import root, repo, np, Image, json
from segment import Segmenter
from vehicle import features, outline, detailed
from ink import index_model
from sklearn.ensemble import ExtraTreesClassifier

rows = json.loads(repo.joinpath("benchmark", "manifest.json").read_text())
train = [r for r in rows if r["split"] == "train"]
assert len(train) == 200 and len(set(r["id"] for r in rows)) == len(rows) == 500
assert not set(r["id"] for r in train).intersection(
    r["id"] for r in json.loads((repo / "v6/manifest.json").read_text())
)
for model in ["vehicle400", "mixed800"]:
    seg = Segmenter(model + "_0.npz")
    x, y = [], []
    for r in train:
        with Image.open(repo / "benchmark" / "rgb" / (r["id"] + ".png")) as p:
            a = seg(np.asarray(p.convert("RGB")))
        try:
            row = detailed(features(a)[0], outline(a))
        except ValueError:
            continue
        x.append(row)
        y.append(int(r["label"] == "van"))
    clf = ExtraTreesClassifier(
        n_estimators=180,
        max_depth=12,
        min_samples_leaf=2,
        random_state=420,
        n_jobs=1,
        max_features="sqrt",
    ).fit(x, y)
    print(model, "fit", len(x), sum(y), "van")
    index_model(clf, root / (model + "_matched.npz"))
