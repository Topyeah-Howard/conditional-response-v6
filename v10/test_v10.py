"""Offline integrity, routing, geometric consistency and regression checks."""

import json, hashlib, unittest, csv
from pathlib import Path
import numpy as np, cv2
from PIL import Image
from engine10 import Engine, MODES
from trajectory import paths
from precision import select_scales
from summarize import load, hit


def read(name):
    return json.loads(Path(name + ".json").read_text())


def records(name):
    return list(
        csv.DictReader(Path("results/" + name + ".csv").read_text().splitlines())
    )


class Regression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.e = Engine()
        cls.im = np.asarray(Image.open("warm.png").convert("RGB"))

    def test_split(self):
        a, b, c = read("manifest"), read("replication"), read("unseen")
        for key in ("id", "sha", "png"):
            self.assertEqual(len(set(r[key] for r in a + b + c)), 1700)
        self.assertEqual(
            [sum(r["label"] == lab for r in c) for lab in ("bus", "van")], [200, 200]
        )
        tr = [r for r in a if r["part"] in ("train", "extra")]
        self.assertEqual(
            [r["id"] for r in tr], np.load("nodes_oof.npz")["ids"].tolist()
        )
        np.testing.assert_array_equal(
            np.load("folds10.npz")["y"], [r["label"] == "van" for r in tr]
        )

    def test_freeze(self):
        for k in ("environment", "economy_environment"):
            for name, digest in read("results/" + k)["sha256"].items():
                self.assertEqual(
                    hashlib.sha256(Path(name).read_bytes()).hexdigest(), digest
                )

    def test_routes(self):
        for k in MODES:
            a = self.e.classify(self.im, k)
            json.dumps(a, allow_nan=False)
            self.assertIn(a["top"], ["bus", "van"])
            if k in ("s6", "s12", "s18"):
                self.assertEqual(len(a["selected"]), 7)
                self.assertEqual({z["S"] for z in a["selected"]}, {int(k[1:])})
            for z in a["selected"]:
                x, y, u, v = z["box"]
                self.assertTrue(
                    0 <= x < u <= self.im.shape[1] and 0 <= y < v <= self.im.shape[0]
                )
        self.assertRaises(ValueError, self.e.classify, self.im, "invalid")
        self.assertRaises(ValueError, self.e.classify, np.zeros((20, 20)))

    def test_budget(self):
        p = self.e.policy
        self.assertEqual(select_scales("mirror", 0.1, 128, p, "adaptive"), [])
        self.assertEqual(select_scales("mirror", 0.4, 128, p, "adaptive"), [18])
        self.assertEqual(select_scales("lower_band", 1, 192, p, "adaptive"), [12])
        self.assertEqual(select_scales("body", 1, 40, p, "adaptive"), [6])

    def test_time(self):
        model = self.e.prop.inverse
        self.assertRaises(ValueError, model.infer, np.zeros((32, 32), dtype="uint8"))
        m = self.e.seg(self.im)
        geo = model.infer(m)
        self.assertAlmostEqual(
            sum(r["relative_weight"] for r in geo["candidates"]), 1.0
        )
        x, y, w, h = geo["frame"]
        for track, c in zip(paths(geo, [0, 0.25, 1], [20, 0, 0]), geo["candidates"]):
            a = track["trajectory"]
            self.assertAlmostEqual(a[1]["azimuth"] - a[0]["azimuth"], 5)
            for r, t in zip(a[0]["mirrors"], c["mirrors"]):
                np.testing.assert_allclose(
                    r["normalized_xy"], (np.array(t["xy"]) - [x, y]) / [w, h], atol=1e-7
                )
        self.assertRaises(ValueError, paths, geo, [1], [0, 0, -20])

    def test_trace_metrics(self):
        table = records("summary")
        for group in ["unseen", "replication", "previous", "economy"]:
            rows = load(group)
            for r in [r for r in table if r["group"] == group]:
                data = rows[r["method"]].values()
                self.assertEqual(sum(map(hit, data)), int(r["correct"]))
                self.assertAlmostEqual(
                    np.mean([a["ms"] for a in data]), float(r["mean_ms"])
                )
            for p in [p for p in records("paired") if p["group"] == group]:
                a, b = rows[p["baseline"]], rows[p["challenger"]]
                self.assertEqual(set(a), set(b))
                self.assertEqual(
                    sum(hit(b[k]) > hit(a[k]) for k in a), int(p["corrected"])
                )
                self.assertEqual(
                    sum(hit(b[k]) < hit(a[k]) for k in a), int(p["regressed"])
                )

    def test_replication(self):
        a, b = load("unseen"), load("economy")
        for k in ("v9_adaptive", "v10_adaptive"):
            for i, v in a[k].items():
                self.assertEqual(v["trace"], b[k][i]["trace"])

    def test_geometry(self):
        raw = records("geometry")
        self.assertEqual(len(raw), 42 * 24 * 2 * 3 * 4)
        for r in records("geometry_summary"):
            d = [
                x
                for x in raw
                if all(x[k] == r[k] for k in ("group", "condition", "method"))
                and int(x["visible"])
            ]
            self.assertEqual(len(d), int(r["eligible"]))
            self.assertEqual(sum(float(x["error"]) <= 0.10 for x in d), int(r["hits"]))
        self.assertTrue(all(not 1013000 <= int(r["seed"]) < 1013054 for r in raw))
        self.assertEqual(len(set(r["seed"] for r in raw if r["group"] == "unseen")), 24)


if __name__ == "__main__":
    unittest.main()
