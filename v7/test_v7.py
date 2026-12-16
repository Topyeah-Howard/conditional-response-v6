import unittest, json, csv
from pathlib import Path
from collections import Counter
from PIL import Image
import numpy as np
from model import Engine, decide, geo, features, Inverse
from signals import SCALES, frame, project


def rows(filename):
    with open(Path("results") / filename) as f:
        return list(csv.DictReader(f))


class Tests(unittest.TestCase):
    def test_no_overlap(self):
        r = json.loads(Path("manifest.json").read_text())
        for key in ["id", "sha", "png"]:
            self.assertEqual(len({x[key] for x in r}), 1000)
        for part, n in dict(train=100, extra=200, test=150, holdout=50).items():
            self.assertEqual(
                Counter(x["label"] for x in r if x["part"] == part), dict(bus=n, van=n)
            )

    def test_routing(self):
        for n in [200, 600]:
            net = Engine(n)
            self.assertTrue(
                set(net.cfg["stages"]).issubset(
                    {s for band in net.cfg["bands"] for s in band}
                )
            )
            self.assertFalse(net.cfg["geometry_vote"])
            self.assertEqual(decide(0, net.cfg), "overlap")
            self.assertEqual(decide(-100.0, net.cfg), "bus")
            self.assertEqual(decide(100.0, net.cfg), "van")
            self.assertEqual(decide(0.1, {"bands": []}), "unresolved")

    def test_empty(self):
        net = Engine()
        a = np.zeros((200, 200), np.uint8)
        self.assertEqual(
            net.predict(np.repeat(a[:, :, None], 3, axis=2), mask=a)["verdict"],
            "unresolved",
        )

    def test_predict(self):
        net = Engine()
        with Image.open("warm.png") as im:
            a = np.asarray(im.convert("RGB"))
        r = net.predict(a, "visual")
        s = net.predict(a, "adaptive", views=True)
        self.assertEqual(r["top"], s["top"])
        self.assertEqual(len(s["views"]), 4)
        self.assertTrue(2 <= s["n"] <= 8)
        self.assertTrue(all(v.shape == (96, 96) for v in s["views"]))
        self.assertEqual(net.predict(a, "s_8")["stage"], 8)
        self.assertEqual(net.predict(a, "full")["stage"], 32)

    def test_pruning(self):
        inv = Inverse()
        with np.load("test.npz") as d:
            for masks in d["masks"][::15]:
                mask = masks[0]
                _, info = geo(inv, features(mask))
                h, _, _ = inv.predict(mask)
                self.assertEqual(info["mode"], h[0]["mode"])
                self.assertTrue(np.allclose(info["params"], h[0]["p"], atol=1e-5))

    def test_paired(self):
        metrics = rows("metrics.csv")
        for split, n in [("test", 300), ("holdout", 100)]:
            data = rows(split + "_predictions.csv")
            base = {r["id"]: r["pred"] for r in data if r["method"] == "v6"}
            self.assertEqual(len(base), n)
            for m in metrics:
                if m["split"] != split:
                    continue
                r = [x for x in data if x["method"] == m["model"]]
                self.assertEqual({x["id"] for x in r}, set(base))
                self.assertEqual(
                    sum(x["pred"] == x["label"] for x in r), int(m["hits"])
                )
                self.assertTrue(all(float(x["ms"]) > 0 for x in r))
                self.assertEqual(
                    sum(int(m[k]) for k in ["single", "overlap", "unresolved"]), n
                )
            self.assertEqual(len(rows(split + "_timings.csv")), n * (len(SCALES) + 2))
        self.assertEqual(len(rows("simulation.csv")), 600)


if __name__ == "__main__":
    unittest.main()
