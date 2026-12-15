from train import *
from stats import read
import unittest, collections


class Tests(unittest.TestCase):
    def test_split(self):
        data = json.loads(Path("manifest.json").read_text())
        self.assertEqual(
            collections.Counter(r["part"] for r in data),
            dict(train=800, cal=80, vehicle=300, diverse=160, unseen=80),
        )
        self.assertEqual(len(set(r["id"] for r in data)), 1420)
        self.assertEqual(len(set(r["sha"] for r in data)), 1420)
        rows = [r for r in data if r["part"] == "train"]
        self.assertTrue(
            set(select(rows, "vehicle400")).issubset(select(rows, "mixed800"))
        )
        self.assertEqual(
            [len(select(rows, n)) for n in GROUPS], [100, 200, 400, 400, 800]
        )
        self.assertTrue(
            set(r["label"] for r in rows).isdisjoint(
                r["label"] for r in data if r["part"] == "unseen"
            )
        )

    def test_inference(self):
        t = np.zeros((129, 224, 3), np.uint8)
        t[20:110, 15:200, 1] = 200
        for model in ["vehicle400", "mixed800"]:
            net = Segmenter(model + "_0.npz")
            im = net(t)
            self.assertEqual(im.shape, t.shape[:2])
            self.assertTrue(set(np.unique(im)) <= {0, 1})
            self.assertTrue(np.array_equal(im, net(t)))

    def test_results(self):
        data = read("runs") + read("reference")
        self.assertEqual(len(data), 540 * 17)
        for r in json.loads(Path("results.json").read_text())["summary"]:
            q = [
                x for x in data if x["model"] == r["model"] and x["part"] == r["group"]
            ]
            self.assertEqual(len(q), r["n"] * r["seed_count"])
            self.assertAlmostEqual(r["mean_iou"], np.mean([float(x["iou"]) for x in q]))
            if "hits" in r:
                self.assertEqual(
                    sum(x["label"] == x["pred"] for x in q if x["seed"] == "0"),
                    r["hits"],
                )

    def test_timer(self):
        costs = read("cost")
        self.assertEqual(len(costs), 1500)
        self.assertTrue(all(float(r["ms"]) > 0 for r in costs))
        self.assertEqual(len(set((r["id"], r["model"]) for r in costs)), 1500)

    def test_extra(self):
        extra = read("extended")
        self.assertEqual(len(extra), 1620)
        self.assertEqual(len(set((r["id"], r["seed"]) for r in extra)), 1620)
        self.assertTrue(all(0 <= float(r["iou"]) <= 1 for r in extra))


if __name__ == "__main__":
    unittest.main()
