"""Offline regression, geometry, and evaluation-integrity checks."""

import csv, hashlib, json, unittest
from pathlib import Path
import numpy as np
from PIL import Image
from structure import relations, windows
from engine9 import StructuralEngine, MODES
from trajectory import trajectory
from metrics import load, correct, METHODS


def read(k):
    return json.loads(Path(k + ".json").read_text())


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = StructuralEngine()
        cls.rgb = np.asarray(Image.open("warm.png").convert("RGB"))

    def test_no_overlap(self):
        data = read("manifest") + read("replication")
        for k in ("id", "sha", "png"):
            self.assertEqual(len(set(r[k] for r in data)), 1300)
        tr = [r["id"] for r in data if r["part"] in ("train", "extra")]
        self.assertEqual(np.load("nodes_oof.npz")["ids"].tolist(), tr)
        self.assertTrue(set(read("train_parts")) <= set(tr))
        self.assertTrue(
            set(read("replication_parts")) <= {r["id"] for r in read("replication")}
        )
        self.assertFalse(set(read("eval_parts")) & set(tr))

    def test_weights(self):
        for p in ("results/environment", "results/replication_environment"):
            for k, v in read(p)["sha256"].items():
                self.assertEqual(hashlib.sha256(Path(k).read_bytes()).hexdigest(), v)

    def test_replay(self):
        records = list(
            csv.DictReader(Path("results/summary.csv").read_text().splitlines())
        )
        for name, src, n in [
            ("previous", "traces", 500),
            ("replication", "replication", 200),
        ]:
            data = load(src)
            self.assertEqual(len(data), n)
            for k in METHODS:
                subset = [s[k] for s in data.values()]
                r = next(x for x in records if x["method"] == k and x["cohort"] == name)
                self.assertEqual(sum(map(correct, subset)), int(r["correct"]))
                self.assertAlmostEqual(
                    np.mean([d["ms"] for d in subset]), float(r["mean_ms"])
                )
            for z in data.values():
                for count in (3, 6):
                    a = z["v9_graph" + str(count)]
                    b = z["v9_parts" + str(count)]
                    self.assertEqual(a["selected"], b["selected"])
                    self.assertEqual(len(a["selected"]), count)
                    self.assertEqual(a["nodes"], b["nodes"])
                    self.assertNotIn("relationship_margin", b)
                self.assertEqual(z["v9_adaptive"]["roi"], z["v8_adaptive"]["roi"])
                self.assertEqual(
                    z["v9_adaptive"]["trace"][:2], z["v8_adaptive"]["trace"][:2]
                )

    def test_modes(self):
        for mode in MODES:
            r = self.model.classify(self.rgb, mode)
            self.assertIn(r["top"], ("bus", "van"))
            self.assertIn(len(r["selected"]), (0, 3, 6))
            self.assertTrue(0 <= r["area"] <= 1)
            json.dumps(r, allow_nan=False)
        with self.assertRaises(ValueError):
            self.model.classify(self.rgb, "bogus")
        with self.assertRaises(ValueError):
            self.model.classify(np.zeros((30, 30)))

    def test_reflection(self):
        a = self.model.loc(self.rgb)
        b = a.copy()
        b[:, 1] = 1 - b[:, 1]
        np.testing.assert_allclose(relations(a), relations(b), atol=1e-6)
        for x, y, u, v in windows((3, 4, 241, 98), a):
            self.assertTrue(3 <= x < u <= 241 and 4 <= y < v <= 98)

    def test_periodicity_and_time(self):
        p = [3, 0.8, 0, 0, 0, 0, 15, 8, 2]
        a = trajectory(p, [0, 0.25, 1], 360)
        self.assertEqual(a[1]["azimuth"], 105)
        for i in (0, 1):
            np.testing.assert_allclose(
                a[0]["mirrors"][i]["xy"], a[2]["mirrors"][i]["xy"], atol=1e-9
            )
        with self.assertRaises(ValueError):
            trajectory(p, [1], distance_rate=-3)

    def test_synthetic(self):
        rows = list(csv.DictReader(Path("results/hidden.csv").read_text().splitlines()))
        self.assertEqual(len(rows), 864)
        self.assertEqual(len(set(r["seed"] for r in rows)), 18)
        data = [r for r in rows if int(r["visible"])]
        self.assertEqual(len(data), 629)
        for k, n in [
            ("fixed_grid_err", 166),
            ("known_err", 601),
            ("inverse_err", 552),
            ("hidden_err", 438),
        ]:
            self.assertEqual(sum(float(r[k]) <= 0.1 for r in data), n)
        for r in data:
            for prefix, key in [("pred", "inverse_err"), ("hidden", "hidden_err")]:
                self.assertAlmostEqual(
                    np.hypot(
                        float(r[prefix + "_x"]) - float(r["true_x"]),
                        float(r[prefix + "_y"]) - float(r["true_y"]),
                    ),
                    float(r[key]),
                )


if __name__ == "__main__":
    unittest.main()
