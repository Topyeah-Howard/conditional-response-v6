import unittest, hashlib
import numpy as np, cv2
from pathlib import Path
from summarize import read, groups
from attention import Attention
from data12 import TRAIN, TEST, CAL
from joint import Joint
import json


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a, cls.b = [
            cv2.cvtColor(cv2.imread(n + ".png"), cv2.COLOR_BGR2RGB)
            for n in ("before", "after")
        ]

    def test_contract(self):
        n = Attention()
        for img in (self.a[:, :, 0], self.a.astype(float), self.a[:2]):
            with self.assertRaises(ValueError):
                n(img)
        with self.assertRaises(ValueError):
            Attention(budget=1.1)
        with self.assertRaises(ValueError):
            n.multiple()

    def test_tile_bound(self):
        for b in [0, 0.015, 0.125, 0.25, 1]:
            n = Attention(budget=b)
            for i, im in enumerate([self.a, self.a, self.b, self.b]):
                n(im)
                self.assertLessEqual(n.trace["count"], int(256 * b))
                self.assertEqual(n.maps["selected"].sum(), n.trace["count"])
                self.assertLessEqual(n.trace["cached"] + n.trace["count"], 256)

    def test_reuse(self):
        n = Attention()
        n(self.a)
        n(self.a)
        self.assertTrue(n.trace["reuse"])
        self.assertEqual(n.trace["count"], 9)
        self.assertEqual(n.trace["cached"], 64)
        for i in range(5):
            n(self.a)
        self.assertFalse(n.trace["reuse"])

    def test_reset(self):
        n = Attention()
        n(self.a)
        n(self.b)
        n.reset()
        np.testing.assert_array_equal(n(self.b), Attention()(self.b))
        n(self.b[:120])
        self.assertEqual(n.trace["cached"], 0)
        self.assertEqual(n.t, 1)

    def test_cut(self):
        n = Attention()
        n(np.zeros_like(self.a))
        n(np.full_like(self.a, 255))
        self.assertEqual(n.t, 1)
        self.assertEqual(n.trace["cached"], 0)

    def test_optional_union(self):
        n = Attention()
        for i in range(5):
            n(self.a)
        y = n(self.b)
        b = n.multiple()
        self.assertTrue((b >= y).all())
        self.assertTrue((b > y).any())

    def test_full_budget(self):
        np.testing.assert_array_equal(
            Attention("dense")(self.a), Attention(budget=1)(self.a)
        )
        np.testing.assert_array_equal(
            Attention("coarse")(self.b), Attention(budget=0)(self.b)
        )

    def test_projector(self):
        out = Joint().infer(Attention()(self.a), self.a)
        self.assertEqual(len(out["candidates"][0]["mirrors"]), 2)

    def test_split(self):
        rows = TRAIN + TEST + CAL
        self.assertEqual((len(TRAIN), len(CAL), len(TEST)), (800, 80, 540))
        for key in ["sha", "id"]:
            self.assertEqual(len(set(r[key] for r in rows)), 1420)

    def test_weights(self):
        for f, h in json.loads(Path("results/environment.json").read_text())[
            "sha256"
        ].items():
            self.assertEqual(hashlib.sha256(Path(f).read_bytes()).hexdigest(), h)

    def test_bench(self):
        rows = read("still")
        for k, subset in groups(rows, lambda r: r["method"]).items():
            self.assertEqual(
                len(set(r["key"] for r in subset)), 576 if k == "oracle" else 1116
            )
            if k in ["adaptive", "uniform"]:
                self.assertTrue(all(int(r["count"]) == 64 for r in subset))
        for k, hits in [("v11", 44), ("oracle", 553), ("adaptive", 559)]:
            d = [r for r in rows if r["method"] == k and r["group"] == "texture"]
            self.assertEqual(sum(int(r["hits"]) for r in d), hits)
            self.assertEqual(sum(int(r["n"]) for r in d), 626)
        self.assertEqual(len(read("union")), 540)

    def test_clip_budget(self):
        rows = read("clips")
        self.assertEqual(len(rows), 384 * 4)
        for r in rows:
            self.assertLessEqual(int(r["count"]), 256 if r["mode"] == "dense" else 64)
            if r["event"] == "cut":
                self.assertEqual(int(r["cached"]), 0)

    def test_order_control(self):
        rows = [r for r in read("arrival") if r["mode"] == "fresh" and r["t"] == "0"]
        self.assertEqual(len(rows), 36)
        for u, v in groups(rows, lambda r: r["key"]).values():
            self.assertEqual(u["new_attention"], v["old_attention"])
            self.assertEqual(u["old_recall"], v["new_recall"])


if __name__ == "__main__":
    unittest.main()
