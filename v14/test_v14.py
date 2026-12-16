import io
import unittest

import numpy as np

from bench import obstruction
from memory import changes, propose_complete, remember, retrieve
from metrics import score
from partition import build, cold, membership
from scenes import observe


class Metrics(unittest.TestCase):
    def test_permutation(self):
        g = np.array([[0, 0, 2], [0, 2, 2]])
        a = score(g, 9 - g)
        for k in ["pair_f1", "pixel_match", "coverage", "matched_iou"]:
            self.assertEqual(a[k], 1)

    def test_unknown(self):
        g = np.zeros((2, 3), int)
        p = g - 1
        a = score(g, p)
        self.assertEqual(a["missing"], 1)
        self.assertEqual(a["matched_iou"], 0)
        self.assertEqual(a["count"], 0)
        self.assertIsNone(membership(p, 1, 1))
        with self.assertRaises(ValueError):
            membership(p, -1, 0)
        np.testing.assert_array_equal(propose_complete(p, g), p)

    def test_pair_counts(self):
        g = np.array([[0, 0, 0], [1, 1, 1]])
        p = np.array([[4, 4, -1], [4, 3, 3]])
        a = score(g, p)
        self.assertAlmostEqual(a["pair_precision"], 2 / 4)
        self.assertAlmostEqual(a["pair_recall"], 2 / 6)
        self.assertAlmostEqual(a["split"], 2 / 6)
        self.assertAlmostEqual(a["missing"], 2 / 6)
        self.assertEqual(membership(p, 0, 0).sum(), 3)


class Spatial(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frames, cls.t, cls.m, _, cls.q, _ = observe(31000, "coplanar")
        cls.state = build(cls.frames, cls.t, cls.m)
        cls.bank = remember(cls.state)

    def test_separate_coplanar_panels(self):
        self.assertTrue(membership(self.state["layer"], 78, 62)[63, 237])
        self.assertFalse(membership(self.state["region"], 78, 62)[63, 237])

    def test_ambiguity(self):
        a, b = [observe(31000, k) for k in ("hidden_edge", "twin")]
        np.testing.assert_array_equal(a[0][0], b[0][0])
        np.testing.assert_array_equal(cold(a[0][0]), cold(b[0][0]))
        self.assertLess(score(a[3], b[3])["pair_f1"], 0.8)
        self.assertFalse(np.array_equal(a[0][-1], b[0][-1]))

    def test_inputs(self):
        self.assertEqual(build(self.frames, self.t, None)["status"], "MISSING_MOTION")
        self.assertEqual(build(self.frames, None, self.m)["status"], "MISSING_TIMES")
        m = self.m.copy()
        m[:, 1:4] = 0
        self.assertEqual(build(self.frames, self.t, m)["status"], "NO_BASELINE")
        with self.assertRaises(ValueError):
            build(self.frames, self.t[::-1], self.m)

    def test_memory_roundtrip(self):
        stream = io.BytesIO()
        np.savez_compressed(stream, **self.bank)
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as f:
            r = retrieve(dict(f), self.q)
        self.assertEqual(r["status"], "REGISTERED")
        self.assertGreaterEqual(r["matched"], 8)
        np.testing.assert_array_equal(
            r["region"], retrieve(self.bank, self.q)["region"]
        )

    def test_no_map(self):
        for bank, im in [
            (None, self.q),
            (self.bank, observe(41000, "coplanar")[4]),
            (self.bank, self.q * 0),
        ]:
            r = retrieve(bank, im)
            self.assertEqual(r["status"], "UNRESOLVED")
            self.assertTrue((r["region"] < 0).all())
            self.assertTrue((changes(r) < 0).all())

    def test_new_patch(self):
        q, area = obstruction(self.q, 31000)
        r = retrieve(self.bank, q)
        c = changes(r)
        self.assertGreater((c[area] >= 0).mean(), 0.75)
        self.assertFalse(((c >= 0) & (r["region"] >= 0)).any())
        self.assertLess((r["region"][area] >= 0).mean(), 0.05)
        self.assertGreater(
            (propose_complete(r["region"], r["unchecked"])[area] >= 0).mean(), 0.9
        )


if __name__ == "__main__":
    unittest.main()
