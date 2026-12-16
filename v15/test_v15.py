import unittest

import numpy as np

from infer import predict
from metrics import score
from model import attention, init, load, loss
from response import D, T, partition, tokens
from scenes import sequence, unseen


class TestLearning(unittest.TestCase):
    def test_gradients(self):
        rng = np.random.default_rng(3)
        x = rng.normal(size=(4, T, 4 * D + 4))
        c = rng.random((4, D, 3))
        target = rng.random((4, 3))
        for kind in ("decoder", "mean"):
            w = [a.astype("d") for a in init(kind)]
            _, g = loss(x, c, target, w)
            for i, a in enumerate(w):
                direction = rng.normal(size=a.shape)
                e = 1.0e-6
                a += e * direction
                upper = loss(x, c, target, w)[0]
                a -= 2 * e * direction
                lower = loss(x, c, target, w)[0]
                a += e * direction
                self.assertAlmostEqual(
                    (upper - lower) / (2 * e), (direction * g[i]).sum(), places=6
                )

    def test_causal_attention(self):
        a = np.random.default_rng(1).normal(size=(6, 5, 24))
        z, _ = attention(a)
        a[:, 2:] += 300
        later, _ = attention(a)
        np.testing.assert_allclose(later[:, :2], z[:, :2])

    def test_prefix(self):
        frames, t, v, *_ = sequence(217)
        x, _ = tokens(frames[:-1], t, v)
        frames[3:] = 0
        y, _ = tokens(frames[:-1], t, v)
        np.testing.assert_array_equal(x[:, :3], y[:, :3])

    def test_target_withheld(self):
        frames, t, v, labels, d = sequence(414)
        x, c = tokens(frames[:-1], t, v)
        frames[-1] = 0
        labels[:] = 0
        d[:] = 9
        y, z = tokens(frames[:-1], t, v)
        np.testing.assert_array_equal(x, y)
        np.testing.assert_array_equal(c, z)
        with self.assertRaises(ValueError):
            tokens(frames, t, v)
        with self.assertRaises(ValueError):
            tokens(frames[:-1], t[::-1], v)

    def test_warp_sign(self):
        t = np.array([0, 0.25, 0.5, 0.75, 1.0, 1.25])
        v = np.array([1.0, 0.0])
        base = np.random.default_rng(5).integers(0, 255, (12, 36, 3), dtype="uint8")
        f = np.stack([base[:, i : i + 24] for i in range(6)])
        x, c = tokens(f[:-1], t, v)
        expected = f[-1, :, :18].astype("f") / 255
        np.testing.assert_allclose(
            c[:, 3].reshape(12, 24, 3)[:, :18], expected, atol=1.0e-6
        )
        self.assertEqual(x[:15, -1, 3].sum(), 0)

    def test_partition(self):
        a = np.ones((48, 72), "f") * 2
        a[7:25, 7:25] = 9
        a[7:25, 40:58] = 9
        regions = partition(a)
        self.assertNotEqual(regions[15, 15], regions[15, 50])
        self.assertEqual(score(regions, 5 - regions)["pair_f1"], 1)

    def test_loaded_weights(self):
        f, t, v, labels, d = sequence(811)
        pred = predict(f[:-1], t, v, load("weights/decoder71.npz"))
        self.assertTrue(np.isfinite(pred["response"]).all())
        self.assertLess(
            np.abs(pred["rgb"] * 255 - f[-1]).mean(),
            np.abs(f[-2].astype(float) - f[-1]).mean(),
        )
        self.assertTrue(unseen(labels, t, v, d).any())


if __name__ == "__main__":
    unittest.main()
