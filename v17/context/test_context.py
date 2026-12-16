import unittest

import numpy as np

from experiment import decision
from model import load
from network import attend, describe, objective
from scene import Scene, measure


class ContextTests(unittest.TestCase):
    def test_observational_twins(self):
        for i in range(3):
            s = Scene(101 + i)
            a, b, c, d = [
                s.event(k, 0).frames
                for k in ("joint", "local_fault", "independent", "shared_fault")
            ]
            np.testing.assert_array_equal(a[0], b[0])
            np.testing.assert_array_equal(b, c)
            np.testing.assert_array_equal(a, d)
            self.assertFalse(
                np.array_equal(
                    s.event("independent", 0, True).frames,
                    s.event("local_fault", 0, True).frames,
                )
            )

    def test_gradient(self):
        rng = np.random.default_rng(0)
        z = describe(rng.normal(size=(7, 6, 9)))
        y = rng.normal(size=7)
        a = rng.normal(size=(7, 8))
        w = load("relation.npz")
        _, grad = objective(w, z, a, y)
        for j, p in enumerate(w):
            direction = rng.normal(size=p.shape)
            p += 1e-5 * direction
            hi = objective(w, z, a, y)[0]
            p -= 2e-5 * direction
            lo = objective(w, z, a, y)[0]
            p += 1e-5 * direction
            self.assertAlmostEqual(
                (hi - lo) / 2e-5, (grad[j] * direction).sum(), places=6
            )

    def test_no_target_leak(self):
        rng = np.random.default_rng(0)
        base = rng.normal(size=9)
        y = rng.normal(size=(4, 9))
        h = rng.normal(size=(16, 9))
        w = load("relation.npz")
        _, a, _ = decision(base, y, h, w)
        y[:, 0] += 35
        _, b, _ = decision(base, y, h, w)
        self.assertEqual(a, b)

    def test_reciprocal(self):
        s = Scene(14001)
        a = measure(s.event("local_fault", 0))
        b = measure(s.event("local_fault", 0, True))
        self.assertLess(abs((a[0] + b[0]) / 2 - s.base[0]), 0.6)
        self.assertGreater(abs(a[0] - s.base[0]), 1.0)

    def test_permutation(self):
        rng = np.random.default_rng(123)
        h = rng.normal(size=(2, 16, 9))
        p = rng.permutation(8)
        w = load("relation.npz")
        a = attend(w, describe(h))[0]
        b = attend(w, describe(h[:, :, np.r_[0, p + 1]]))[0]
        np.testing.assert_allclose(a[:, p], b, atol=1e-7)


if __name__ == "__main__":
    unittest.main()
