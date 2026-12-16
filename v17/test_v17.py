import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from attention import Memory
from bench import initial
from simulation import N, trial


class AttentionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s, cls.roles, cls.old, cls.final = trial(22)

    def setUp(self):
        self.m = initial(self.s)

    def test_zero_budget_and_no_readout(self):
        h = self.m.digest()
        self.m.observe(self.s[2], 0)
        self.m.observe(self.s[7], N)
        self.m.observe(self.s[3], 3, focus=np.zeros(N, bool))
        self.assertEqual(self.m.digest(), h)

    def test_hidden_pixels_ignored(self):
        a = initial(self.s)
        rng = np.random.default_rng(44)
        for r in self.s[2:-1]:
            noisy = r.frames.copy()
            noisy[~r.valid] = rng.integers(
                0, 256, size=noisy[~r.valid].shape, dtype="uint8"
            )
            self.m.observe(r, 3)
            a.observe(replace(r, frames=noisy), 3)
            self.assertEqual(a.digest(), self.m.digest())

    def test_exclusion_including_confirmation(self):
        focus = self.roles != "change"
        old = [self.m.digest(i) for i in range(N)]
        for r in self.s[2:8]:
            self.m.observe(r, 6, focus=focus)
        for i in np.flatnonzero(~focus):
            self.assertEqual(old[i], self.m.digest(i))
        for r in self.s[8:10]:
            self.m.observe(r, 6, focus=~focus)
        self.assertTrue(np.all(self.m.generation[~focus] == 1))

    def test_two_looks_and_semantics(self):
        prior = self.m.bias.copy()
        a = self.m.observe(self.s[2], N)
        active = np.isin(self.roles, ["change", "error"])
        np.testing.assert_array_equal(prior[active], self.m.bias[active])
        self.assertTrue((a["event"][active] == "pending").all())
        b = self.m.observe(self.s[3], N)
        self.assertTrue((b["event"][self.roles == "change"] == "superseded").all())
        self.assertTrue((b["event"][self.roles == "error"] == "revised").all())

    def test_snapshot_resumes_pending(self):
        self.m.observe(self.s[2], 3)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.npz"
            self.m.save(path)
            other = Memory.restore(path)
        for r in self.s[3:6]:
            self.m.observe(r, 3)
            other.observe(r, 3)
            self.assertEqual(self.m.digest(), other.digest())

    def test_stale_does_not_spend_again(self):
        self.m.observe(self.s[3], 3)
        h = self.m.digest()
        for r in (self.s[3], self.s[2]):
            self.assertFalse(self.m.observe(r, 3)["look"].any())
            self.assertEqual(h, self.m.digest())

    def test_read_only_forecast(self):
        h = self.m.digest()
        r = self.s[-1]
        p, _ = self.m.expect(r.frames[:, :5], r.times, r.velocity, r.scene)
        p[:] = 0
        self.assertEqual(h, self.m.digest())
        with self.assertRaises(TypeError):
            self.m.observe(p, 3)
        with self.assertRaises(ValueError):
            self.m.observe(replace(r, scene="another"), 3)

    def test_quota_and_protected_rows(self):
        for r in self.s[2:-1]:
            before = [self.m.digest(i) for i in range(N)]
            a = self.m.observe(r, 3)
            self.assertLessEqual(a["look"].sum(), 3)
            for i in np.flatnonzero(~a["look"]):
                self.assertEqual(before[i], self.m.digest(i))

    def test_waiting_alone_cannot_confirm(self):
        focus = self.roles == "change"
        self.m.observe(self.s[2], 4, focus=focus, min_gap=3)
        h = self.m.digest()
        for j in (3, 4):
            self.m.observe(self.s[j], 4, focus=focus, min_gap=3)
            self.assertEqual(h, self.m.digest())
        self.m.observe(self.s[5], 0, focus=focus, min_gap=3)
        self.assertEqual(h, self.m.digest())
        self.m.observe(self.s[6], 4, focus=focus, min_gap=3)
        self.assertTrue(np.all(self.m.generation[focus] == 1))

    def test_registration_rejects_ambiguous(self):
        from revisit import align

        r = self.s[2]
        repeated = np.repeat(r.frames[:1], N, axis=0)
        q, _ = align(self.s[0], replace(r, frames=repeated, valid=np.ones(N, bool)))
        self.assertFalse(q.valid.any())


if __name__ == "__main__":
    unittest.main()
