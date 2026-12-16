import tempfile
import unittest
from pathlib import Path

import numpy as np

from data import clip, measured
from model import load
from online import Learner, Observation, Observer, checksum
from run import restore, save_state


class EvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = load("weights/decoder71.npz")
        cls.record = clip(7001, extra=4, drop=True)
        cls.inputs = measured(cls.record)

    def fresh(self):
        return Observer(Learner(self.base), self.record[2], self.base)

    def ready(self, n=5):
        s = self.fresh()
        for r in self.inputs[:n]:
            s.observe(r)
        return s

    def test_read_only_queries_and_dropout(self):
        s = self.ready(7)
        initial = s.digest()
        q = self.inputs[7].time
        for t in (q, q + 0.2, q + 1.0):
            s.expect(t)
        self.assertEqual(s.observe(self.inputs[7])["status"], "NO_OBSERVATION")
        self.assertEqual(s.digest(), initial)
        self.assertEqual(s.history[-1].time, self.inputs[6].time)
        self.assertGreater(s.observe(self.inputs[8])["steps"], 0)

    def test_refuse_prediction_and_duplicate(self):
        a = self.ready()
        before = a.digest()
        with self.assertRaises(TypeError):
            a.observe(a.expect(self.inputs[5].time))
        with self.assertRaises(ValueError):
            a.observe(self.inputs[4])
        self.assertEqual(before, a.digest())

    def test_masked_bytes_irrelevant_even_later(self):
        a = self.fresh()
        b = self.fresh()
        rng = np.random.default_rng(353)
        for i, r in enumerate(self.inputs):
            m = r.valid.copy()
            if i == 1:
                m[:18] = False
            noise = rng.integers(0, 256, size=r.rgb.shape, dtype=np.uint8)
            a.observe(Observation(r.time, r.rgb, m))
            b.observe(Observation(r.time, np.where(m[..., None], r.rgb, noise), m))
            self.assertEqual(a.digest(), b.digest())
        np.testing.assert_array_equal(a.expect(3.0).rgb, b.expect(3.0).rgb)

    def test_measurement_affects_weights(self):
        a = self.ready()
        b = self.ready()
        r = self.inputs[5]
        old = checksum(a.net.weights)
        other = Observation(r.time, 255 - r.rgb, r.valid)
        result = a.observe(r)
        b.observe(other)
        self.assertTrue(0 < result["eligible"] <= r.valid.sum())
        self.assertNotEqual(old, checksum(a.net.weights))
        self.assertNotEqual(checksum(a.net.weights), checksum(b.net.weights))
        self.assertEqual(checksum(a.base), old)

    def test_no_overlapping_history_no_gradient(self):
        s = self.fresh()
        old = checksum(s.net.weights)
        for r in self.inputs[:5]:
            m = np.zeros_like(r.valid)
            m[0, :] = True
            s.observe(Observation(r.time, r.rgb, m))
        r = self.inputs[5]
        m = np.zeros_like(r.valid)
        m[-1, :] = True
        info = s.observe(Observation(r.time, r.rgb, m))
        self.assertEqual(info["eligible"], 0)
        self.assertEqual(s.net.step, 0)
        self.assertEqual(old, checksum(s.net.weights))

    def test_checkpoint(self):
        s = self.ready(6)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "state.npz"
            save_state(path, s)
            b = restore(path)
        self.assertEqual(s.digest(), b.digest())
        s.observe(self.inputs[6])
        b.observe(self.inputs[6])
        self.assertEqual(s.digest(), b.digest())

    def test_buffer_ownership(self):
        a = self.fresh()
        r = self.inputs[0]
        x = r.rgb.copy()
        mask = r.valid.copy()
        a.observe(Observation(r.time, x, mask))
        before = a.digest()
        x[:] = 0
        mask[:] = False
        self.assertEqual(a.digest(), before)

    def test_invalid_mask(self):
        a = self.ready()
        r = self.inputs[5]
        with self.assertRaises(ValueError):
            a.observe(Observation(r.time, r.rgb, r.valid.astype("i")))

    def test_repeated_forecasts_do_not_change_next_update(self):
        a = self.ready(6)
        b = self.ready(6)
        r = self.inputs[6]
        prediction = a.expect(r.time)
        prediction.rgb[:] = 0
        prediction.response[:] = 0
        a.observe(r)
        b.observe(r)
        self.assertEqual(a.digest(), b.digest())


if __name__ == "__main__":
    unittest.main()
