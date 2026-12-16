import unittest
import csv
import numpy as np
from evaluate import inputs, score
from spatial import infer, predict, integrate, bounds
from simulate import path, T, FUTURE


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rgb, cls.times, cls.motion, _, _ = inputs(1102, "mixed")
        cls.estimate = infer(cls.rgb, cls.times, cls.motion)

    def test_known_clock_bias(self):
        from sync import offset

        for dt in (0.061, -0.057):
            m = self.motion.copy()
            m[:, 0] += dt
            d = offset(self.rgb, T, m)
            self.assertIsNotNone(d)
            self.assertLess(abs(d - dt), 0.001)

    def test_unobservable_clock(self):
        from sync import offset

        m = self.motion.copy()
        m[:, 1:] = [0.42, 0, 0, 0, 0, 0]
        self.assertIsNone(offset(self.rgb, T, m))
        self.assertEqual(
            infer(self.rgb, T, np.column_stack((m[:, 0], m[:, 1:] * 0)))["status"],
            "NO_BASELINE",
        )

    def test_clock_bounds(self):
        from sync import offset

        with self.assertRaises(ValueError):
            offset(self.rgb, T, self.motion, limit=0.5)

    def test_clock(self):
        p = integrate(T, self.motion)
        center, orientation = path(T, "mixed")
        self.assertLess(np.max(np.abs(p.center - center)), 0.00002)
        self.assertLess(np.max(np.abs(p.rotation - orientation)), 0.00002)
        shifted = self.motion.copy()
        shifted[:, 0] += 13
        np.testing.assert_allclose(
            integrate(T + 13, shifted).center, p.center, atol=1e-10
        )

    def test_bad_input(self):
        for t in [T[::-1], T * 0, T + 4, T * np.nan]:
            with self.assertRaises(ValueError):
                integrate(t, self.motion)
        with self.assertRaises(ValueError):
            integrate(T, self.motion[::-1])
        with self.assertRaises(ValueError):
            infer(self.rgb[1:], T, self.motion)

    def test_missing(self):
        self.assertEqual(infer(self.rgb, T)["status"], "MISSING_MOTION")
        self.assertEqual(infer(self.rgb, None, self.motion)["status"], "MISSING_TIMES")
        self.assertEqual(
            infer(self.rgb[:1], T[:1], self.motion)["status"], "TOO_FEW_FRAMES"
        )

    def test_pure_rotation(self):
        self.assertEqual(infer(*inputs(1502, "rotate")[:3])["status"], "NO_BASELINE")

    def test_blank(self):
        self.assertEqual(
            infer(*inputs(1502, "blank")[:3])["status"], "INSUFFICIENT_TRACKS"
        )

    def test_relative_only(self):
        rgb, t, m = inputs(100, "roll")[:3]
        s = infer(rgb, t, m)
        self.assertEqual(s["status"], "RELATIVE_ONLY")
        self.assertIsNone(s["depth"])
        self.assertIsNone(s["focal_px"])
        with self.assertRaises(ValueError):
            predict(s, integrate(t, self.motion))

    def test_feasibility(self):
        s = self.estimate
        self.assertEqual(s["status"], "SELF_CALIBRATED")
        ok = s["valid"]
        self.assertGreater(int(ok.sum()), 200)
        self.assertTrue((s["lo"][ok] <= s["beta"][ok]).all())
        self.assertTrue((s["hi"][ok] >= s["beta"][ok]).all())
        for k in ["lo", "beta", "hi"]:
            out = predict(dict(s, beta=s[k]), integrate(T, self.motion))
            self.assertLess(np.max(np.abs(out[ok] - s["tracks"][ok])), 1.15001)

    def test_scale_ambiguity(self):
        a = self.estimate
        m = self.motion.copy()
        m[:, 1:4] *= 2
        b = infer(self.rgb, T, m)
        np.testing.assert_allclose(
            b["depth"], a["depth"] * 2, rtol=1e-6, equal_nan=True
        )
        t = np.r_[T, FUTURE]
        np.testing.assert_allclose(
            predict(a, integrate(t, self.motion)),
            predict(b, integrate(t, m)),
            atol=1.0e-6,
            equal_nan=True,
        )

    def test_score(self):
        r = score(67, "mixed")
        self.assertGreater(r["order"], 0.95)
        self.assertLess(r["forecast_px"], r["single_depth_px"])
        self.assertGreater(r["domains"], 1)

    def test_clock_perturbation(self):
        self.assertFalse(infer(*inputs(1102, "clock_shift")[:3]).get("accepted", 0))

    def test_future_held_out(self):
        m = self.motion.copy()
        m[m[:, 0] > 0.8, 1] *= -1
        b = infer(self.rgb, T, m)
        np.testing.assert_allclose(b["beta"], self.estimate["beta"], equal_nan=True)

    def test_coplanar(self):
        from surfaces import consensus

        x, y = np.meshgrid(np.arange(0, 200, 10), np.arange(0, 120, 10))
        points = np.column_stack((x.ravel(), y.ravel()))
        state = dict(
            center=np.array([100, 60]),
            beta=np.where(points[:, 1] < 60, 40.0, 80.0),
            valid=np.ones(len(points), bool),
            reference=points,
        )
        groups, models = consensus(state)
        self.assertEqual(len(models), 2)
        self.assertEqual(groups[0], groups[19])
        self.assertNotEqual(groups[0], groups[-1])

    def test_surface_scores(self):
        with open("results/surfaces.csv") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 288)
        for r in rows:
            self.assertLessEqual(int(r["supported"]), int(r["tracks"]))
            self.assertTrue(0 <= float(r["panel_f1"]) <= 1)

    def test_clock_results(self):
        with open("results/clock.csv") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 36)
        for r in rows:
            self.assertLess(float(r["error_ms"]), 1.0)
            self.assertLess(float(r["corrected_depth_error"]), 0.02)

    def test_results(self):
        with open("results/scenes.csv") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 312)
        for r in rows:
            self.assertLessEqual(int(r["visible_forecasts"]), int(r["accepted"]))
            self.assertLessEqual(int(r["grouped"]), int(r["accepted"]))
            self.assertLessEqual(int(r["accepted"]), int(r["tracked"]))
            self.assertLessEqual(int(r["tracked"]), int(r["initial"]))
            if r["status"] == "RELATIVE_ONLY":
                self.assertFalse(r["depth_error"])


if __name__ == "__main__":
    unittest.main()
