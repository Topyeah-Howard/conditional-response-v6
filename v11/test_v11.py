"""Offline integrity, behavior, and measurement checks for the V11 distribution."""

import unittest, json, hashlib
import numpy as np
from PIL import Image
from pathlib import Path
from engine11 import Engine, MODES
from trajectory import paths
from results11 import photos, read, hit
from response11 import needs_detail


def get(k):
    return json.loads(Path(k + ".json").read_text())


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = Engine()
        cls.rgb = np.asarray(Image.open("warm.png").convert("RGB"))

    def test_frozen_data(self):
        for k, s in get("results/environment")["sha256"].items():
            self.assertEqual(hashlib.sha256(Path(k).read_bytes()).hexdigest(), s)

    def test_distinct_inputs(self):
        data = sum((get(k) for k in ("manifest", "replication", "unseen", "new11")), [])
        for key in ("id", "sha", "png"):
            self.assertEqual(len(set(r[key] for r in data)), 2100)
        self.assertEqual(
            [sum(r["label"] == lab for r in get("new11")) for lab in ("bus", "van")],
            [200, 200],
        )
        ids = [r["id"] for r in data if r["part"] in ("train", "extra")]
        self.assertEqual(ids, np.load("nodes_oof.npz")["ids"].tolist())

    def test_input(self):
        for k in MODES:
            out = self.model.classify(self.rgb, k)
            self.assertIn(out["top"], ("bus", "van"))
            json.dumps(out, allow_nan=False)
        self.assertRaises(ValueError, self.model.classify, self.rgb, "unknown")
        self.assertRaises(ValueError, self.model.classify, np.zeros((12, 12)))
        self.assertRaises(
            ValueError, self.model.model.infer, np.zeros((24, 24), dtype="uint8")
        )

    def test_projection(self):
        mask = self.model.seg(self.rgb)
        for mode in ["outline", "cues", "relations", "fused"]:
            res = self.model.model.infer(mask, self.rgb, mode)
            json.dumps(res, allow_nan=False)
            self.assertAlmostEqual(
                sum(c["relative_weight"] for c in res["candidates"]), 1.0
            )
            for c in res["candidates"]:
                self.assertEqual(len(c["mirrors"]), 2)
                for p in c["mirrors"]:
                    self.assertTrue(0 <= p["visibility_score"] <= 1)
                    self.assertTrue(p["size"] is None or min(p["size"]) > 0)

    def test_path(self):
        m = self.model.seg(self.rgb)
        a = self.model.model.infer(m, self.rgb)
        x, y, w, h = a["frame"]
        for c, r in zip(a["candidates"], paths(a, [0, 0.5], [10, 0, 0])):
            self.assertAlmostEqual(
                r["trajectory"][1]["azimuth"] - c["parameters"][6], 5
            )
            for p, q in zip(c["mirrors"], r["trajectory"][0]["mirrors"]):
                np.testing.assert_allclose(
                    q["normalized_xy"], (np.array(p["xy"]) - [x, y]) / [w, h], atol=1e-7
                )

    def test_photo_controls(self):
        for g in ("new11", "unseen"):
            d = photos(g)
            for r in read("summary"):
                if r["group"] != g:
                    continue
                rows = list(d[r["method"]].values())
                self.assertEqual(len(rows), 400)
                self.assertEqual(sum(map(hit, rows)), int(r["correct"]))
                self.assertAlmostEqual(
                    np.mean([a["cpu"] for a in rows]), float(r["cpu_ms"])
                )
            for i, s in d["V11_relations"].items():
                a = d["V11_adaptive"][i]
                u = d["V11_cues"][i]
                self.assertEqual(s["trace"][:2], u["trace"][:2])
                self.assertEqual(s["selected"], u["selected"])
                self.assertEqual(a["trace"], s["trace"][: len(a["trace"])])
                if s["upgraded"]:
                    self.assertEqual(
                        a["upgraded"], needs_detail(s["trace"][-2][1], a["agreement"])
                    )

    def test_assembly_membership(self):
        from fleet import generate

        for j in range(3):
            (v, f, m), meta = generate(j, 1160000 + j)
            tags = meta["part_tags"]
            self.assertEqual(len(tags), len(m))
            for side in (20, 21):
                mats = set(m[tags == side])
                self.assertTrue({8, 9} <= mats)
                if j != 1:
                    self.assertIn(7, mats)
            self.assertFalse(np.isin(m[tags < 20], [8, 9]).any())

    def test_legacy_replay(self):
        r = read("legacy_audit")
        self.assertEqual(
            [(x["version"], int(x["eligible"]), int(x["legacy_hits"])) for x in r],
            [("V9", 629, 438), ("V10", 842, 787)],
        )

    def test_geometry(self):
        rows = read("geometry")
        self.assertEqual(len(rows), 24 * 24 * 2 * 3 * 6)
        self.assertTrue(all(1160000 <= int(a["seed"]) < 1160024 for a in rows))
        for r in read("geometry_summary"):
            v = [
                a
                for a in rows
                if a["condition"] == r["condition"]
                and a["method"] == r["method"]
                and int(a["visible"])
            ]
            self.assertEqual(len(v), 841)
            self.assertEqual(sum(float(a["err"]) <= 0.1 for a in v), int(r["hits"]))
            if r["method"] == "fused":
                self.assertEqual(sum(bool(a["size_err"]) for a in v), 841)

    def test_view_invariance(self):
        simple = self.model.classify(self.rgb)
        full = self.model.classify(self.rgb, views=True)
        for key in ("verdict", "top", "margin", "trace"):
            self.assertEqual(simple[key], full[key])
        self.assertIn(full["projection_route"], ["border_plane", "learned"])
        self.assertEqual(full["projection_mask"].shape, self.rgb.shape[:2])

    def test_background(self):
        from foreground11 import simple_background

        a = np.full((96, 120, 3), 193, dtype="uint8")
        self.assertIsNone(simple_background(a))
        a[20:70, 10:110] = 37
        np.testing.assert_array_equal(simple_background(a), a[:, :, 0] == 37)
        self.assertIsNone(
            simple_background(
                np.random.default_rng(4).integers(256, size=a.shape, dtype="uint8")
            )
        )

    def test_new_bodies(self):
        rows = read("challenge")
        self.assertEqual(len(set(r["seed"] for r in rows)), 18)
        self.assertTrue(all(1219000 <= int(r["seed"]) < 1219018 for r in rows))
        for r in read("challenge_summary"):
            v = [a for a in rows if all(a[k] == r[k] for k in ["method", "scene"])]
            self.assertEqual(sum(int(a["hit"]) for a in v), int(r["hits"]))
            self.assertEqual(len(v), int(r["n"]))

    def test_deployment(self):
        rows = read("deployment")
        for r in read("deployment_summary"):
            v = [
                a
                for a in rows
                if all(a[k] == r[k] for k in ["group", "method", "scene"])
            ]
            self.assertEqual(len(v), int(r["n"]))
            self.assertEqual(sum(int(a["hit"]) for a in v), int(r["hits"]))
            if r["group"] == "test" and r["method"] == "reference":
                ref = next(
                    x
                    for x in read("geometry_summary")
                    if x["method"] == "relations" and x["condition"] == r["scene"]
                )
                self.assertEqual(ref["hits"], r["hits"])

    def test_rgb_control(self):
        rows = read("rgb_control")
        self.assertEqual(len(rows), 841 * 2 * 3)
        for r in read("rgb_summary"):
            v = [
                a
                for a in rows
                if a["condition"] == r["condition"] and a["method"] == r["method"]
            ]
            self.assertEqual(sum(int(a["hit"]) for a in v), int(r["hits"]))
            self.assertEqual(sum(int(a["valid"]) for a in v), int(r["valid"]))


if __name__ == "__main__":
    unittest.main()
