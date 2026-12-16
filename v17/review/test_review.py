import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from benchmark import propose
from review import BASE, Review, commit, load, read, weight_hash


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.r = Review(json.loads(Path("observations.json").read_text()))

    def test_default_and_record(self):
        rr = self.r.updated(
            propose(self.r, {"R001": "hold", "R003": "record", "R005": "reject"})
        )
        w, m = rr.export()
        self.assertEqual(m["cases"], ["R003"])
        self.assertEqual(m["training"], [])
        self.assertEqual(weight_hash(w), weight_hash(load(BASE)))

    def test_forecast_cannot_be_approved(self):
        for action in ("record", "train"):
            with self.assertRaises(ValueError):
                self.r.updated(propose(self.r, {"R002": "train", "P001": action}))
            self.assertEqual(self.r.state["R002"], "hold")

    def test_revoke_middle(self):
        clean = self.r.updated(propose(self.r, {"R003": "train", "R006": "train"}))
        wrong = clean.updated(propose(clean, {"R004": "train"}))
        revoked = wrong.updated(propose(wrong, {"R004": "revoke"}))
        a = clean.export()[1]
        b = wrong.export()[1]
        c = revoked.export()[1]
        self.assertNotEqual(a["model_hash"], b["model_hash"])
        self.assertEqual(a["model_hash"], c["model_hash"])
        self.assertEqual(a["training"], c["training"])
        self.assertNotEqual(a["head"], c["head"])

    def test_invalid_or_stale(self):
        batch = propose(self.r, {"R002": "train"})
        r = self.r.updated(batch)
        with self.assertRaises(ValueError):
            r.updated(batch)
        batch["decisions"][0]["sample"] = "wrong"
        with self.assertRaises(ValueError):
            self.r.updated(batch)

    def test_state_roundtrip_and_dataset_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "a.npz"
            r = self.r.updated(propose(self.r, {"R003": "train"}))
            m = commit(r, f)
            items = list(self.r.items.values())
            self.assertEqual(m, read(items, f).export()[1])
            altered = deepcopy(items)
            altered[2]["baseline"][0] += 0.001
            with self.assertRaises(ValueError):
                read(altered, f)

    def test_blank_reason(self):
        batch = propose(self.r, {"R002": "train"})
        batch["decisions"][0]["reason"] = " "
        with self.assertRaises(ValueError):
            self.r.updated(batch)


if __name__ == "__main__":
    unittest.main()
