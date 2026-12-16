from pathlib import Path
import json, unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
from engine8 import LocalEngine, ranking
from local import detail, coverage, boxes
from report8 import read, SPLITS, NAMES


class Checks(unittest.TestCase):
    def test_splits(self):
        rows = json.loads(Path("manifest.json").read_text())
        for key in ("id", "sha", "png"):
            self.assertEqual(len({r[key] for r in rows}), 1100)
        for split, n in [
            ("train", 200),
            ("extra", 400),
            ("test", 300),
            ("holdout", 100),
            ("new", 100),
        ]:
            group = [r for r in rows if r["part"] == split]
            self.assertEqual(len(group), n)
            self.assertEqual(sum(x["label"] == "bus" for x in group), n // 2)

    def test_coverage(self):
        rect = (5, 11, 105, 111)
        grid = boxes(rect)
        self.assertAlmostEqual(coverage([grid[1], grid[4], grid[7]], rect), 0.4)
        self.assertEqual(coverage(grid, rect), 1.0)
        self.assertEqual(coverage([], rect), 0.0)
        self.assertEqual(coverage([grid[0]] * 2, rect), 0.16)

    def test_actual_calls(self):
        net = LocalEngine()
        with Image.open("warm.png") as im:
            pic = np.asarray(im.convert("RGB"))
        for mode, n in [
            ("global", 0),
            ("base", 0),
            ("fixed", 3),
            ("rank3", 3),
            ("rank6", 6),
            ("all", 9),
            ("adaptive", None),
            ("fast", None),
        ]:
            with patch("engine8.detail", wraps=detail) as mock:
                a = net.classify(pic, mode)
                self.assertEqual(len(a["selected"]), mock.call_count)
                if n is not None:
                    self.assertEqual(mock.call_count, n)
                else:
                    self.assertIn(mock.call_count, [0, 3, 6])

    def test_geometry(self):
        net = LocalEngine()
        with Image.open("warm.png") as im:
            pic = np.asarray(im.convert("RGB"))
        a = net.classify(pic, views=True)
        self.assertEqual(a["top"], net.classify(pic)["top"])
        self.assertEqual(len(a["views"]), 4)
        self.assertTrue(all(x.shape == (96, 96) for x in a["views"]))

    def test_different_ranks(self):
        prior = LocalEngine().prior
        self.assertNotEqual(
            ranking(np.zeros(9), prior).tolist(),
            ranking(np.arange(9) * 0.25, prior).tolist(),
        )

    def test_records(self):
        traces = {r["id"]: r for r in read("matched")}
        self.assertEqual(len(traces), 500)
        for split in SPLITS:
            data = read(split)
            for k in NAMES:
                group = [r for r in data if r["method"] == k]
                self.assertEqual(
                    {r["id"] for r in group},
                    {i for i, r in traces.items() if r["split"] == split},
                )
                for r in group:
                    self.assertGreater(float(r["ms"]), 0)
                    self.assertEqual(r["label"], traces[r["id"]]["label"])
                    self.assertEqual(len(set(r["positions"].split())), int(r["count"]))
                    if k in ("adaptive", "fast"):
                        self.assertEqual(r["pred"], traces[r["id"]][k])
                        self.assertIn(int(r["count"]), (0, 3, 6))
            for m in [r for r in read("summary") if r["split"] == split]:
                self.assertEqual(
                    int(m["hits"]),
                    sum(
                        r["pred"] == r["label"]
                        for r in data
                        if r["method"] == m["method"]
                    ),
                )


if __name__ == "__main__":
    unittest.main()
