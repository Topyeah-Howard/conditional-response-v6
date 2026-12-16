"""Run local refinement and return a trace with explicit crop coordinates."""

import argparse, json
from pathlib import Path
from PIL import Image
import numpy as np
from engine9 import StructuralEngine, MODES
from signals import Inverse, features, geo
from mirrors import Mirrors
import cv2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--mode", choices=MODES, default="adaptive")
    parser.add_argument(
        "--views", type=Path, help="Write normalized projections and the region trace"
    )
    parser.add_argument(
        "--mask-only",
        action="store_true",
        help="Estimate views of a supplied white-on-black silhouette",
    )
    a = parser.parse_args()
    with Image.open(a.image) as im:
        original = im.size
        im.thumbnail((512, 512), Image.Resampling.LANCZOS)
        if a.mask_only:
            try:
                _, ans = geo(
                    Inverse(), features(np.asarray(im.convert("L")) > 127), True
                )
                m = (np.asarray(im.convert("L")) > 127).astype("uint8")
                frame = cv2.boundingRect(m)
                model = Mirrors()
                ans["mirrors"] = model.hypotheses(ans["params"], frame)
                for c in ans["candidates"]:
                    c["mirrors"] = model.hypotheses(c["parameters"], frame)
            except ValueError as err:
                ans = dict(geometry="UNRESOLVED", reason=str(err))
        else:
            ans = StructuralEngine().classify(
                np.asarray(im.convert("RGB")), a.mode, views=a.views is not None
            )
        ans["original_size"] = original
        ans["input_size"] = im.size
    views = ans.pop("views", [])
    out = json.dumps(ans, indent=2, allow_nan=False)
    if a.views:
        a.views.mkdir(exist_ok=True, parents=True)
        for name, m in zip(("observed", "completion", "minus35", "plus35"), views):
            Image.fromarray(m * 255).save(a.views / (name + ".png"))
        (a.views / "trace.json").write_text(out + "\n")
    print(out)


if __name__ == "__main__":
    main()
