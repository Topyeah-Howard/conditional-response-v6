"""Run local refinement and return a trace with explicit crop coordinates."""

import argparse, json
from pathlib import Path
from PIL import Image
import numpy as np
from engine11 import Engine, MODES
from signals import Inverse, features, geo
from joint import Joint
from PIL import ImageDraw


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
    parser.add_argument(
        "--projector",
        choices=("relations", "outline", "cues", "fused"),
        default="relations",
        help="Estimator for optional RGB projections",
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
                ans["projection"] = Joint().infer(m)
            except ValueError as err:
                ans = dict(geometry="UNRESOLVED", reason=str(err))
        else:
            ans = Engine().classify(
                np.asarray(im.convert("RGB")),
                a.mode,
                views=a.views is not None,
                projector=a.projector,
            )
        source = im.convert("RGB")
        ans["original_size"] = original
        ans["input_size"] = im.size
    views = ans.pop("views", [])
    auto_mask = ans.pop("projection_mask", None)
    out = json.dumps(ans, indent=2, allow_nan=False)
    if a.views:
        a.views.mkdir(exist_ok=True, parents=True)
        if auto_mask is not None:
            Image.fromarray(255 * auto_mask).save(a.views / "foreground.png")
        for name, m in zip(("observed", "completion", "minus35", "plus35"), views):
            Image.fromarray(m * 255).save(a.views / (name + ".png"))
        draw = ImageDraw.Draw(source)
        for item in ans.get("selected", []):
            draw.rectangle(
                item["box"],
                outline={6: "#88c8ff", 12: "#efb53c", 18: "#1ed9b3"}[item["S"]],
                width=2,
            )
        for c in ans.get("projection", {}).get("candidates", [])[:1]:
            for pt in c["mirrors"]:
                x, y = pt["xy"]
                if pt.get("size") is not None:
                    w, h = pt["size"]
                    draw.rectangle(
                        (x - w / 2, y - h / 2, x + w / 2, y + h / 2),
                        outline="#ed4567",
                        width=1,
                    )
                draw.ellipse((x - 4, y - 4, x + 4, y + 4), outline="#ed4567", width=2)
        source.save(a.views / "hypotheses.png")
        (a.views / "trace.json").write_text(out + "\n")
    print(out)


if __name__ == "__main__":
    main()
