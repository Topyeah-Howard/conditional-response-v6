"""Predict a vehicle label from RGB or infer plausible viewpoints from a white-on-black silhouette."""

import argparse, json
from pathlib import Path
import numpy as np
from PIL import Image
from model import Engine
from signals import geo, Inverse, features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument(
        "--mode",
        choices=[
            "v6",
            "shape",
            "coarse",
            "visual",
            "full",
            "adaptive",
            "forced",
            "s_4",
            "s_6",
            "s_8",
            "s_12",
            "s_16",
            "s_24",
            "s_32",
        ],
        default="adaptive",
    )
    parser.add_argument("--train-size", choices=[200, 600], type=int, default=600)
    parser.add_argument("--mask-only", action="store_true")
    parser.add_argument(
        "--views",
        type=Path,
        help="Directory for normalized observed, completed and two alternate silhouettes",
    )
    a = parser.parse_args()
    with Image.open(a.image) as im:
        im.thumbnail((512, 512), Image.Resampling.LANCZOS)
        if a.mask_only:
            mask = np.asarray(im.convert("L")) > 127
            try:
                _, ans = geo(Inverse(), features(mask), True)
            except ValueError as ex:
                ans = {"geometry": "UNRESOLVED", "reason": str(ex)}
        else:
            ans = Engine(a.train_size).predict(
                np.asarray(im.convert("RGB")), a.mode, views=a.views is not None
            )
    views = ans.pop("views", [])
    if a.views and views:
        a.views.mkdir(exist_ok=True, parents=True)
        for k, m in zip(("observed", "completion", "minus35", "plus35"), views):
            Image.fromarray(m * 255).save(a.views / (k + ".png"))
    print(json.dumps(ans, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
