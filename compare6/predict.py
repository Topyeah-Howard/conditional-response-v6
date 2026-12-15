"""Run the V6 binary vehicle pipeline on one image, with no external weights."""

import argparse
from pathlib import Path
from PIL import Image
from measure import local


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument(
        "--model",
        default="mixed800",
        choices=["vehicle400", "mixed800", "vehicle400_matched", "mixed800_matched"],
    )
    args = parser.parse_args()
    with Image.open(args.image.resolve()) as source:
        pic = source.convert("RGB")
    pic.thumbnail((512, 512), Image.Resampling.LANCZOS)
    predict, _ = local(args.model)
    print(predict(pic)[0] or "undecided")


if __name__ == "__main__":
    main()
