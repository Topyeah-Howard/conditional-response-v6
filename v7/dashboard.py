"""Build a portable HTML comparison with embedded data and example projections."""

from report import read, NAMES
import json, base64
from pathlib import Path


def build():
    payload = dict(metrics=read("metrics"), grid=read("grid"), names=NAMES)
    page = Path("dashboard.in").read_text().replace("PAYLOAD", json.dumps(payload))
    for name in ["observed", "completion", "minus35", "plus35"]:
        png = Path("demo", name + ".png")
        page = page.replace(
            "IMAGE_" + name, base64.b64encode(png.read_bytes()).decode()
        )
    Path("comparison.html").write_text(page)


if __name__ == "__main__":
    build()
