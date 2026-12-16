"""Generate a self-contained inspection page using synthetic frames only."""

import base64, json
from arrival import scenes
from attention import Attention
from predict import overlay
from summarize import read
import numpy as np, cv2
from pathlib import Path

assets = {}


def png(rgb):
    url = (
        "data:image/png;base64,"
        + base64.b64encode(
            cv2.imencode(".png", rgb[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 7])[1]
        ).decode()
    )
    return assets.setdefault(url, len(assets))


def main():
    cases = []
    for k, side, a, b, old, new in scenes():
        if k not in (0, 3, 7, 11):
            continue
        if not cases:
            for name, pic in [("before", a), ("after", b)]:
                cv2.imwrite(name + ".png", pic[:, :, ::-1])
        frames = []
        net = Attention()
        for i in range(8):
            im = a if i < 5 else b
            m = net(im)
            heat = cv2.applyColorMap(
                np.clip(net.maps["priority"] * 160, 0, 255).astype("uint8"),
                cv2.COLORMAP_INFERNO,
            )[:, :, ::-1]
            heat = cv2.resize(heat, (224, 224), interpolation=cv2.INTER_NEAREST)
            check = np.zeros_like(im) + [14, 27, 40]
            fg = (old + new if i >= 5 else old) > 0
            check[fg] = [246, 108, 99]
            check[m > 0] = [247, 182, 74]
            check[fg & (m > 0)] = [44, 205, 177]
            both = net.multiple()
            extra = check.copy()
            extra[(both > 0) & (m == 0) & fg] = [44, 205, 177]
            extra[(both > 0) & (m == 0) & ~fg] = [247, 182, 74]
            frames.append(
                dict(
                    extra=png(extra.astype("uint8")),
                    im=png(im),
                    heat=png(heat),
                    out=png(overlay(im, net, m)),
                    error=png(check.astype("uint8")),
                    **net.trace,
                )
            )
        cases.append(dict(key=k, side=side, frames=frames))
    data = json.dumps(dict(assets=list(assets), cases=cases, results=read("summary")))
    Path("attention.html").write_text(
        Path("viewer.in").read_text().replace("DATA_HERE", data)
    )


if __name__ == "__main__":
    main()
