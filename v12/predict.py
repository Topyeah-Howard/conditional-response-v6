"""Image sequences in chronological order. Outputs use the original pixel frame."""

from pathlib import Path
import argparse, json
import numpy as np, cv2
from attention import Attention, expand


def overlay(rgb, net, m):
    light = expand(net.maps["selected"])
    a = (
        cv2.resize(
            light.astype("uint8"), rgb.shape[1::-1], interpolation=cv2.INTER_NEAREST
        )
        > 0
    )
    img = rgb.copy()
    img[a] = 0.60 * img[a] + 0.40 * np.array([255, 176, 41])
    contours, _ = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(
        img, contours, -1, (17, 255, 200), max(1, round(min(m.shape) / 240))
    )
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", default="predictions")
    ap.add_argument(
        "--policy",
        choices=["adaptive", "uniform", "dense", "coarse"],
        default="adaptive",
    )
    ap.add_argument("--budget", type=float, default=0.25)
    ap.add_argument(
        "--multiple",
        action="store_true",
        help="Also save a union of plausible foreground components",
    )
    ap.add_argument("--independent", action="store_true")
    ap.add_argument(
        "--project",
        action="store_true",
        help="Request vehicle-specific V11 mirror hypotheses",
    )
    a = ap.parse_args()
    root = Path(a.out)
    root.mkdir(parents=True, exist_ok=True)
    net = Attention(a.policy, a.budget)
    if a.project:
        from joint import Joint

        model = Joint()
    for i, f in enumerate(a.files):
        bgr = cv2.imread(f)
        if bgr is None:
            raise ValueError(f)
        im = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if a.independent:
            net.reset()
        m = net(im)
        if a.multiple and not cv2.imwrite(
            str(root / f"{i:04}_multiple.png"), net.multiple() * 255
        ):
            raise OSError(root)
        trace = dict(
            file=str(f),
            policy=a.policy,
            **net.trace,
            selected_tiles=np.argwhere(net.maps["selected"]).tolist(),
        )
        if a.project:
            try:
                trace["vehicle_projection"] = model.infer(m, im)
            except ValueError:
                trace["vehicle_projection"] = None
        for key, pic in [
            ("mask", m * 255),
            ("attention", overlay(im, net, m)[:, :, ::-1]),
        ]:
            if not cv2.imwrite(str(root / f"{i:04}_{key}.png"), pic):
                raise OSError(root)
        (root / f"{i:04}.json").write_text(json.dumps(trace, indent=2))
        print(f"{i:04}  {trace['count']}/256 updated  {trace['cached']} cached  {f}")


if __name__ == "__main__":
    main()
