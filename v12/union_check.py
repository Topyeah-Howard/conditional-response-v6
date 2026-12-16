"""Audit extra components against the same single annotated target on real pictures."""

from attention import Attention
from data12 import TEST, pair
from metrics import save, iou
from summarize import read


def main():
    rows = []
    prior = {
        r["key"]: float(r["iou"]) for r in read("still") if r["method"] == "adaptive"
    }
    net = Attention()
    for r in TEST:
        im, m = pair(r)
        net.reset()
        a = net(im)
        b = net.multiple()
        assert abs(iou(a, m) - prior[r["id"]]) < 1e-8
        rows.append(
            dict(
                key=r["id"],
                group=r["part"],
                single=iou(a, m),
                union=iou(b, m),
                area_added=(a != b).mean(),
            )
        )
    save("union", rows)


if __name__ == "__main__":
    main()
