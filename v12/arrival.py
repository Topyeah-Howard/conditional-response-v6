"""Swap the order of two stationary targets while keeping the final RGB identical."""

from data12 import *
from attention import Attention, expand
from metrics import save, iou


def scenes():
    pool = [(r, b) for r, _, b in samples("challenge") if r["view"] in (5, 17)]
    for k in range(18):
        rng = np.random.default_rng(416 + k)
        bg = cv2.resize(
            rng.integers(55, 233, (10, 12, 3), dtype="uint8"),
            (224, 224),
            interpolation=cv2.INTER_CUBIC,
        )
        bodies = []
        for i in range(2):
            r, (im, t) = pool[2 * ((k + 5 * i) % 18) + i]
            m = (t > 0).astype("uint8")
            x, y, w, h = cv2.boundingRect(m)
            scale = 95 / max(h, w)
            dw, dh = round(w * scale), round(h * scale)
            a = im[y : y + h, x : x + w]
            sl = np.s_[
                112 - dh // 2 : 112 - dh // 2 + dh,
                56 + i * 112 - dw // 2 : 56 + i * 112 - dw // 2 + dw,
            ]
            pic = bg.copy()
            mark = np.zeros(bg.shape[:2], np.uint8)
            mark[sl] = cv2.resize(
                m[y : y + h, x : x + w], (dw, dh), interpolation=cv2.INTER_NEAREST_EXACT
            )
            pic[sl] = cv2.resize(a, (dw, dh), interpolation=cv2.INTER_NEAREST_EXACT)
            pic[mark == 0] = bg[mark == 0]
            bodies.append((pic, mark))
        joint = np.where(bodies[0][1][:, :, None] > 0, bodies[0][0], bodies[1][0])
        for i in range(2):
            yield k, i, bodies[i][0], joint, bodies[i][1], bodies[1 - i][1]


def run():
    rows = []
    for mode in ["adaptive", "uniform", "fresh"]:
        net = Attention("adaptive" if mode == "fresh" else mode)
        for key, side, start, joint, old, new in scenes():
            net.reset()
            for _ in range(5):
                net(start)
            for t in range(3):
                if mode == "fresh":
                    net.reset()
                mask = net(joint)
                both = net.multiple()
                sel = expand(net.maps["selected"])
                rows.append(
                    dict(
                        key=key,
                        first=side,
                        mode=mode,
                        t=t,
                        tiles=net.trace["count"],
                        old_attention=sel[old > 0].mean(),
                        new_attention=sel[new > 0].mean(),
                        old_recall=mask[old > 0].mean(),
                        new_recall=mask[new > 0].mean(),
                        multi_old=both[old > 0].mean(),
                        multi_new=both[new > 0].mean(),
                        single_iou=iou(mask, old | new),
                        multi_iou=iou(both, old | new),
                        single_extra=mask[(old | new) == 0].mean(),
                        multi_extra=both[(old | new) == 0].mean(),
                    )
                )
    save("arrival", rows)


if __name__ == "__main__":
    run()
