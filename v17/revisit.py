"""Additional test on new seeds. Regions arrive in a different order and with noise."""

import numpy as np

from attention import Reading
from bench import initial, save
from simulation import N, trial


def key(frame):
    # Sixteen stable texture samples from the first exposure per crop.
    a = frame[:, 0, 1:12:3, 2:27:7].astype("f").reshape(len(frame), -1)
    a -= a.mean(1, keepdims=True)
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-6)


def align(reference, r):
    if reference.scene != r.scene or not reference.valid.all():
        raise ValueError("Unknown reference")
    sim = (
        key(reference.frames)
        @ key(np.where(r.valid[:, None, None, None, None], r.frames, 0)).T
    )
    i = sim.argmax(1)
    own = sim[np.arange(len(i)), i]
    margin = own - np.partition(sim, -2, axis=1)[:, -2]
    accepted = (
        r.valid[i]
        & (own > 0.78)
        & (margin > 0.12)
        & (sim.argmax(0)[i] == np.arange(len(i)))
    )
    out = np.zeros_like(r.frames)
    out[accepted] = r.frames[i[accepted]]
    return Reading(r.scene, r.stamp, r.times, r.velocity, out, accepted), i


def run():
    rows = []
    for seed in range(9100, 9124):
        s, roles, _, truth = trial(seed)
        m = initial(s)
        rng = np.random.default_rng(seed)
        hits = wrong = available = 0
        for r in s[2:-1]:
            order = rng.permutation(N)
            v = r.valid[order]
            data = np.clip(
                r.frames[order].astype(float) + rng.normal(0, 3, r.frames.shape) + 6,
                0,
                255,
            ).astype("uint8")
            noisy = Reading(r.scene, r.stamp, r.times, r.velocity, data, v)
            registered, k = align(s[0], noisy)
            available += int(v.sum())
            hits += int(registered.valid.sum())
            wrong += int((registered.valid & (order[k] != np.arange(N))).sum())
            m.observe(registered, 3)
        # Wrong location presented under the same scene hint.
        other = trial(seed + 100)[0][0]
        unrelated = Reading(
            s[0].scene, 14, other.times, other.velocity, other.frames, other.valid
        )
        false = int(align(s[0], unrelated)[0].valid.sum())
        q = s[-1]
        state = m.digest()
        args = (q.frames[:, :5], q.times, q.velocity, q.scene)
        guarded, net = m.expect(*args)
        unguarded, _ = m.expect(*args, guard=False)
        assert m.digest() == state
        y = q.frames[:, 5, 2:-2, 2:12].astype("f").reshape(N, -1, 3)
        err = np.abs(m.recall() - truth)
        row = dict(
            seed=seed,
            attempts=available,
            accepted=hits,
            misaligned=wrong,
            unrelated_accepted=false,
            changes=np.mean(err[roles == "change"] < 0.65),
            corrected=np.mean(err[roles == "error"] < 0.65),
        )
        for name, pred in [("guarded", guarded), ("raw", unguarded), ("network", net)]:
            mae = np.abs(pred - y).mean((1, 2))
            row[name + "_stale"] = mae[roles == "unseen"].mean()
            row[name + "_all"] = mae.mean()
        rows.append(row)
    save("revisit", rows)
    print(
        {k: round(float(np.mean([r[k] for r in rows])), 4) for k in list(rows[0])[1:]}
    )


if __name__ == "__main__":
    run()
