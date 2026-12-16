"""Array representation for a compact decision forest."""

import numpy as np


def index_model(model, path):
    # Store only split rules and class histograms; no example vectors.
    roots = []
    branches = []
    probs = []
    offset = 0
    count = 0
    for tree in model.estimators_:
        z = tree.tree_
        roots.append(offset)
        leaf = z.children_left < 0
        ix = np.full(len(leaf), -1)
        ix[leaf] = np.arange(leaf.sum()) + count
        branches.append(
            np.c_[
                z.feature,
                np.floor(z.threshold),
                z.children_left + offset,
                z.children_right + offset,
                ix,
            ].astype("int32")
        )
        p = z.value[leaf, 0]
        probs.append((p / p.sum(1, keepdims=True)).astype("float32"))
        offset += len(leaf)
        count += leaf.sum()
    np.savez_compressed(
        path,
        roots=roots,
        rules=np.vstack(branches),
        prob=np.vstack(probs),
        depth=model.max_depth,
    )


class Index:
    def __init__(self, path):
        with np.load(path) as d:
            self.roots = d["roots"]
            self.rules = d["rules"]
            self.prob = d["prob"]
            self.depth = int(d["depth"])
