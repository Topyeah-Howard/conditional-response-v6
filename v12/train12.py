from data12 import *
from sensors import *
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def fit(name, X, Y, n):
    x = np.concatenate(X)
    y = np.concatenate(Y)
    mu = x.mean(0, dtype=np.float64).astype("f")
    inv = 1 / np.maximum(x.std(0, dtype=np.float64).astype("f"), 1e-4)
    net = MLPClassifier(
        hidden_layer_sizes=(40, 20),
        batch_size=512,
        random_state=512,
        max_iter=n,
        learning_rate_init=0.002,
        tol=1.0e-6,
    )
    net.fit(np.clip((x - mu) * inv, -6, 6), y)
    d = dict(mu=mu, inv=inv)
    for i, (w, b) in enumerate(zip(net.coefs_, net.intercepts_)):
        d["w" + str(i)] = w
        d["b" + str(i)] = b
    np.savez(name, **d)
    print(name, x.shape, net.loss_, flush=True)


def first():
    rng = np.random.default_rng(123)
    X = []
    Y = []
    A = []
    B = []
    for im, m in synthetic():
        _, _, xx, sig = sense(im)
        k = rng.choice(len(xx), 320, replace=False)
        X.append(xx[k])
        Y.append(resize(m.astype("f"), 48).ravel()[k] > 0.5)
        A.append(sig)
        B.append(1)
    for r in TRAIN:
        A.append(scene_signature(resize(photo(r), N)))
        B.append(0)
    st = StandardScaler().fit(A)
    clf = LogisticRegression(C=4.0).fit(st.transform(A), B)
    w = clf.coef_[0] / st.scale_
    np.savez("gate.npz", w=w, b=clf.intercept_[0] - st.mean_ @ w)
    fit("render", X, Y, 12)


def second():
    from itertools import chain

    W = weights()
    rng = np.random.default_rng(321)
    X = []
    Y = []
    for im, m in chain(map(pair, TRAIN), synthetic()):
        a, p, _, d = coarse(sense(im), W)
        target = cv2.resize(m, (N, N), interpolation=cv2.INTER_NEAREST_EXACT)
        importance = (0.15 + 4 * p * (1 - p)).ravel().astype(float)
        idx = rng.choice(N * N, 240, p=importance / importance.sum(), replace=False)
        X.append(probes(a, p, idx, d))
        Y.append(target.ravel()[idx])
    fit("fine", X, Y, 14)


if __name__ == "__main__":
    first()
    second()
