"""GRU classifier in NumPy (forward pass, backpropagation through time, Adam).

PyTorch cannot be loaded on the development machine (blocked by Windows Application
Control), so the GRU is implemented directly. The gradient is verified against finite
differences in ``tests/test_smoke.py``.

Input: the decision row's current window plus ``n_lags`` lag blocks (see
``patterns.add_lag_blocks``), read as a sequence of ``n_lags + 1`` feature vectors,
oldest first. Every step uses only data at or before the decision time.

GRU step (h0 = 0):
    z_t = sigmoid(x_t Wz + h_{t-1} Uz + bz)            update gate
    r_t = sigmoid(x_t Wr + h_{t-1} Ur + br)            reset gate
    n_t = tanh(x_t Wn + r_t * (h_{t-1} Un) + bn)       candidate state
    h_t = (1 - z_t) * n_t + z_t * h_{t-1}
Output: p = sigmoid(h_T w + b). Loss: class-weighted binary cross-entropy + L2.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

SEED = 42
GATES = ("z", "r", "n")


def _sig(a):
    return 0.5 * (1.0 + np.tanh(0.5 * a))   # numerically stable sigmoid


def init_params(n_in: int, n_hidden: int, rng) -> dict:
    lim = np.sqrt(6.0 / (n_in + n_hidden))
    P = {}
    for g in GATES:
        P["W" + g] = rng.uniform(-lim, lim, (n_in, n_hidden))
        q, _ = np.linalg.qr(rng.normal(size=(n_hidden, n_hidden)))
        P["U" + g] = q
        P["b" + g] = np.zeros(n_hidden)
    P["bz"] += 1.0                       # start by keeping the previous state (common GRU practice)
    P["w"] = rng.normal(0, 1.0 / np.sqrt(n_hidden), n_hidden)
    P["b"] = np.zeros(1)
    return P


def forward(P: dict, X: np.ndarray):
    """X: (n, T, n_in). Returns logits (n,) and the cache for backprop."""
    n, T, _ = X.shape
    h = np.zeros((n, P["Uz"].shape[0]))
    cache = []
    for t in range(T):
        x = X[:, t]
        z = _sig(x @ P["Wz"] + h @ P["Uz"] + P["bz"])
        r = _sig(x @ P["Wr"] + h @ P["Ur"] + P["br"])
        hU = h @ P["Un"]
        c = np.tanh(x @ P["Wn"] + r * hU + P["bn"])
        h_new = (1 - z) * c + z * h
        cache.append((x, h, z, r, hU, c))
        h = h_new
    return h @ P["w"] + P["b"][0], (cache, h)


def loss_and_grad(P: dict, X, y, sw, l2: float):
    logit, (cache, hT) = forward(P, X)
    p = _sig(logit)
    eps = 1e-12
    W = sw.sum()
    loss = -(sw * (y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))).sum() / W
    loss += 0.5 * l2 * sum((P[k] ** 2).sum() for k in P if k[0] in "WU" or k == "w")
    G = {k: np.zeros_like(v) for k, v in P.items()}
    dlogit = sw * (p - y) / W
    G["w"] = hT.T @ dlogit
    G["b"] = np.array([dlogit.sum()])
    dh = np.outer(dlogit, P["w"])
    for x, h, z, r, hU, c in reversed(cache):
        dc = dh * (1 - z)
        dz = dh * (h - c)
        dh_prev = dh * z
        dac = dc * (1 - c ** 2)
        G["Wn"] += x.T @ dac
        G["bn"] += dac.sum(0)
        dr = dac * hU
        dhU = dac * r
        G["Un"] += h.T @ dhU
        dh_prev += dhU @ P["Un"].T
        daz = dz * z * (1 - z)
        G["Wz"] += x.T @ daz
        G["Uz"] += h.T @ daz
        G["bz"] += daz.sum(0)
        dh_prev += daz @ P["Uz"].T
        dar = dr * r * (1 - r)
        G["Wr"] += x.T @ dar
        G["Ur"] += h.T @ dar
        G["br"] += dar.sum(0)
        dh_prev += dar @ P["Ur"].T
        dh = dh_prev
    for k in P:
        if k[0] in "WU" or k == "w":
            G[k] += l2 * P[k]
    return loss, G


class GRUClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, n_lags: int = 5, n_features=None, hidden: int = 32, epochs: int = 30,
                 batch_size: int = 256, lr: float = 1e-3, l2: float = 1e-4, seed: int = SEED):
        self.n_lags = n_lags
        self.n_features = n_features
        self.hidden = hidden
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.l2 = l2
        self.seed = seed

    def _nf(self, X):
        return self.n_features or X.shape[1] // (self.n_lags + 1)

    def _seq(self, X):
        """(n, T, nf) standardised sequence, oldest step first; missing values -> 0 (= training mean)."""
        X = np.asarray(X, dtype=float)
        nf = self._nf(X)
        steps = []
        for j in range(self.n_lags, -1, -1):
            B = X[:, nf * j: nf * (j + 1)]
            miss = np.isnan(B)
            Z = (np.where(miss, self.median_, B) - self.mean_) / self.scale_
            Z[miss] = 0.0
            steps.append(np.clip(Z, -10, 10))
        return np.stack(steps, axis=1)

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).astype(float)
        nf = self._nf(X)
        if X.shape[1] < nf * (self.n_lags + 1):
            raise ValueError("X lacks the lag blocks required by n_lags")
        self.classes_ = np.array([0, 1])
        cur = X[:, :nf]
        imp = SimpleImputer(strategy="median", keep_empty_features=True).fit(cur)
        sc = StandardScaler().fit(imp.transform(cur))
        self.median_, self.mean_ = imp.statistics_, sc.mean_
        self.scale_ = np.where(sc.scale_ > 0, sc.scale_, 1.0)
        S = self._seq(X)
        rng = np.random.default_rng(self.seed)
        P = init_params(nf, self.hidden, rng)
        pos = y.mean()
        sw = np.where(y == 1, 0.5 / pos, 0.5 / (1 - pos))        # balanced class weights
        m = {k: np.zeros_like(v) for k, v in P.items()}
        v = {k: np.zeros_like(val) for k, val in P.items()}
        b1, b2, step = 0.9, 0.999, 0
        self.loss_curve_ = []
        for _ in range(self.epochs):
            order = rng.permutation(len(y))
            tot = 0.0
            for i in range(0, len(y), self.batch_size):
                idx = order[i: i + self.batch_size]
                loss, G = loss_and_grad(P, S[idx], y[idx], sw[idx], self.l2)
                tot += loss * len(idx)
                step += 1
                for k in P:
                    m[k] = b1 * m[k] + (1 - b1) * G[k]
                    v[k] = b2 * v[k] + (1 - b2) * G[k] ** 2
                    P[k] -= self.lr * (m[k] / (1 - b1 ** step)) / (np.sqrt(v[k] / (1 - b2 ** step)) + 1e-8)
            self.loss_curve_.append(tot / len(y))
        self.params_ = P
        return self

    def predict_proba(self, X):
        S = self._seq(X)
        out = []
        for i in range(0, len(S), 4096):
            logit, _ = forward(self.params_, S[i: i + 4096])
            out.append(_sig(logit))
        p = np.concatenate(out)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
