"""Clustering of flight-state windows and pattern-mining classifiers.

Three sklearn-compatible classifiers, all fitted on training folds only:

ClusterRateClassifier
    K-Means on the current window (median imputation, scaling, PCA). The fault
    probability of a window is the (Laplace-smoothed) fault rate of its cluster.

FrequentPatternClassifier  (frequent pattern mining, FP-Growth or Apriori)
    Every decision window becomes a *transaction* of items: its K-Means state
    ("state=C3") and the tertile bin of the most informative features
    ("roll_res__absmean3s=hi"). Frequent itemsets are mined in the fault-active
    transactions with FP-Growth (or Apriori, same result), and each itemset X becomes
    a class-association rule X -> FAULT with confidence P(fault | X) measured on all
    training transactions. A window's score is the confidence of the strongest rule it
    matches.

SequentialPatternClassifier  (sequential pattern mining, Apriori-based GSP)
    Every decision window becomes a *sequence* of K-Means states of the current and
    the previous ``n_lags`` decision steps (oldest first). Frequent subsequences are
    mined in the fault-active sequences with GSP (the Apriori principle applied to
    sequences), and scored like the frequent-pattern rules.

All inputs are causal: the lag blocks hold the features of *earlier* decision steps
of the same sequence (see ``add_lag_blocks``).
"""
from __future__ import annotations

import math
import time
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42


# ---------------------------------------------------------------------------- inputs
def lag_name(name: str, j: int) -> str:
    return f"{name}@lag{j}"


def add_lag_blocks(frame: pd.DataFrame, names: list[str], n_lags: int) -> tuple[pd.DataFrame, list[str]]:
    """Append copies of ``names`` taken from the j-th previous decision row of the same sequence.

    ``frame`` must hold decision rows in time order within each sequence. Rows without
    j earlier decision steps get NaN. Lag j therefore uses data up to t - j*step only.
    """
    if n_lags <= 0:
        return frame, []
    t_ok = frame.groupby("sequence", sort=False)["t"].apply(lambda s: s.is_monotonic_increasing)
    if not t_ok.all():
        raise ValueError("decision rows must be time-ordered within each sequence")
    g = frame.groupby("sequence", sort=False)[names]
    blocks = []
    for j in range(1, n_lags + 1):
        b = g.shift(j)
        b.columns = [lag_name(n, j) for n in names]
        blocks.append(b)
    lag_cols = [c for b in blocks for c in b.columns]
    return pd.concat([frame] + blocks, axis=1), lag_cols


class Block(BaseEstimator, TransformerMixin):
    """Keep the first ``n_features`` columns (the current window); None keeps all."""

    def __init__(self, n_features=None):
        self.n_features = n_features

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return X if self.n_features is None else X[:, : self.n_features]


# ---------------------------------------------------------------------------- clustering
class StateEncoder:
    """Median imputation -> scaling -> PCA -> K-Means. Rows that are entirely NaN get state -1."""

    def __init__(self, n_clusters: int = 8, n_components: int = 10, seed: int = SEED):
        self.n_clusters = n_clusters
        self.n_components = n_components
        self.seed = seed

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        ok = ~np.isnan(X).all(1)
        nc = int(min(self.n_components, X.shape[1], ok.sum()))
        self.pre_ = Pipeline([
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler()),
            ("pca", PCA(n_components=nc, random_state=self.seed)),
        ]).fit(X[ok])
        self.km_ = KMeans(n_clusters=self.n_clusters, n_init=4, random_state=self.seed).fit(
            self.pre_.transform(X[ok]))
        return self

    def embed(self, X):
        return self.pre_.transform(np.asarray(X, dtype=float))

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        s = np.full(len(X), -1, dtype=int)
        ok = ~np.isnan(X).all(1)
        if ok.any():
            s[ok] = self.km_.predict(self.pre_.transform(X[ok]))
        return s


def _laplace(pos, n):
    return (pos + 1.0) / (n + 2.0)


class ClusterRateClassifier(BaseEstimator, ClassifierMixin):
    """P(fault | window) = smoothed fault rate of the window's K-Means cluster."""

    def __init__(self, n_clusters: int = 8, n_components: int = 10, seed: int = SEED):
        self.n_clusters = n_clusters
        self.n_components = n_components
        self.seed = seed

    def fit(self, X, y):
        y = np.asarray(y).astype(int)
        self.classes_ = np.array([0, 1])
        self.enc_ = StateEncoder(self.n_clusters, self.n_components, self.seed).fit(X)
        s = self.enc_.predict(X)
        self.rate_ = np.array([_laplace(y[s == c].sum(), (s == c).sum()) for c in range(self.n_clusters)])
        self.prior_ = float(y.mean())
        return self

    def predict_proba(self, X):
        s = self.enc_.predict(X)
        p = np.where(s >= 0, self.rate_[np.clip(s, 0, None)], self.prior_)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


# ---------------------------------------------------------------------------- rule scoring
def _build_rules(patterns, match_fn, y, max_rules):
    """Class-association rules pattern -> FAULT, kept when confidence exceeds the prior."""
    prior = y.mean()
    rows = []
    for pat in patterns:
        m = match_fn(pat)
        n_x = int(m.sum())
        n_fx = int((m & (y == 1)).sum())
        conf = _laplace(n_fx, n_x)
        if conf > prior:
            rows.append((pat, n_x, n_fx, conf))
    rows.sort(key=lambda r: (-r[3], -r[1], len(r[0])))
    return rows[:max_rules]


def _score(rules, match_fn, n, default):
    """Score = confidence of the strongest matching rule (rules are sorted by confidence)."""
    s = np.full(n, np.nan)
    for pat, _, _, conf in rules:
        free = np.isnan(s)
        if not free.any():
            break
        s[free & match_fn(pat)] = conf
    s[np.isnan(s)] = default
    return s


def _default_rate(rules, match_fn, y):
    covered = np.zeros(len(y), bool)
    for pat, *_ in rules:
        covered |= match_fn(pat)
    return _laplace(y[~covered].sum(), (~covered).sum())


# ---------------------------------------------------------------------------- frequent patterns
def mine_frequent_itemsets(T: np.ndarray, min_support: float, max_len: int, miner: str = "fpgrowth"):
    """Frequent itemsets of a boolean transaction matrix with mlxtend (column indices as items)."""
    from mlxtend.frequent_patterns import apriori, fpgrowth

    fn = {"fpgrowth": fpgrowth, "apriori": apriori}[miner]
    df = pd.DataFrame(np.asarray(T, bool))
    return fn(df, min_support=min_support, max_len=max_len, use_colnames=False)


class FrequentPatternClassifier(BaseEstimator, ClassifierMixin):
    """Class-association rules from frequent itemsets (FP-Growth or Apriori)."""

    def __init__(self, n_clusters: int = 8, top_k: int = 10, n_bins: int = 3, min_support: float = 0.1,
                 max_len: int = 3, max_rules: int = 2000, miner: str = "fpgrowth",
                 feature_names=None, n_components: int = 10, seed: int = SEED):
        self.n_clusters = n_clusters
        self.top_k = top_k
        self.n_bins = n_bins
        self.min_support = min_support
        self.max_len = max_len
        self.max_rules = max_rules
        self.miner = miner
        self.feature_names = feature_names
        self.n_components = n_components
        self.seed = seed

    # items -------------------------------------------------------------
    def _fit_items(self, X, y):
        Xf = np.where(np.isnan(X), np.nanmedian(X, axis=0), X)
        strength = np.zeros(X.shape[1])
        for j in range(X.shape[1]):
            col = Xf[:, j]
            if np.isfinite(col).all() and np.nanstd(col) > 0:
                strength[j] = abs(roc_auc_score(y, col) - 0.5)
        self.selected_ = np.argsort(-strength)[: self.top_k]
        qs = np.linspace(0, 1, self.n_bins + 1)[1:-1]
        self.edges_ = [np.nanquantile(X[:, j], qs) for j in self.selected_]
        names = self.feature_names or [f"f{j}" for j in range(X.shape[1])]
        labels = ["lo", "mid", "hi"] if self.n_bins == 3 else [f"q{b + 1}" for b in range(self.n_bins)]
        self.item_names_ = [f"{names[j]}={labels[b]}" for j in self.selected_ for b in range(self.n_bins)]
        self.item_names_ += [f"state=C{c}" for c in range(self.n_clusters)]

    def transactions(self, X):
        X = np.asarray(X, dtype=float)
        T = np.zeros((len(X), len(self.item_names_)), bool)
        for i, (j, e) in enumerate(zip(self.selected_, self.edges_)):
            x = X[:, j]
            b = np.searchsorted(e, x, side="right")
            ok = ~np.isnan(x)
            T[np.where(ok)[0], i * self.n_bins + b[ok]] = True
        s = self.enc_.predict(X)
        base = len(self.selected_) * self.n_bins
        T[np.where(s >= 0)[0], base + s[s >= 0]] = True
        return T

    # fit / predict -----------------------------------------------------
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).astype(int)
        self.classes_ = np.array([0, 1])
        self.enc_ = StateEncoder(self.n_clusters, self.n_components, self.seed).fit(X)
        self._fit_items(X, y)
        T = self.transactions(X)
        t0 = time.perf_counter()
        fi = mine_frequent_itemsets(T[y == 1], self.min_support, self.max_len, self.miner)
        self.mine_time_s_ = time.perf_counter() - t0
        self.n_itemsets_ = len(fi)
        patterns = [tuple(sorted(s)) for s in fi["itemsets"]]
        match = lambda pat: T[:, list(pat)].all(1)  # noqa: E731
        self.rules_ = _build_rules(patterns, match, y, self.max_rules)
        self.default_ = _default_rate(self.rules_, match, y)
        return self

    def predict_proba(self, X):
        T = self.transactions(X)
        p = _score(self.rules_, lambda pat: T[:, list(pat)].all(1), len(T), self.default_)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    def rules_table(self, n: int = 10) -> pd.DataFrame:
        return pd.DataFrame([{"rule": " & ".join(self.item_names_[i] for i in pat) + " -> FAULT",
                              "windows": n_x, "fault_windows": n_fx, "confidence": conf}
                             for pat, n_x, n_fx, conf in self.rules_[:n]])


# ---------------------------------------------------------------------------- sequential patterns
def contains_subsequence(S: np.ndarray, pattern) -> np.ndarray:
    """Rows of S (n x T, -1 = missing) that contain ``pattern`` in order, gaps allowed."""
    n, T = S.shape
    idx = np.arange(T)[None, :]
    pos = np.full(n, -1)
    ok = np.ones(n, bool)
    for e in pattern:
        m = (S == e) & (idx > pos[:, None])
        found = m.any(1)
        ok &= found
        pos = np.where(found, m.argmax(1), T)
    return ok


def gsp(S: np.ndarray, min_support: float, max_len: int) -> dict:
    """GSP (Generalized Sequential Patterns): Apriori-style level-wise sequential mining.

    Elements are single states. Candidates of length k+1 join two frequent k-patterns
    p, q with p[1:] == q[:-1]; a candidate is pruned unless every subsequence obtained by
    deleting one element is frequent (Apriori property). Returns {pattern: support count}.
    """
    S = np.asarray(S)
    min_count = max(1, math.ceil(min_support * len(S)))
    freq, level = {}, []
    for a in sorted(set(np.unique(S).tolist()) - {-1}):
        c = int(contains_subsequence(S, (a,)).sum())
        if c >= min_count:
            freq[(a,)] = c
            level.append((a,))
    k = 1
    while level and k < max_len:
        level_set = set(level)
        by_prefix = defaultdict(list)
        for q in level:
            by_prefix[q[:-1]].append(q)
        cands = set()
        for p in level:
            for q in by_prefix.get(p[1:], []):
                c = p + (q[-1],)
                if all(c[:i] + c[i + 1:] in level_set for i in range(len(c))):
                    cands.add(c)
        level = []
        for c in sorted(cands):
            cnt = int(contains_subsequence(S, c).sum())
            if cnt >= min_count:
                freq[c] = cnt
                level.append(c)
        k += 1
    return freq


class SequentialPatternClassifier(BaseEstimator, ClassifierMixin):
    """Class-association rules from frequent state subsequences (GSP)."""

    def __init__(self, n_clusters: int = 8, n_lags: int = 5, n_features=None, min_support: float = 0.1,
                 max_len: int = 4, max_rules: int = 2000, n_components: int = 10, seed: int = SEED):
        self.n_clusters = n_clusters
        self.n_lags = n_lags
        self.n_features = n_features
        self.min_support = min_support
        self.max_len = max_len
        self.max_rules = max_rules
        self.n_components = n_components
        self.seed = seed

    def _nf(self, X):
        return self.n_features or X.shape[1] // (self.n_lags + 1)

    def sequences(self, X):
        """State sequence per row, oldest step first, current window last."""
        X = np.asarray(X, dtype=float)
        nf = self._nf(X)
        cols = [self.enc_.predict(X[:, nf * j: nf * (j + 1)]) for j in range(self.n_lags, -1, -1)]
        return np.column_stack(cols)

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).astype(int)
        nf = self._nf(X)
        if X.shape[1] < nf * (self.n_lags + 1):
            raise ValueError("X lacks the lag blocks required by n_lags")
        self.classes_ = np.array([0, 1])
        self.enc_ = StateEncoder(self.n_clusters, self.n_components, self.seed).fit(X[:, :nf])
        S = self.sequences(X)
        t0 = time.perf_counter()
        freq = gsp(S[y == 1], self.min_support, self.max_len)
        self.mine_time_s_ = time.perf_counter() - t0
        self.n_patterns_ = len(freq)
        match = lambda pat: contains_subsequence(S, pat)  # noqa: E731
        self.rules_ = _build_rules(list(freq), match, y, self.max_rules)
        self.default_ = _default_rate(self.rules_, match, y)
        return self

    def predict_proba(self, X):
        S = self.sequences(X)
        p = _score(self.rules_, lambda pat: contains_subsequence(S, pat), len(S), self.default_)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    def rules_table(self, n: int = 10) -> pd.DataFrame:
        return pd.DataFrame([{"rule": "<" + ", ".join(f"C{c}" for c in pat) + "> -> FAULT",
                              "windows": n_x, "fault_windows": n_fx, "confidence": conf}
                             for pat, n_x, n_fx, conf in self.rules_[:n]])
