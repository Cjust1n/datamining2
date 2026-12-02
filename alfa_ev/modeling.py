"""Recording-level splitting, model definitions, grouped cross-validation and calibration.

Model families: Logistic Regression, KNN, ANN (MLP), GRU (NumPy, see ``neural.py``), K-Means cluster fault rate, FP-Growth class-association
rules and GSP sequential-pattern rules (see ``patterns.py``).
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import neural as NN
from . import patterns as P

SEED = 42


def coarse_type(fault_type: str) -> str:
    if fault_type == "no_fault":
        return "no_fault"
    if fault_type == "engine":
        return "engine"
    return "control_surface"


def recording_split(seq_table: pd.DataFrame, test_size: float = 1 / 3, seed: int = SEED,
                    min_test: dict | None = None) -> tuple[set, set]:
    """Split *recordings* (not rows, not sequences) into train and test.

    Uses StratifiedGroupKFold at sequence level (groups = recording_id, strata = coarse
    fault type) and takes the first fold whose test part contains at least ``min_test``
    sequences of each coarse type. Deterministic for a given seed.
    """
    min_test = min_test or {"no_fault": 2, "engine": 2, "control_surface": 2}
    t = seq_table[seq_table["has_ground_truth"]].reset_index(drop=True)
    y = t["fault_type"].map(coarse_type)
    n_splits = max(2, int(round(1 / test_size)))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for _, te in sgkf.split(t, y, groups=t["recording_id"]):
        counts = y.iloc[te].value_counts()
        if all(counts.get(k, 0) >= v for k, v in min_test.items()):
            test_recs = set(t.loc[te, "recording_id"])
            train_recs = set(t["recording_id"]) - test_recs
            return train_recs, test_recs
    raise RuntimeError("No fold satisfies the minimum test composition; relax min_test")


def make_models(seed: int = SEED, n_jobs: int = -1, small: bool = False, n_features: int | None = None,
                n_lags: int = 0, feature_names: list[str] | None = None) -> dict:
    """Candidate pipelines. Everything is fitted inside the pipeline on the training folds.

    X holds the current-window features (first ``n_features`` columns) followed by ``n_lags``
    lag blocks (see ``patterns.add_lag_blocks``). Only the sequential-pattern model reads
    the lag blocks; the others select the current window. ``n_features=None`` means X is the
    current window only. ``small`` and ``n_jobs`` are kept for API compatibility.
    """
    sel = lambda: P.Block(n_features)  # noqa: E731
    return {
        "LogisticRegression": Pipeline([
            ("select", sel()),
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=5000, C=0.1,
                                       random_state=seed)),
        ]),
        "KNN": Pipeline([
            ("select", sel()),
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("clf", KNeighborsClassifier(n_neighbors=50, weights="distance")),
        ]),
        "ANN_MLP": Pipeline([
            ("select", sel()),
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            # early stopping is off: its internal validation split is row-random and would mix
            # windows of the same flight; the number of iterations is fixed instead.
            ("clf", MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-2, max_iter=200,
                                  early_stopping=False, random_state=seed)),
        ]),
        "GRU": Pipeline([
            ("select", P.Block(None)),
            ("clf", NN.GRUClassifier(n_lags=n_lags, n_features=n_features, hidden=32, epochs=30,
                                     seed=seed)),
        ]),
        "KMeansClusterRate": Pipeline([
            ("select", sel()),
            ("clf", P.ClusterRateClassifier(n_clusters=8, seed=seed)),
        ]),
        "FPGrowthRules": Pipeline([
            ("select", sel()),
            ("clf", P.FrequentPatternClassifier(n_clusters=8, top_k=10, min_support=0.1, miner="fpgrowth",
                                                feature_names=feature_names, seed=seed)),
        ]),
        "GSPSequenceRules": Pipeline([
            ("select", P.Block(None)),
            ("clf", P.SequentialPatternClassifier(n_clusters=8, n_lags=n_lags, n_features=n_features,
                                                  min_support=0.1, seed=seed)),
        ]),
    }


def param_grids(small: bool = False) -> dict:
    if small:
        return {
            "LogisticRegression": {"clf__C": [0.01, 0.1]},
            "KNN": {"clf__n_neighbors": [25]},
            "ANN_MLP": {"clf__alpha": [1e-2]},
            "GRU": {"clf__hidden": [16], "clf__epochs": [10]},
            "KMeansClusterRate": {"clf__n_clusters": [4, 8]},
            "FPGrowthRules": {"clf__min_support": [0.1]},
            "GSPSequenceRules": {"clf__min_support": [0.1]},
        }
    return {
        "LogisticRegression": {"clf__C": [0.001, 0.01, 0.1, 1.0]},
        "KNN": {"clf__n_neighbors": [15, 50, 150], "clf__weights": ["uniform", "distance"]},
        "ANN_MLP": {"clf__hidden_layer_sizes": [(32,), (64, 32)], "clf__alpha": [1e-2, 1.0]},
        "GRU": {"clf__hidden": [16, 32], "clf__l2": [1e-4, 1e-2]},
        "KMeansClusterRate": {"clf__n_clusters": [4, 8, 16, 32]},
        "FPGrowthRules": {"clf__n_clusters": [8, 16], "clf__top_k": [10, 20],
                          "clf__min_support": [0.05, 0.15]},
        "GSPSequenceRules": {"clf__n_clusters": [8, 16, 32], "clf__min_support": [0.05, 0.15]},
    }


def grouped_folds(y, groups, n_splits: int = 5, seed: int = SEED):
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(sgkf.split(np.zeros(len(y)), y, groups=groups))


def oof_predict(model, X, y, folds) -> np.ndarray:
    """Out-of-fold probabilities; each fold's model never sees its validation recordings."""
    oof = np.full(len(y), np.nan)
    for tr, va in folds:
        m = clone(model).fit(X[tr], y[tr])
        oof[va] = m.predict_proba(X[va])[:, 1]
    if np.isnan(oof).any():
        raise RuntimeError("Some rows received no out-of-fold prediction")
    return oof


def score_ranking(y, s) -> dict:
    """Ranking metrics for any score (need not be a probability)."""
    return {"pr_auc": average_precision_score(y, s), "roc_auc": roc_auc_score(y, s)}


def score_probs(y, p) -> dict:
    y = np.asarray(y)
    return {
        "pr_auc": average_precision_score(y, p),
        "roc_auc": roc_auc_score(y, p),
        "brier": brier_score_loss(y, p),
        "prevalence": float(np.mean(y)),
    }


def tune(models: dict, grids: dict, X, y, folds) -> tuple[pd.DataFrame, dict, dict]:
    """Grid search on grouped folds (training recordings only), scored by PR-AUC.

    Returns (results table, best estimator per family, OOF predictions of each best).
    """
    rows, best, best_oof = [], {}, {}
    for name, base in models.items():
        grid = grids.get(name, {})
        keys = list(grid)
        combos = list(itertools.product(*[grid[k] for k in keys])) or [()]
        best_score = -np.inf
        for combo in combos:
            params = dict(zip(keys, combo))
            model = clone(base).set_params(**params)
            oof = oof_predict(model, X, y, folds)
            s = score_probs(y, oof)
            rows.append({"model": name, "params": params, **s})
            if s["pr_auc"] > best_score:
                best_score, best[name], best_oof[name] = s["pr_auc"], model, oof
    return pd.DataFrame(rows), best, best_oof


class Calibrator:
    """Post-hoc calibration fitted on out-of-fold scores of the training recordings.

    method='sigmoid' : Platt scaling on the logit of the raw score
    method='isotonic': isotonic regression (more flexible, needs more data)
    method='none'    : identity
    """

    def __init__(self, method: str = "sigmoid"):
        if method not in {"sigmoid", "isotonic", "none"}:
            raise ValueError(method)
        self.method = method

    @staticmethod
    def _logit(p):
        p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p)).reshape(-1, 1)

    def fit(self, scores, y):
        if self.method == "sigmoid":
            self.model_ = LogisticRegression(C=1e6, max_iter=1000).fit(self._logit(scores), y)
        elif self.method == "isotonic":
            self.model_ = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(scores, y)
        return self

    def transform(self, scores):
        if self.method == "sigmoid":
            return self.model_.predict_proba(self._logit(scores))[:, 1]
        if self.method == "isotonic":
            return self.model_.predict(np.asarray(scores, float))
        return np.asarray(scores, float)


def crossfit_calibration_brier(oof_scores, y, folds, methods=("none", "sigmoid", "isotonic")) -> dict:
    """Honest validation Brier score of each calibration method.

    The OOF scores of fold j are calibrated with a calibrator fitted on the OOF scores of
    the *other* folds, so no calibrator is evaluated on the rows it was fitted on.
    The test set is not used.
    """
    y = np.asarray(y)
    out = {}
    for m in methods:
        p = np.full(len(y), np.nan)
        for _, va in folds:
            tr = np.setdiff1d(np.arange(len(y)), va)
            p[va] = Calibrator(m).fit(oof_scores[tr], y[tr]).transform(oof_scores[va])
        out[m] = brier_score_loss(y, p)
    return out


class FaultProbabilityModel:
    """Fitted pipeline + calibrator + the training prevalence it is calibrated to."""

    def __init__(self, pipeline, calibrator: Calibrator, feature_names: list[str],
                 train_prevalence: float):
        self.pipeline = pipeline
        self.calibrator = calibrator
        self.feature_names = list(feature_names)
        self.train_prevalence = float(train_prevalence)

    def raw_proba(self, X) -> np.ndarray:
        return self.pipeline.predict_proba(X)[:, 1]

    def predict_proba(self, X) -> np.ndarray:
        """Calibrated P(fault active | window), at the ALFA training prevalence."""
        return self.calibrator.transform(self.raw_proba(X))
