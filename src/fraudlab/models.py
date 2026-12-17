"""Model factory and out-of-fold prediction helpers."""

from __future__ import annotations

import time
from typing import Callable

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier, LocalOutlierFactor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from .data import SEED


def logreg(C: float, l1_ratio: float = 0.0, balanced: bool = True, solver: str = "lbfgs") -> LogisticRegression:
    """Logistic regression. l1_ratio=0 is Ridge (L2), 1 is Lasso (L1); C=np.inf means no penalty."""
    return LogisticRegression(
        C=C,
        l1_ratio=l1_ratio if np.isfinite(C) else 0.0,
        solver=solver,
        class_weight="balanced" if balanced else None,
        max_iter=5000,
    )


class ColumnSubset(TransformerMixin, BaseEstimator):
    """Pick a fixed list of columns (stateless)."""

    def __init__(self, cols=()):
        self.cols = cols

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X[list(self.cols)]


def poly_logreg(cols, C: float = 0.001) -> object:
    return make_pipeline(
        ColumnSubset(tuple(cols)),
        PolynomialFeatures(degree=2, include_bias=False),
        StandardScaler(),
        logreg(C),
    )


class NoveltyScorer(ClassifierMixin, BaseEstimator):
    """Wrap an unsupervised detector so it looks like a classifier: `fit` ignores labels
    (IsolationForest) or uses only normal transactions (LOF novelty, i.e. semi-supervised);
    `predict_proba[:, 1]` returns an anomaly score (higher = more suspicious, not a probability)."""

    def __init__(self, kind: str = "iforest", max_normals: int = 60_000):
        self.kind = kind
        self.max_normals = max_normals

    def fit(self, X, y):
        X = np.asarray(X)
        self.classes_ = np.array([0, 1])
        if self.kind == "iforest":
            self.m_ = IsolationForest(n_estimators=300, random_state=SEED, n_jobs=-1).fit(X)
        else:
            rng = np.random.default_rng(SEED)
            normals = np.flatnonzero(np.asarray(y) == 0)
            pick = rng.choice(normals, min(self.max_normals, normals.size), replace=False)
            self.m_ = LocalOutlierFactor(n_neighbors=35, novelty=True, n_jobs=-1).fit(X[pick])
        return self

    def predict_proba(self, X):
        s = -self.m_.score_samples(np.asarray(X))
        return np.c_[-s, s]


def model_zoo(top10: list[str]) -> dict[str, Callable[[], object]]:
    """All models compared in the extended study. Values are zero-arg factories."""
    return {
        # the report's methods
        "LR balanced (Ridge C=0.001)": lambda: logreg(0.001),
        "Poly LR deg2 (top-10)": lambda: poly_logreg(top10),
        "kNN k=3 (full train)": lambda: KNeighborsClassifier(n_neighbors=3, n_jobs=-1),
        # extensions
        "LR unweighted (C=1)": lambda: logreg(1.0, balanced=False),
        "LR + SMOTE": lambda: ImbPipeline(
            [("smote", SMOTE(sampling_strategy=0.1, random_state=SEED)), ("lr", logreg(1.0, balanced=False))]
        ),
        "Random Forest": lambda: RandomForestClassifier(
            n_estimators=300, min_samples_leaf=1, max_features="sqrt", n_jobs=-1, random_state=SEED
        ),
        "HistGradientBoosting": lambda: HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=400, max_leaf_nodes=31, l2_regularization=1.0,
            early_stopping=False, random_state=SEED,
        ),
        "Isolation Forest (unsup.)": lambda: NoveltyScorer("iforest"),
        "LOF novelty (normals only)": lambda: NoveltyScorer("lof"),
    }


UNSUPERVISED = {"Isolation Forest (unsup.)", "LOF novelty (normals only)"}


def score(model, X) -> np.ndarray:
    return np.asarray(model.predict_proba(X))[:, 1]


def oof_and_test(make, X: pd.DataFrame, y: np.ndarray, X_test: pd.DataFrame, n_splits: int = 5):
    """Out-of-fold scores on the training set (for threshold selection without touching the
    test set) plus test scores from a model refit on all training data."""
    oof = np.zeros(len(X))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    for tr, va in skf.split(X, y):
        m = make().fit(X.iloc[tr], y[tr])
        oof[va] = score(m, X.iloc[va])
    t0 = time.perf_counter()
    final = make().fit(X, y)
    fit_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    test = score(final, X_test)
    pred_ms = (time.perf_counter() - t0) / len(X_test) * 1e3
    return oof, test, final, fit_s, pred_ms


__all__ = ["logreg", "poly_logreg", "model_zoo", "oof_and_test", "score", "clone", "UNSUPERVISED"]
