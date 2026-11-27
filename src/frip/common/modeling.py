"""Reusable preprocessing and estimator adapters."""

from dataclasses import dataclass

import numpy as np
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier


def preprocessing(numeric, categorical=()):
    transformers = [
        ("num", Pipeline([
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler()),
        ]), list(numeric)),
    ]
    if categorical:
        transformers.append(("cat", Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="missing", keep_empty_features=True)),
            ("encode", OneHotEncoder(handle_unknown="ignore", max_categories=16, sparse_output=False)),
        ]), list(categorical)))
    return ColumnTransformer(transformers, verbose_feature_names_out=False)


def classifiers(y, seed: int, *, weighted: bool, fast: bool):
    rounds = 40 if fast else 180
    weight = float((y == 0).sum() / (y == 1).sum()) if weighted else 1.0
    return {
        "logistic_regression": LogisticRegression(max_iter=800),
        "random_forest": RandomForestClassifier(
            n_estimators=rounds, min_samples_leaf=4, n_jobs=2, random_state=seed,
            class_weight="balanced_subsample" if weighted else None,
        ),
        "xgboost": XGBClassifier(
            n_estimators=rounds, max_depth=4, learning_rate=0.08, n_jobs=2,
            tree_method="hist", random_state=seed, scale_pos_weight=weight,
        ),
    }


@dataclass
class AnomalyScorer:
    """Convert anomaly measures to percentiles of the fitting distribution."""

    kind: str
    seed: int
    fast: bool

    def fit(self, x, y=None):
        if self.kind == "isolation_forest":
            self.estimator = IsolationForest(
                n_estimators=40 if self.fast else 150, random_state=self.seed, n_jobs=2,
            )
        else:
            self.estimator = KMeans(n_clusters=min(8, len(x)), n_init=5, random_state=self.seed)
        self.estimator.fit(x)
        self.reference = np.sort(self._raw(x))
        return self

    def _raw(self, x):
        if self.kind == "isolation_forest":
            return -self.estimator.score_samples(x)
        return self.estimator.transform(x).min(axis=1)

    def predict_proba(self, x):
        rank = np.searchsorted(self.reference, self._raw(x), side="right") / len(self.reference)
        return np.column_stack((1 - rank, rank))
