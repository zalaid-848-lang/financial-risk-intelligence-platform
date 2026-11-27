"""Anonymized credit-card transactions and chronological evaluation."""

import pandas as pd

from frip.common.data import DataError, binary, chronological_folds, number, require_columns
from frip.common.modeling import AnomalyScorer, classifiers

NAME = "fraud"
LABEL = "Class"
REQUIRED = ("Time", "Amount", *(f"V{i}" for i in range(1, 29)))
NUMERIC = REQUIRED
CATEGORICAL = ()
METRIC = "average_precision"
LIMITATION = (
    "Dataset spans a short historical card-transaction window. V1–V28 are anonymized source "
    "PCA features. Costs are scenario inputs. Risk scores are decision scores, and an Isolation "
    "Forest score is a percentile of its training reference."
)


def features(frame, history=None):
    if history is not None:
        raise DataError("Only AML uses transaction history.")
    require_columns(frame, REQUIRED)
    return pd.DataFrame({
        column: number(frame[column], required=column == "Time", nonnegative=column in ("Time", "Amount"))
        for column in REQUIRED
    })


def labels(frame):
    require_columns(frame, (LABEL,))
    return binary(frame[LABEL])


def split(frame, y, seed):
    return chronological_folds(number(frame["Time"], required=True, nonnegative=True))


def candidates(y, seed, fast):
    choices = classifiers(y, seed, weighted=True, fast=fast)
    return {
        "random_forest": choices["random_forest"],
        "xgboost": choices["xgboost"],
        "isolation_forest": AnomalyScorer("isolation_forest", seed, fast),
    }


def output(frame, scores, _):
    return pd.DataFrame({"time": frame["Time"], "amount": frame["Amount"], "risk_score": scores})
