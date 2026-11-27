"""Threshold selection and holdout validation."""

import numpy as np
from sklearn.metrics import (
    auc, average_precision_score, brier_score_loss, confusion_matrix, f1_score,
    precision_recall_curve, precision_score, recall_score, roc_auc_score,
)

from frip.common.data import DataError


def require_two_classes(y, label):
    if y is not None and len(np.unique(y)) != 2:
        raise DataError(f"The {label} fold needs positive and negative examples.")


def threshold_for(y, scores, *, alert_fraction, costs=None):
    if y is None:
        return float(np.quantile(scores, 1 - alert_fraction, method="higher"))
    labels = np.asarray(y)
    order = np.argsort(-scores, kind="stable")
    ordered = scores[order]
    ends = np.flatnonzero(np.r_[ordered[:-1] != ordered[1:], True])
    tp = np.r_[0, np.cumsum(labels[order])[ends]]
    flagged = np.r_[0, ends + 1]
    fp = flagged - tp
    fn = labels.sum() - tp
    if costs is None:
        objective = 2 * tp / (flagged + labels.sum())
    else:
        objective = -(costs["false_positive"] * fp + costs["false_negative"] * fn)
    choices = np.r_[np.nextafter(ordered[0], np.inf), ordered[ends]]
    return float(choices[np.argmax(objective)])


def metrics(y, scores, threshold, *, probability=False, costs=None):
    flags = scores >= threshold
    result = {"rows": len(scores), "alerts": int(flags.sum()), "alert_rate": float(flags.mean())}
    if y is None:
        return result
    y = np.asarray(y)
    positives = int(y.sum())
    tn, fp, fn, tp = confusion_matrix(y, flags, labels=[0, 1]).ravel()
    k = min(100, len(scores))
    ranked = np.argsort(-scores, kind="stable")
    pr_auc = None
    if 0 < positives < len(y):
        precision, recall, _ = precision_recall_curve(y, scores)
        pr_auc = float(auc(recall, precision))
    result.update({
        "positive_rate": positives / len(y),
        "roc_auc": float(roc_auc_score(y, scores)) if len(np.unique(y)) == 2 else None,
        "average_precision": float(average_precision_score(y, scores)) if positives else None,
        "pr_auc": pr_auc,
        "precision": float(precision_score(y, flags, zero_division=0)),
        "recall": float(recall_score(y, flags, zero_division=0)),
        "f1": float(f1_score(y, flags, zero_division=0)),
        "precision_at_100": float(y[ranked[:k]].mean()),
        "precision_at_100_evaluated_count": k,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    })
    if probability:
        result["brier_score"] = float(brier_score_loss(y, scores))
    if costs:
        result["scenario_cost"] = float(costs["false_positive"] * fp + costs["false_negative"] * fn)
        result["no_alert_scenario_cost"] = float(costs["false_negative"] * positives)
    return result


def reliability(y, scores):
    groups = np.minimum((scores * 10).astype(int), 9)
    labels = np.asarray(y)
    return [
        {"bin": int(group), "rows": int(mask.sum()), "mean_pd": float(scores[mask].mean()),
         "observed_rate": float(labels[mask].mean())}
        for group in np.unique(groups) if (mask := groups == group).any()
    ]
