"""Shared training and inference lifecycle across the three domains."""

from dataclasses import dataclass
from datetime import datetime, timezone
from uuid import uuid4

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator

from frip.aml import features as aml
from frip.aml.network import alert_network
from frip.common import evaluation, monitoring
from frip.common.data import DataError, profile
from frip.common.modeling import preprocessing
from frip.credit_risk import features as credit
from frip.fraud_detection import features as fraud

DOMAINS = {module.NAME: module for module in (credit, fraud, aml)}


@dataclass(frozen=True)
class TrainingOptions:
    source: str
    seed: int = 42
    fast: bool = False
    lgd: float = 0.45
    false_positive_cost: float = 5.0
    false_negative_cost: float = 100.0
    aml_alert_fraction: float = 0.02


def _scores(model, x):
    return model.predict_proba(x)[:, 1]


def _transformed(artifact, frame, history):
    return DOMAINS[artifact["domain"]].features(frame.reset_index(drop=True), history)


def predict(artifact, frame, history=None):
    frame = frame.reset_index(drop=True)
    features = _transformed(artifact, frame, history)
    scores = _scores(artifact["model"], artifact["preprocessor"].transform(features))
    output = DOMAINS[artifact["domain"]].output(frame, scores, artifact["lgd"])
    output["flagged"] = scores >= artifact["threshold"]
    return output


def monitor(artifact, frame, history=None):
    features = _transformed(artifact, frame, history)
    scores = _scores(artifact["model"], artifact["preprocessor"].transform(features))
    return {
        "domain": artifact["domain"], "version": artifact["version"],
        "scoring": evaluation.metrics(None, scores, artifact["threshold"]),
        "training_alert_rate": artifact["training_alert_rate"],
        "drift": monitoring.compare(artifact["drift_reference"], features),
    }


def explain(artifact, frame, history=None):
    import shap

    if len(frame) > 20:
        raise DataError("SHAP explanations accept up to 20 rows per request.")
    features = _transformed(artifact, frame, history)
    preprocessor = artifact["preprocessor"]
    x = preprocessor.transform(features)
    names = preprocessor.get_feature_names_out()
    explainer = shap.Explainer(
        lambda values: _scores(artifact["model"], values),
        artifact["explanation_background"], feature_names=names.tolist(),
        algorithm="permutation", seed=42,
    )
    explanation = explainer(x, max_evals=2 * x.shape[1] + 1, silent=True)
    return [
        {
            "score": float(score), "base_value": float(base),
            "contributions": {
                str(name): float(value)
                for name, value in sorted(zip(names, values), key=lambda pair: abs(pair[1]), reverse=True)
            },
        }
        for score, base, values in zip(_scores(artifact["model"], x), explanation.base_values, explanation.values)
    ]


def data_profile(domain, frame):
    spec = DOMAINS[domain]
    checked = aml.normalize(frame) if domain == "aml" else frame
    return profile(checked, spec.LABEL, spec.REQUIRED)


def train(domain, frame, registry, options):
    spec = DOMAINS[domain]
    frame = frame.reset_index(drop=True)
    if not 0 <= options.lgd <= 1:
        raise DataError("Assumed LGD must be between 0 and 1.")
    cost_values = (options.false_positive_cost, options.false_negative_cost)
    if any(not np.isfinite(value) or value <= 0 for value in cost_values):
        raise DataError("Fraud scenario costs must be finite and positive.")
    if not 0 < options.aml_alert_fraction < 1:
        raise DataError("AML alert fraction must fall between 0 and 1.")
    data_quality = data_profile(domain, frame)
    if domain == "credit":
        credit.loss_inputs(frame, options.lgd)
    y = spec.labels(frame)
    folds = spec.split(frame, y, options.seed)
    if domain != "aml":
        for name in ("train", "validation", "calibration"):
            if name in folds:
                evaluation.require_two_classes(y.iloc[folds[name]], name)

    x = spec.features(frame)
    train_rows = folds["train"]
    preprocessor = preprocessing(spec.NUMERIC, spec.CATEGORICAL)
    train_features = x.iloc[train_rows]
    x_train = preprocessor.fit_transform(train_features)
    x_val = preprocessor.transform(x.iloc[folds["validation"]])
    y_train = y.iloc[train_rows].to_numpy() if y is not None else None
    y_val = y.iloc[folds["validation"]] if y is not None else None
    validation_has_both_classes = y_val is not None and y_val.nunique() == 2
    is_pd = domain == "credit"
    if is_pd:
        x_calibration = preprocessor.transform(x.iloc[folds["calibration"]])
        y_calibration = y.iloc[folds["calibration"]]
    costs = dict(zip(("false_positive", "false_negative"), cost_values)) if domain == "fraud" else None

    candidates = {}
    for name, estimator in spec.candidates(y_train, options.seed, options.fast).items():
        if domain == "fraud" and name == "isolation_forest":
            estimator.fit(x_train[y_train == 0])
        elif domain == "aml":
            estimator.fit(x_train)
        else:
            estimator.fit(x_train, y_train)
        if is_pd:
            estimator = CalibratedClassifierCV(FrozenEstimator(estimator), method="sigmoid")
            estimator.fit(x_calibration, y_calibration)
        scores = _scores(estimator, x_val)
        threshold_labels = y_val if validation_has_both_classes else None
        cutoff = evaluation.threshold_for(threshold_labels, scores, alert_fraction=options.aml_alert_fraction, costs=costs)
        stats = evaluation.metrics(y_val, scores, cutoff, probability=is_pd, costs=costs)
        candidates[name] = (estimator, cutoff, stats)

    if not validation_has_both_classes:
        winner = "isolation_forest"
        selection_metric = "isolation_forest_default"
    else:
        selection_metric = spec.METRIC
        select = min if is_pd else max
        winner = select(candidates, key=lambda name: candidates[name][2][selection_metric])
    model, cutoff, _ = candidates[winner]
    test_rows = folds["test"]
    test_frame = frame.iloc[test_rows].reset_index(drop=True)
    scores = _scores(model, preprocessor.transform(x.iloc[test_rows]))
    y_test = y.iloc[test_rows] if y is not None else None
    test = evaluation.metrics(y_test, scores, cutoff, probability=is_pd, costs=costs)
    preview = spec.output(test_frame, scores, options.lgd)
    preview["flagged"] = scores >= cutoff
    if y_test is not None:
        preview["observed_label"] = y_test.to_numpy()

    created = datetime.now(timezone.utc)
    version = f"{created:%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    report = {
        "domain": domain, "version": version, "created_at": created.isoformat(),
        "dataset": options.source, "seed": options.seed, "fast": options.fast,
        "data_quality": data_quality, "selected_model": winner,
        "selection_metric": selection_metric, "threshold": cutoff,
        "threshold_objective": (
            "minimum_validation_scenario_cost" if costs else
            "maximum_validation_f1" if validation_has_both_classes else "validation_score_quantile"
        ),
        "split": "stratified four-way" if is_pd else "strict chronological, whole time buckets",
        "fold_sizes": {name: len(positions) for name, positions in folds.items()},
        "validation": {name: {"threshold": item[1], **item[2]} for name, item in candidates.items()},
        "test": test, "limitations": spec.LIMITATION,
    }
    if is_pd:
        report["reliability"] = evaluation.reliability(y_test, scores)
        report["loss_scenario"] = {
            "assumed_lgd": options.lgd,
            "holdout_expected_loss_sum": float(preview["expected_loss"].sum()),
            "holdout_rows_with_expected_loss": int(preview["expected_loss"].notna().sum()),
        }
    else:
        report["backtest"] = [
            {"window": window, **evaluation.metrics(
                y_test.iloc[indices] if y_test is not None else None, scores[indices], cutoff, costs=costs,
            )}
            for window, indices in enumerate(np.array_split(np.arange(len(scores)), 3), 1) if len(indices)
        ]
    if costs:
        report["fraud_costs"] = costs
    if domain == "aml":
        preview = preview.sort_values("risk_score", ascending=False, kind="stable")
        report["alert_network"] = alert_network(preview.loc[preview["flagged"]].head(50))
        report["aml_alert_fraction"] = options.aml_alert_fraction

    rng = np.random.default_rng(options.seed)
    artifact = {
        "domain": domain, "version": version, "model_name": winner, "model": model,
        "preprocessor": preprocessor, "threshold": cutoff, "lgd": options.lgd,
        "drift_reference": monitoring.reference(train_features, spec.NUMERIC),
        "training_alert_rate": float((_scores(model, x_train) >= cutoff).mean()),
        "explanation_background": x_train[rng.choice(len(x_train), min(24, len(x_train)), replace=False)],
    }
    registry.publish(domain, version, artifact, report, preview.head(200), model_card(report))
    return report


def model_card(report):
    stats = "\n".join(
        f"- {key.replace('_', ' ')}: {value}"
        for key, value in report["test"].items()
    )
    return f"""# {report['domain'].upper()} model card

- Registry version: {report['version']}
- Training source: {report['dataset']}
- Selected model: {report['selected_model']}
- Split policy: {report['split']}
- Fold sizes: {report['fold_sizes']}
- Selection criterion: {report['selection_metric']}
- Alert threshold: {report['threshold']:.6g} ({report['threshold_objective']})

## Intended use

Portfolio research and analyst review. Scores assist human review and require independent
validation before operational use. This training setup assumes immediate finalized labels.

## Holdout performance

{stats}

## Limitations

{report['limitations']}

Local SHAP values describe the model score relative to a small training reference sample.
Numerical population stability index (PSI) compares future input with the training fold.
A PSI of 0.20 or higher flags drift for review. The threshold is a monitoring heuristic.
"""
