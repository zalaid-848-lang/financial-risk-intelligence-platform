"""Population stability comparisons against the model's training fold."""

import numpy as np


def _proportions(values, breaks):
    numeric = values[np.isfinite(values)]
    bins = np.searchsorted(breaks, numeric, side="left")
    counts = np.r_[np.bincount(bins, minlength=len(breaks) + 1), len(values) - len(numeric)]
    return counts / len(values)


def reference(features, columns):
    baseline = {}
    for column in columns:
        values = features[column].to_numpy(dtype=float)
        finite = values[np.isfinite(values)]
        breaks = np.unique(np.quantile(finite, np.arange(0.1, 1, 0.1))) if len(finite) else np.array([])
        if len(finite) and finite.min() == finite.max():
            baseline_value = finite[0]
            breaks = np.unique([np.nextafter(baseline_value, -np.inf), baseline_value])
        baseline[column] = {
            "breaks": breaks.tolist(),
            "proportions": _proportions(values, breaks).tolist(),
        }
    return baseline


def compare(baseline, features):
    result = []
    for feature, entry in baseline.items():
        actual = _proportions(features[feature].to_numpy(dtype=float), entry["breaks"])
        expected = np.array(entry["proportions"])
        actual_clipped = np.maximum(actual, 1e-6)
        expected_clipped = np.maximum(expected, 1e-6)
        psi = float(((actual_clipped - expected_clipped) * np.log(actual_clipped / expected_clipped)).sum())
        result.append({
            "feature": feature, "psi": psi, "review": psi >= 0.20,
            "current_missing_rate": float(actual[-1]), "training_missing_rate": float(expected[-1]),
        })
    return sorted(result, key=lambda entry: entry["psi"], reverse=True)
