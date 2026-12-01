"""Held-out metrics and descriptive drift checks."""

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    log_loss,
    roc_auc_score,
)

from runbook_qa.credit.features import FEATURE_NAMES


def binary_metrics(labels, probabilities):
    y, p = np.asarray(labels), np.asarray(probabilities, dtype=float)
    if len(y) != len(p) or not len(y) or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("metrics require finite probabilities between zero and one")
    if not set(np.unique(y)).issubset({0, 1}):
        raise ValueError("metrics require binary labels")
    bins = np.minimum((p * 10).astype(int), 9)
    calibration = []
    for i in range(10):
        selected = bins == i
        if selected.any():
            calibration.append(
                {
                    "lower": i / 10,
                    "upper": (i + 1) / 10,
                    "count": int(selected.sum()),
                    "predicted": float(p[selected].mean()),
                    "observed": float(y[selected].mean()),
                }
            )
    both = len(np.unique(y)) == 2
    return {
        "rows": len(y),
        "default_rate": float(y.mean()),
        "roc_auc": float(roc_auc_score(y, p)) if both else None,
        "average_precision": float(average_precision_score(y, p)) if both else None,
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "brier_score": float(brier_score_loss(y, p)),
        "confusion_matrix_at_0_5": confusion_matrix(y, p >= 0.5, labels=[0, 1]).tolist(),
        "calibration": calibration,
    }


def reference_statistics(frame):
    result = {}
    for name in FEATURE_NAMES:
        values = frame[name].to_numpy(dtype=float)
        finite = values[np.isfinite(values)]
        result[name] = {
            "median": float(np.median(finite)) if len(finite) else 0.0,
            "mean": float(finite.mean()) if len(finite) else 0.0,
            "std": float(finite.std()) if len(finite) else 0.0,
            "missing_fraction": float(1 - len(finite) / len(values)),
        }
    return result


def drift_report(frame, reference):
    if frame.empty:
        raise ValueError("drift comparison needs at least one customer")
    result = {}
    for name in FEATURE_NAMES:
        values = frame[name].to_numpy(dtype=float)
        finite = values[np.isfinite(values)]
        ref = reference[name]
        mean = float(finite.mean()) if len(finite) else None
        delta = abs(mean - ref["mean"]) if mean is not None else 0
        # Constant training columns need an explicit changed flag, not division by zero.
        shift = delta / ref["std"] if ref["std"] > 1e-12 else None
        missing = float(1 - len(finite) / len(values))
        result[name] = {
            "mean": mean,
            "training_mean": ref["mean"],
            "mean_shift_std": shift,
            "missing_fraction": missing,
            "training_missing_fraction": ref["missing_fraction"],
            "flagged": bool(
                (shift is not None and shift > 2)
                or (ref["std"] <= 1e-12 and delta > 1e-9)
                or missing - ref["missing_fraction"] > 0.1
            ),
        }
    return {
        "rows": len(frame),
        "features": result,
        "note": "Descriptive shifts against training data; these checks do not establish model degradation.",
    }
