"""Train on one split, select on another, and evaluate once on the holdout."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import uuid
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from runbook_qa.credit.features import FEATURE_NAMES, FEATURE_VERSION
from runbook_qa.credit.metrics import binary_metrics, reference_statistics


class ModelError(ValueError):
    pass


def _json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def train(store, artifact_dir, seed=42):
    snapshot = store.snapshot()
    frame = snapshot.frame
    frame = frame.loc[frame["defaulted"].notna()].copy()
    if len(frame) < 40 or frame["defaulted"].nunique() != 2 or frame["defaulted"].value_counts().min() < 10:
        raise ModelError("training needs at least 40 labeled customers and at least 10 in both classes")
    if frame["customer_id"].duplicated().any():
        raise ModelError("each customer must appear only once")
    if (frame["months_observed"] < 1).any():
        raise ModelError("training customers must have at least one known payment record")
    x = frame[FEATURE_NAMES].astype(float)
    if np.isinf(x.to_numpy()).any():
        raise ModelError("feature values cannot be infinite")
    y = frame["defaulted"].astype(int)
    development, test_idx = train_test_split(frame.index, test_size=0.2, stratify=y, random_state=seed)
    train_idx, val_idx = train_test_split(
        development, test_size=0.25, stratify=y.loc[development], random_state=seed
    )
    baseline = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=0.5, max_iter=2000, random_state=seed),
    )
    tree = CalibratedClassifierCV(
        HistGradientBoostingClassifier(
            max_iter=100,
            max_leaf_nodes=7,
            min_samples_leaf=15,
            l2_regularization=1,
            early_stopping=False,
            random_state=seed,
        ),
        method="sigmoid",
        cv=3,
    )
    models = {"logistic": baseline, "calibrated_tree": tree}
    candidates = {}
    with threadpool_limits(limits=2):
        for name, model in models.items():
            model.fit(x.loc[train_idx], y.loc[train_idx])
            predicted = model.predict_proba(x.loc[val_idx])[:, 1]
            candidates[name] = {"validation": binary_metrics(y.loc[val_idx], predicted)}
        selected = min(candidates, key=lambda name: candidates[name]["validation"]["log_loss"])
        champion = models[selected]
        test_pred = champion.predict_proba(x.loc[test_idx])[:, 1]
    reference = reference_statistics(x.loc[train_idx])
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:12]
    report = {
        "run_id": run_id,
        "created_at": datetime.now(UTC).isoformat(),
        "seed": seed,
        "feature_version": FEATURE_VERSION,
        "feature_names": FEATURE_NAMES,
        "dataset": snapshot.metadata,
        "selected_model": selected,
        "selection_metric": "validation log loss (lower is better)",
        "candidates": candidates,
        "test": binary_metrics(y.loc[test_idx], test_pred),
        "splits": {
            name: frame.loc[indices, "customer_id"].tolist()
            for name, indices in [("train", train_idx), ("validation", val_idx), ("test", test_idx)]
        },
        "parameters": {
            "logistic": {"C": 0.5, "max_iter": 2000},
            "calibrated_tree": {
                "max_iter": 100,
                "max_leaf_nodes": 7,
                "min_samples_leaf": 15,
                "l2_regularization": 1,
                "calibration": "sigmoid",
                "folds": 3,
            },
        },
        "versions": {
            "python": platform.python_version(),
            "sklearn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "validation_design": "Disjoint stratified customer splits: 60% train, 20% validation, 20% test. Not temporal validation.",
        "explanation_method": "One-feature-at-a-time sensitivity to the training median; not causal or additive.",
    }
    worst = np.argsort(-np.abs(y.loc[test_idx].to_numpy() - test_pred))[:10]
    report["largest_test_errors"] = [
        {
            "customer_id": str(frame.loc[test_idx[i], "customer_id"]),
            "observed": int(y.loc[test_idx[i]]),
            "predicted": float(test_pred[i]),
        }
        for i in worst
    ]
    root = Path(artifact_dir)
    run_dir = root / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    joblib.dump(
        {
            "model": champion,
            "reference": reference,
            "feature_names": FEATURE_NAMES,
            "feature_version": FEATURE_VERSION,
        },
        run_dir / "model.joblib",
    )
    report["model_sha256"] = _checksum(run_dir / "model.joblib")
    _json(run_dir / "report.json", report)
    _json(run_dir / "reference.json", reference)
    pointer = root / (run_id + ".tmp")
    _json(pointer, {"run_id": run_id, "report_sha256": _checksum(run_dir / "report.json")})
    os.replace(pointer, root / "current.json")
    return report


class RiskModel:
    def __init__(self, artifact, report):
        self.model = artifact["model"]
        self.reference = artifact["reference"]
        self.report = report

    @classmethod
    def load(cls, artifact_dir):
        root = Path(artifact_dir)
        if not (root / "current.json").is_file():
            raise ModelError("No model is available. Run the train command first.")
        try:
            pointer = json.loads((root / "current.json").read_text(encoding="utf-8"))
            run_id = pointer["run_id"]
            if not re.fullmatch(r"\d{8}T\d{6}-[a-f0-9]{12}", run_id):
                raise ModelError("invalid model run identifier")
            run_dir = root / "runs" / run_id
            if _checksum(run_dir / "report.json") != pointer["report_sha256"]:
                raise ModelError("model report checksum mismatch")
            report = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
            if _checksum(run_dir / "model.joblib") != report["model_sha256"]:
                raise ModelError("model checksum mismatch")
            if report["feature_version"] != FEATURE_VERSION or report["feature_names"] != FEATURE_NAMES:
                raise ModelError("model feature schema is incompatible; train a new model")
            if report["versions"]["sklearn"] != sklearn.__version__:
                raise ModelError("scikit-learn version changed; retrain with the installed version")
            # Only locally trained, checksum-verified artifacts are loaded. The API
            # never accepts uploaded pickle/joblib files or user-supplied paths.
            artifact = joblib.load(run_dir / "model.joblib")
            if artifact["feature_names"] != FEATURE_NAMES or artifact["feature_version"] != FEATURE_VERSION:
                raise ModelError("saved feature contract is incompatible")
            return cls(artifact, report)
        except ModelError:
            raise
        except (OSError, KeyError, ValueError, TypeError, EOFError) as exc:
            raise ModelError("model artifacts are incomplete or unreadable; train again") from exc

    def assert_dataset(self, fingerprint):
        if fingerprint != self.report["dataset"]["fingerprint"]:
            raise ModelError(
                "The customer dataset changed after training. Train a model for this dataset first."
            )

    def score(self, frame, explain=True):
        if frame.empty:
            return []
        if not set(FEATURE_NAMES + ["customer_id"]).issubset(frame.columns):
            raise ModelError("required feature columns are missing")
        try:
            x = frame[FEATURE_NAMES].astype(float)
        except (ValueError, TypeError) as exc:
            raise ModelError("feature values must be numeric") from exc
        if np.isinf(x.to_numpy()).any() or (x["months_observed"] < 1).any():
            raise ModelError("features must be finite and customers need payment history")
        with threadpool_limits(limits=2):
            probabilities = self.model.predict_proba(x)[:, 1]
            rows = []
            for position, (_, row) in enumerate(frame.iterrows()):
                p = float(probabilities[position])
                sensitivities = []
                if explain:
                    alternatives = pd.concat([x.iloc[[position]]] * len(FEATURE_NAMES), ignore_index=True)
                    for i, name in enumerate(FEATURE_NAMES):
                        alternatives.loc[i, name] = self.reference[name]["median"]
                    changed = self.model.predict_proba(alternatives)[:, 1]
                    for name, probability in zip(FEATURE_NAMES, changed, strict=True):
                        value = row[name]
                        sensitivities.append(
                            {
                                "feature": name,
                                "value": None if pd.isna(value) else float(value),
                                "reference": self.reference[name]["median"],
                                "change_percentage_points": (p - float(probability)) * 100,
                            }
                        )
                    sensitivities.sort(key=lambda item: abs(item["change_percentage_points"]), reverse=True)
                rows.append(
                    {
                        "customer_id": str(row["customer_id"]),
                        "probability": p,
                        "run_id": self.report["run_id"],
                        "feature_version": FEATURE_VERSION,
                        "features": {
                            name: None if pd.isna(row[name]) else float(row[name]) for name in FEATURE_NAMES
                        },
                        "sensitivities": sensitivities[:5],
                        "explanation_method": self.report["explanation_method"],
                    }
                )
        return rows
