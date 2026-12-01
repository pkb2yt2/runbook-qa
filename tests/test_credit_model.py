import json

import numpy as np
import pytest

from runbook_qa.credit.data import CreditStore
from runbook_qa.credit.demo import make_demo
from runbook_qa.credit.features import FEATURE_NAMES
from runbook_qa.credit.metrics import binary_metrics, drift_report
from runbook_qa.credit.model import ModelError, RiskModel, train


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("trained")
    store = CreditStore(root / "credit.sqlite")
    c, p, o, meta = make_demo(240, seed=17)
    store.replace(c, p, o, metadata=meta)
    report = train(store, root / "models", seed=13)
    return store, root / "models", report


def test_splits_are_disjoint_and_model_selection_uses_validation(trained):
    store, _, report = trained
    split = report["splits"]
    sets = [set(split[key]) for key in ("train", "validation", "test")]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    assert sum(map(len, sets)) == 240
    assert report["selected_model"] == min(
        report["candidates"], key=lambda k: report["candidates"][k]["validation"]["log_loss"]
    )
    assert report["feature_names"] == FEATURE_NAMES
    assert report["dataset"]["fingerprint"] == store.fingerprint()


def test_saved_model_matches_batch_and_single_scores(trained):
    store, path, report = trained
    model = RiskModel.load(path)
    frame = store.features().head(3)
    batch = model.score(frame)
    single = model.score(frame.head(1))[0]
    assert batch[0] == single
    assert len(batch) == 3
    assert all(0 <= r["probability"] <= 1 for r in batch)
    assert batch[0]["run_id"] == report["run_id"]
    assert batch[0]["sensitivities"]
    assert set(batch[0]["features"]) == set(FEATURE_NAMES)


def test_reference_statistics_only_use_training_rows(trained):
    store, path, report = trained
    frame = store.features().set_index("customer_id")
    expected = float(frame.loc[report["splits"]["train"], "credit_limit"].median())
    model = RiskModel.load(path)
    assert model.reference["credit_limit"]["median"] == expected


def test_scoring_requires_the_training_feature_contract(trained):
    store, path, _ = trained
    model = RiskModel.load(path)
    with pytest.raises(ModelError, match="feature"):
        model.score(store.features().drop(columns=["credit_limit"]))
    bad = store.features().head(1).copy()
    bad.loc[bad.index[0], "credit_limit"] = np.inf
    with pytest.raises(ModelError):
        model.score(bad)


def test_corrupt_model_is_rejected_before_deserialization(trained, tmp_path):
    import shutil

    _, path, report = trained
    copied = tmp_path / "copied"
    shutil.copytree(path, copied)
    artifact = copied / "runs" / report["run_id"] / "model.joblib"
    artifact.write_bytes(b"this is not the saved model")
    with pytest.raises(ModelError, match="checksum"):
        RiskModel.load(copied)


def test_missing_model_has_a_useful_error(tmp_path):
    with pytest.raises(ModelError, match="train"):
        RiskModel.load(tmp_path)


def test_one_class_cannot_be_trained(tmp_path):
    store = CreditStore(tmp_path / "data.sqlite")
    c, p, o, meta = make_demo(80)
    for outcome in o:
        outcome["defaulted"] = 0
    store.replace(c, p, o, metadata=meta)
    with pytest.raises(ModelError, match="classes"):
        train(store, tmp_path / "models")


def test_metrics_cover_extreme_probabilities_without_nan():
    result = binary_metrics([0, 0, 1, 1], [0.0, 0.25, 0.75, 1.0])
    assert result["roc_auc"] == 1
    assert result["average_precision"] == 1
    assert result["brier_score"] == pytest.approx(0.03125)
    assert sum(b["count"] for b in result["calibration"]) == 4
    json.dumps(result, allow_nan=False)


def test_drift_detects_a_shift_and_missing_values(trained):
    store, path, _ = trained
    model = RiskModel.load(path)
    frame = store.features().head(20).copy()
    frame["credit_limit"] = 1e8
    frame["mean_bill"] = np.nan
    report = drift_report(frame, model.reference)
    assert report["features"]["credit_limit"]["mean_shift_std"] > 3
    assert report["features"]["mean_bill"]["missing_fraction"] == 1
    json.dumps(report, allow_nan=False)
