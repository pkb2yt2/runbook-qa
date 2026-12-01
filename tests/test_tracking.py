import pytest

from runbook_qa.credit.data import CreditStore
from runbook_qa.credit.demo import make_demo
from runbook_qa.credit.model import train
from runbook_qa.credit.tracking import export_run


def test_mlflow_export_preserves_metrics_and_artifacts(tmp_path):
    pytest.importorskip("mlflow")
    from mlflow.tracking import MlflowClient

    store = CreditStore(tmp_path / "credit.sqlite")
    c, p, o, meta = make_demo(120, seed=17)
    store.replace(c, p, o, metadata=meta)
    report = train(store, tmp_path / "models")
    uri = "sqlite:///" + (tmp_path / "mlflow.sqlite").as_posix()
    result = export_run(tmp_path / "models", uri)
    client = MlflowClient(tracking_uri=uri)
    run = client.get_run(result["mlflow_run_id"])
    assert run.data.metrics["test_roc_auc"] == pytest.approx(report["test"]["roc_auc"])
    assert run.data.params["feature_version"] == report["feature_version"]
    assert any(a.path == "report.json" for a in client.list_artifacts(result["mlflow_run_id"]))
