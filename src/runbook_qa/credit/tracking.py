"""Export a completed local run to an explicitly chosen MLflow store."""

from pathlib import Path

from runbook_qa.credit.model import RiskModel


def export_run(artifact_dir, tracking_uri):
    from mlflow.tracking import MlflowClient

    model = RiskModel.load(artifact_dir)
    report = model.report
    client = MlflowClient(tracking_uri=tracking_uri)
    experiment = client.get_experiment_by_name("credit-analyst")
    experiment_id = (
        experiment.experiment_id
        if experiment
        else client.create_experiment(
            "credit-analyst",
            artifact_location=(Path(artifact_dir).parent / "mlflow-artifacts").resolve().as_uri()
            if tracking_uri.startswith("sqlite:")
            else None,
        )
    )
    run = client.create_run(
        experiment_id, tags={"local_run_id": report["run_id"], "dataset_source": report["dataset"]["source"]}
    )
    run_id = run.info.run_id
    try:
        for key, value in {
            "selected_model": report["selected_model"],
            "seed": report["seed"],
            "feature_version": report["feature_version"],
            "dataset_fingerprint": report["dataset"]["fingerprint"],
        }.items():
            client.log_param(run_id, key, value)
        for key in ("roc_auc", "average_precision", "log_loss", "brier_score"):
            if report["test"][key] is not None:
                client.log_metric(run_id, "test_" + key, report["test"][key])
        for name, details in report["candidates"].items():
            client.log_metric(run_id, name + "_validation_log_loss", details["validation"]["log_loss"])
        directory = Path(artifact_dir) / "runs" / report["run_id"]
        for name in ("report.json", "reference.json", "model.joblib"):
            client.log_artifact(run_id, str(directory / name))
        client.set_terminated(run_id, status="FINISHED")
    except Exception:
        client.set_terminated(run_id, status="FAILED")
        raise
    return {"local_run_id": report["run_id"], "mlflow_run_id": run_id}
