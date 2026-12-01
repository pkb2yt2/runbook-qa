import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from runbook_qa.analyst import AuthSettings, create_analyst_app
from runbook_qa.cli import main
from runbook_qa.credit.data import CreditStore
from runbook_qa.credit.demo import make_demo
from runbook_qa.credit.model import RiskModel, train
from runbook_qa.embed import LexicalEmbedder
from runbook_qa.evaluation import evaluate_retrieval
from runbook_qa.index import Index
from runbook_qa.policy_catalog import read_catalog


@pytest.fixture
def store(tmp_path):
    result = CreditStore(tmp_path / "credit.sqlite")
    result.replace(*make_demo(100, seed=42))
    return result


def test_snapshot_keeps_features_and_identity_together_during_import(store, monkeypatch):
    expected = store.features()
    fingerprint = store.fingerprint()
    with store.connect() as conn:
        conn.execute("PRAGMA journal_mode=WAL")
    original = pd.read_sql_query
    replaced = False

    def interleaved(sql, conn, *args, **kwargs):
        nonlocal replaced
        if not replaced:
            replaced = True
            store.replace(*make_demo(100, seed=99))
        return original(sql, conn, *args, **kwargs)

    monkeypatch.setattr(pd, "read_sql_query", interleaved)
    snapshot = store.snapshot(customer_id="C00001")
    pd.testing.assert_frame_equal(snapshot.frame, expected)
    assert snapshot.metadata["fingerprint"] == fingerprint
    assert snapshot.customer["credit_limit"] == expected.iloc[0]["credit_limit"]
    assert store.fingerprint() != fingerprint


def test_training_report_describes_the_data_used_before_concurrent_import(store, tmp_path, monkeypatch):
    from sklearn.linear_model import LogisticRegression

    fingerprint = store.fingerprint()
    original = LogisticRegression.fit

    def fit(self, *args, **kwargs):
        store.replace(*make_demo(100, seed=99))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(LogisticRegression, "fit", fit)
    report = train(store, tmp_path / "models")
    assert report["dataset"]["fingerprint"] == fingerprint
    assert store.fingerprint() != fingerprint


def test_customer_response_uses_one_snapshot_and_next_request_rejects_changed_data(
    store, tmp_path, monkeypatch
):
    models = tmp_path / "models"
    train(store, models)
    expected = RiskModel.load(models).score(store.features().iloc[:1])[0]
    old = store.fingerprint()
    original = store.snapshot
    replaced = False

    def snapshot(*args, **kwargs):
        nonlocal replaced
        result = original(*args, **kwargs)
        if not replaced:
            replaced = True
            store.replace(*make_demo(100, seed=99))
        return result

    monkeypatch.setattr(store, "snapshot", snapshot)
    index = Index(tmp_path / "index", LexicalEmbedder())
    try:
        with TestClient(create_analyst_app(store, models, index, tmp_path)) as client:
            result = client.get("/api/customers/C00001")
            assert result.status_code == 200
            payload = result.json()
            assert payload["risk"]["probability"] == expected["probability"]
            assert payload["dataset"]["fingerprint"] == old
            assert payload["customer"]["credit_limit"] == expected["features"]["credit_limit"]
            assert client.post("/api/score", json={"customer_ids": ["C00001"]}).status_code == 503
    finally:
        index.close()


@pytest.mark.parametrize(
    "field,value",
    [
        ("effective_from", "20250101"),
        ("effective_to", "20261231"),
        ("effective_from", "2025-W01-1"),
        ("effective_to", "2026-W52-7"),
    ],
)
def test_catalog_rejects_dates_that_cannot_be_compared_canonically(tmp_path, field, value):
    (tmp_path / "policy.md").write_text("# Policy\nExample")
    meta = dict(
        policy_id="test",
        version="1",
        roles=["analyst"],
        product="general",
        effective_from="2025-01-01",
        effective_to="2026-12-31",
    )
    meta[field] = value
    (tmp_path / "catalog.json").write_text(json.dumps({"policy.md": meta}))
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        read_catalog(tmp_path)


def test_evaluation_does_not_disclose_admin_cases_and_detects_stale_index(store, tmp_path):
    folder = tmp_path / "policies"
    folder.mkdir()
    (folder / "private.md").write_text("# Internal\nOVERRIDE-72: administrative override review.")
    (folder / "catalog.json").write_text(
        json.dumps(
            {
                "private.md": {
                    "policy_id": "private",
                    "version": "1",
                    "roles": ["admin"],
                    "product": "general",
                    "effective_from": "2020-01-01",
                }
            }
        )
    )
    index = Index(tmp_path / "index", LexicalEmbedder())
    try:
        index.ingest_tree(folder)
        report = evaluate_retrieval(
            index,
            [{"question": "OVERRIDE-72", "role": "admin", "doc": "private.md", "section": "Internal"}],
            modes=("bm25",),
        )
        path = tmp_path / "evaluation.json"
        path.write_text(json.dumps(report))
        auth = AuthSettings("analyst", "admin")
        app = create_analyst_app(store, tmp_path / "models", index, folder, auth=auth, evaluation_path=path)
        with TestClient(app) as client:
            analyst = client.get("/api/evaluation", headers={"X-API-Key": "analyst"})
            assert analyst.json()["available"]
            assert "OVERRIDE-72" not in analyst.text and "private.md" not in analyst.text
            admin = client.get("/api/evaluation", headers={"X-API-Key": "admin"}).json()
            assert admin["report"]["modes"]["bm25"]["cases"][0]["role"] == "admin"
            report["embedding"] = "different-model"
            path.write_text(json.dumps(report))
            assert client.get("/api/evaluation", headers={"X-API-Key": "admin"}).json()["stale"]
            report["embedding"] = index.embedding_name
            path.write_text(json.dumps(report))
            (folder / "private.md").write_text("# Internal\nOVERRIDE-72: updated review.")
            writer = Index(tmp_path / "index", LexicalEmbedder())
            try:
                writer.ingest_tree(folder)
            finally:
                writer.close()
            stale = client.get("/api/evaluation", headers={"X-API-Key": "admin"}).json()
            assert stale["stale"] and not stale["available"]
            assert "report" not in stale
    finally:
        index.close()


@pytest.mark.parametrize(
    "relative",
    [
        "credit.sqlite",
        "models/current.json",
        "models/export.csv",
        "index-lexical/export.csv",
        "raw/export.csv",
        "already.csv",
    ],
)
def test_score_refuses_existing_files_and_storage_destinations(store, tmp_path, relative, capsys):
    train(store, tmp_path / "models")
    output = tmp_path / relative
    output.parent.mkdir(parents=True, exist_ok=True)
    if not output.exists():
        output.write_bytes(b"preserve me")
    before = output.read_bytes()
    assert main(["score", "--workspace", str(tmp_path), "--output", str(output)]) == 2
    assert output.read_bytes() == before
    assert "output" in capsys.readouterr().err.lower()
