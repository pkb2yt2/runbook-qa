import pytest
from fastapi.testclient import TestClient

from runbook_qa.analyst import AuthSettings, create_analyst_app
from runbook_qa.credit.data import CreditStore
from runbook_qa.credit.demo import make_demo
from runbook_qa.credit.model import train
from runbook_qa.index import Index


class Zeros:
    name = "analyst-test-zero"

    def embed(self, texts):
        return [[0.0, 0.0, 0.0] for _ in texts]


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    root = tmp_path_factory.mktemp("analyst")
    store = CreditStore(root / "credit.sqlite")
    c, p, o, meta = make_demo(160, seed=17)
    store.replace(c, p, o, metadata=meta)
    train(store, root / "models")
    folder = root / "policies"
    folder.mkdir()
    (folder / "repayment.md").write_text("# Review\nLATE-01: inspect the latest statement.", encoding="utf-8")
    index = Index(root / "index", Zeros())
    index.ingest_tree(folder)
    yield store, root / "models", index, folder
    index.close()


def test_customer_workflow_exposes_features_score_and_audit(setup):
    store, models, index, folder = setup
    with TestClient(create_analyst_app(store, models, index, folder)) as client:
        assert client.get("/").status_code == 200
        rows = client.get("/api/customers").json()["customers"]
        cid = rows[0]["customer_id"]
        result = client.get(f"/api/customers/{cid}").json()
        assert result["customer"]["history"]
        assert 0 <= result["risk"]["probability"] <= 1
        assert result["risk"]["feature_version"]
        response = client.post("/api/policy/ask", json={"question": "LATE-01", "customer_id": cid})
        assert response.status_code == 200
        assert response.json()["citations"][0]["section"] == "Review"
        assert store.audit()[0]["action"] == "policy_lookup"


def test_unknown_customer_and_invalid_inputs_are_controlled(setup):
    store, models, index, folder = setup
    with TestClient(create_analyst_app(store, models, index, folder)) as client:
        assert client.get("/api/customers/missing").status_code == 404
        assert client.post("/api/policy/ask", json={"question": "  "}).status_code == 422
        assert (
            client.post("/api/policy/ask", json={"question": "x", "as_of": "2025-02-31"}).status_code == 422
        )
        assert client.post("/api/policy/ask", json={"question": "x", "role": "admin"}).status_code == 422
        assert (
            client.post("/api/policy/ask", json={"question": "x", "customer_id": "missing"}).status_code
            == 404
        )
        assert client.get("/api/customers?limit=10000").status_code == 422


def test_authentication_and_admin_controls_cover_legacy_routes(setup):
    store, models, index, folder = setup
    auth = AuthSettings(analyst_key="analyst-test-key", admin_key="admin-test-key")
    with TestClient(create_analyst_app(store, models, index, folder, auth=auth)) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/api/customers").status_code == 401
        assert client.post("/ask", json={"question": "LATE-01"}).status_code == 401
        analyst = {"X-API-Key": "analyst-test-key"}
        admin = {"X-API-Key": "admin-test-key"}
        assert client.get("/api/customers", headers=analyst).status_code == 200
        assert client.post("/ingest", headers=analyst).status_code == 403
        assert client.get("/api/audit", headers=analyst).status_code == 403
        assert client.get("/api/audit", headers=admin).status_code == 200
        assert client.post("/ingest", headers=admin).status_code == 200
        assert client.get("/api/customers", headers={"X-API-Key": "wrong"}).status_code == 401


def test_missing_model_keeps_service_health_and_customer_list_available(setup, tmp_path):
    store, _, index, folder = setup
    with TestClient(create_analyst_app(store, tmp_path / "no-model", index, folder)) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/api/customers").status_code == 200
        response = client.get("/api/customers/C00001")
        assert response.status_code == 503
        assert "train" in response.json()["detail"].lower()


def test_batch_scoring_and_evaluation_summary(setup):
    store, models, index, folder = setup
    with TestClient(create_analyst_app(store, models, index, folder)) as client:
        response = client.post("/api/score", json={"customer_ids": ["C00001", "C00002"]})
        assert response.status_code == 200
        assert len(response.json()["scores"]) == 2
        assert client.post("/api/score", json={"customer_ids": ["missing"]}).status_code == 404
        report = client.get("/api/model").json()
        assert "test" in report
        assert report["split_counts"]["train"] > 0
        assert "splits" not in report


def test_sensitive_responses_are_not_cached(setup):
    store, models, index, folder = setup
    with TestClient(create_analyst_app(store, models, index, folder)) as client:
        response = client.get("/api/customers")
        assert response.headers["cache-control"] == "no-store"
        assert response.headers["x-content-type-options"] == "nosniff"
