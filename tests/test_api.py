import gc

from fastapi.testclient import TestClient

from runbook_qa import REFUSAL
from runbook_qa.api import create_app
from runbook_qa.index import Index, StoreError


class Zeros:
    def embed(self, texts):
        return [[0.0, 0.0, 0.0] for _ in texts]


class FakeModel:
    def __init__(self):
        self.prompts = []

    def complete(self, prompt):
        self.prompts.append(prompt)
        return "from the runbook"


class BoomModel:
    def complete(self, prompt):
        raise RuntimeError("secret sk-should-not-leak and a traceback")


class BoomIndex:
    """Health must not touch the index. Ask and ingest should surface a 503."""

    def search(self, question, limit=4):
        raise StoreError("disk blew up at /secret/path")

    def ingest_tree(self, folder):
        raise StoreError("disk blew up at /secret/path")


def test_health_does_not_touch_the_index(tmp_path):
    app = create_app(BoomIndex(), FakeModel(), tmp_path)
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"ok": True}


def test_empty_and_huge_questions_are_422(tmp_path):
    folder = tmp_path / "docs"
    folder.mkdir()
    store = Index(tmp_path / "chroma", Zeros())
    app = create_app(store, FakeModel(), folder)
    client = TestClient(app)

    assert client.post("/ask", json={"question": ""}).status_code == 422
    assert client.post("/ask", json={"question": "   "}).status_code == 422
    huge = "a" * 2001
    assert client.post("/ask", json={"question": huge}).status_code == 422
    store.close()
    gc.collect()


def test_ask_and_ingest_round_trip(tmp_path):
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "a.md").write_text(
        "# Gateway\n\nThe edge returns ERR-5031.\n",
        encoding="utf-8",
    )
    model = FakeModel()
    store = Index(tmp_path / "chroma", Zeros())
    client = TestClient(create_app(store, model, folder))

    ingested = client.post("/ingest")
    assert ingested.status_code == 200
    assert ingested.json()["added"] >= 1

    # Same files again. Count stays one row, not two.
    again = client.post("/ingest")
    assert again.status_code == 200
    assert again.json()["added"] == 0

    found = client.post("/ask", json={"question": "where is ERR-5031"})
    assert found.status_code == 200
    body = found.json()
    assert body["refused"] is False
    assert body["citations"][0]["section"] == "Gateway"
    assert "ERR-5031" in model.prompts[0]

    missing = client.post("/ask", json={"question": "zzzz-query nothing"})
    assert missing.status_code == 200
    assert missing.json()["refused"] is True
    assert missing.json()["answer"] == REFUSAL
    assert missing.json()["citations"] == []
    store.close()
    gc.collect()


def test_model_failure_is_503_without_the_exception_text(tmp_path):
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "a.md").write_text("# Gateway\n\nERR-5031 on the edge.\n", encoding="utf-8")
    store = Index(tmp_path / "chroma", Zeros())
    store.ingest_tree(folder)
    client = TestClient(create_app(store, BoomModel(), folder))
    response = client.post("/ask", json={"question": "ERR-5031"})
    assert response.status_code == 503
    text = response.text
    assert "secret" not in text
    assert "Traceback" not in text
    store.close()
    gc.collect()


def test_store_failure_on_ingest_is_503(tmp_path):
    client = TestClient(create_app(BoomIndex(), FakeModel(), tmp_path))
    response = client.post("/ingest")
    assert response.status_code == 503
    assert "secret" not in response.text
