import gc
import json

import httpx
import pytest

from runbook_qa import REFUSAL
from runbook_qa.ask import HttpModel, ModelError, answer_question
from runbook_qa.index import RRF_K, Index


class Zeros:
    def embed(self, texts):
        return [[0.0, 0.0, 0.0] for _ in texts]


class FakeModel:
    def __init__(self, text="the gateway"):
        self.text = text
        self.prompts = []

    def complete(self, prompt):
        self.prompts.append(prompt)
        return self.text


def test_weak_match_does_not_call_the_model(tmp_path):
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "a.md").write_text("# Gateway\n\nCheck the health URL.\n", encoding="utf-8")

    class Far:
        def embed(self, texts):
            out = []
            for text in texts:
                if "zzzz-query" in text.lower():
                    out.append([0.0, 1.0, 0.0])
                else:
                    out.append([1.0, 0.0, 0.0])
            return out

    store = Index(tmp_path / "chroma", Far())
    store.ingest_tree(folder)
    model = FakeModel()
    answer = answer_question(store, model, "zzzz-query nothing")
    assert answer.refused
    assert answer.answer == REFUSAL
    assert answer.citations == []
    assert model.prompts == []
    store.close()
    gc.collect()


def test_strong_match_puts_the_passage_in_the_prompt(tmp_path):
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "a.md").write_text(
        "# Gateway\n\nThe edge returns ERR-5031 when the gateway is the broken part.\n",
        encoding="utf-8",
    )
    store = Index(tmp_path / "chroma", Zeros())
    store.ingest_tree(folder)
    model = FakeModel("gateway broke")
    answer = answer_question(store, model, "where does ERR-5031 come from")
    assert not answer.refused
    assert answer.answer == "gateway broke"
    assert answer.citations[0].section == "Gateway"
    assert answer.citations[0].doc == "a.md"
    assert "ERR-5031" in model.prompts[0]
    # Zeros skip the vector list, so the score is rank-1 on BM25 alone.
    assert answer.citations[0].score == pytest.approx(1 / (RRF_K + 1))
    store.close()
    gc.collect()


def test_http_model_sends_temperature_zero():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = request.read()
        seen["auth"] = request.headers.get("authorization")
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "ok"}}]},
        )

    model = HttpModel(
        api_key="sk-test",
        base_url="https://example.test/v1",
        model="gpt-test",
        transport=httpx.MockTransport(handler),
    )
    assert model.complete("hello") == "ok"
    body = json.loads(seen["body"])
    assert body["temperature"] == 0
    assert body["model"] == "gpt-test"
    assert seen["auth"] == "Bearer sk-test"


def test_http_model_without_a_key_fails():
    model = HttpModel(api_key="", base_url="https://example.test/v1", model="m")
    with pytest.raises(ModelError):
        model.complete("hello")


def test_empty_index_refuses(tmp_path):
    store = Index(tmp_path / "chroma", Zeros())
    model = FakeModel()
    answer = answer_question(store, model, "anything at all")
    assert answer.refused
    assert model.prompts == []
    store.close()
    gc.collect()
