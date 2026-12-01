import pytest

from runbook_qa.chunk import Chunk
from runbook_qa.evaluation import evaluate_retrieval
from runbook_qa.index import Index


class Zero:
    name = "eval-zeros"

    def embed(self, texts):
        return [[0.0, 0.0, 0.0] for _ in texts]


def test_evaluation_counts_known_hits_misses_and_refusals(tmp_path):
    index = Index(tmp_path / "index", Zero())
    index.ingest_chunks([Chunk("a.md", "Payments", "# Payments\nPAY-CODE requires a statement.")])
    questions = [
        {"question": "PAY-CODE", "doc": "a.md", "section": "Payments", "kind": "lexical"},
        {"question": "xx-missing", "doc": "a.md", "section": "Payments", "kind": "paraphrase"},
        {"question": "weather on Jupiter", "doc": None, "section": None, "kind": "unanswerable"},
    ]
    report = evaluate_retrieval(index, questions, modes=["bm25"])
    result = report["modes"]["bm25"]
    assert result["recall_at_3"] == pytest.approx(0.5)
    assert result["mrr"] == pytest.approx(0.5)
    assert result["unanswerable_refusal_rate"] == 1
    assert result["answerable_refusal_rate"] == pytest.approx(0.5)
    assert result["quote_support_rate"] == 1
    assert len(result["cases"]) == 3
    index.close()
