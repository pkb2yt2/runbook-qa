import math

import pytest

from runbook_qa.chunk import Chunk
from runbook_qa.index import Index, StoreError


class ControlledEmbedder:
    name = "controlled-v1"
    fail = False

    def embed(self, texts):
        if self.fail:
            return [[math.nan, 0.0, 1.0] for _ in texts]
        return [[0.0, 0.0, 0.0] for _ in texts]


def test_invalid_vectors_leave_previous_index_usable(tmp_path):
    embedder = ControlledEmbedder()
    index = Index(tmp_path / "index", embedder)
    index.ingest_chunks([Chunk("old.md", "Old", "# Old\nKEEP-THIS")])
    embedder.fail = True
    with pytest.raises(StoreError):
        index.ingest_chunks([Chunk("new.md", "New", "# New\nREPLACE-THIS")])
    embedder.fail = False
    assert index.search("KEEP-THIS")[0].doc == "old.md"
    index.close()


def test_failed_collection_write_keeps_previous_generation(tmp_path, monkeypatch):
    index = Index(tmp_path / "index", ControlledEmbedder())
    index.ingest_chunks([Chunk("old.md", "Old", "# Old\nKEEP-THIS")])
    original = index._client.create_collection

    def failing_create(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(index._client, "create_collection", failing_create)
    with pytest.raises(StoreError):
        index.ingest_chunks([Chunk("new.md", "New", "# New\nREPLACE-THIS")])
    monkeypatch.setattr(index._client, "create_collection", original)
    assert index.search("KEEP-THIS")[0].doc == "old.md"
    index.close()


def test_common_words_do_not_make_an_unanswerable_question_relevant(tmp_path):
    index = Index(tmp_path / "index", ControlledEmbedder())
    index.ingest_chunks(
        [Chunk("a.md", "Repayments", "# Repayments\nThe payment is due at the end of the month.")]
    )
    assert index.search("What is the weather on Jupiter?") == []
    index.close()


def test_reopen_with_a_different_embedding_identity_is_rejected(tmp_path):
    index = Index(tmp_path / "index", ControlledEmbedder())
    index.ingest_chunks([Chunk("a.md", "Note", "# Note\nTOKEN-A")])
    index.close()

    class Other(ControlledEmbedder):
        name = "different-model"

    with pytest.raises(StoreError, match="embedding"):
        Index(tmp_path / "index", Other())


def test_explicit_policy_code_does_not_return_other_documents(tmp_path):
    index = Index(tmp_path / "index", ControlledEmbedder())
    index.ingest_chunks(
        [
            Chunk("a.md", "Hardship", "# Hardship\nHARDSHIP-01 requires a repayment review."),
            Chunk("b.md", "Access", "# Access\nAdministrative notes require admin access."),
        ]
    )
    hits = index.search("What does HARDSHIP-01 require?")
    assert [hit.doc for hit in hits] == ["a.md"]
    index.close()


def test_one_incidental_word_does_not_answer_an_unrelated_question(tmp_path):
    index = Index(tmp_path / "index", ControlledEmbedder())
    index.ingest_chunks([Chunk("a.md", "Model", "# Model\nThe risk score is an estimate.")])
    assert index.search("What was yesterday's cricket score?") == []
    index.close()


def test_moderate_semantic_match_is_kept_without_shared_tokens(tmp_path):
    class Vectors:
        name = "controlled-semantic"

        def embed(self, texts):
            return [[1.0, 0.0, 0.0] if "borrower" in text else [0.5, 0.8660254, 0.0] for text in texts]

    index = Index(tmp_path / "index", Vectors())
    index.ingest_chunks([Chunk("a.md", "Help", "# Help\nFinancial hardship support.")])
    assert index.search("borrower struggling", mode="vector")[0].doc == "a.md"
    index.close()
