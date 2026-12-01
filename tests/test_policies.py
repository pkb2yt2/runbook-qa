import json

import pytest

from runbook_qa.chunk import load_dir
from runbook_qa.index import Index, StoreError
from runbook_qa.policies import policy_answer


class Zeros:
    name = "zeros-policy-test"

    def embed(self, texts):
        return [[0.0, 0.0, 0.0] for _ in texts]


def policy_folder(tmp_path):
    folder = tmp_path / "policies"
    folder.mkdir()
    docs = {
        "old.md": "# Review\nREVIEW-CODE: review after 30 days.",
        "new.md": "# Review\nREVIEW-CODE: review after 15 days.",
        "private.md": "# Internal\nSECRET-CODE: internal escalation threshold.",
        "loans.md": "# Loans\nLOAN-CODE: verify the personal-loan agreement.",
    }
    catalog = {
        "old.md": {
            "policy_id": "review",
            "version": "1",
            "product": "credit_card",
            "roles": ["analyst", "admin"],
            "effective_from": "2020-01-01",
            "effective_to": "2024-12-31",
        },
        "new.md": {
            "policy_id": "review",
            "version": "2",
            "product": "credit_card",
            "roles": ["analyst", "admin"],
            "effective_from": "2025-01-01",
        },
        "private.md": {
            "policy_id": "internal",
            "version": "1",
            "product": "general",
            "roles": ["admin"],
            "effective_from": "2020-01-01",
        },
        "loans.md": {
            "policy_id": "loans",
            "version": "1",
            "product": "personal_loan",
            "roles": ["analyst", "admin"],
            "effective_from": "2020-01-01",
        },
    }
    for name, text in docs.items():
        (folder / name).write_text(text, encoding="utf-8")
    (folder / "catalog.json").write_text(json.dumps(catalog), encoding="utf-8")
    return folder


def test_permissions_product_and_effective_dates_filter_before_ranking(tmp_path):
    folder = policy_folder(tmp_path)
    index = Index(tmp_path / "index", Zeros())
    index.ingest_tree(folder)
    hits = index.search("REVIEW-CODE", role="analyst", product="credit_card", as_of="2025-06-30")
    assert [h.doc for h in hits] == ["new.md"]
    assert index.search("REVIEW-CODE", as_of="2024-06-30")[0].doc == "old.md"
    assert index.search("SECRET-CODE", role="analyst") == []
    assert index.search("SECRET-CODE", role="admin")[0].doc == "private.md"
    assert index.search("LOAN-CODE", product="credit_card") == []
    index.close()


def test_policy_answer_contains_exact_evidence_and_version(tmp_path):
    index = Index(tmp_path / "index", Zeros())
    index.ingest_tree(policy_folder(tmp_path))
    answer = policy_answer(index, "REVIEW-CODE", as_of="2025-06-30")
    assert not answer["refused"]
    assert "15 days" in answer["answer"]
    assert answer["citations"][0]["version"] == "2"
    assert answer["citations"][0]["quote"] == "REVIEW-CODE: review after 15 days."
    assert answer["support"] == "quoted"
    assert answer["generation"]
    index.close()


def test_unanswerable_policy_question_returns_no_citations(tmp_path):
    index = Index(tmp_path / "index", Zeros())
    index.ingest_tree(policy_folder(tmp_path))
    answer = policy_answer(index, "Predict tomorrow's weather on Jupiter.")
    assert answer["refused"]
    assert answer["citations"] == []
    index.close()


def test_invalid_catalog_fails_without_replacing_index(tmp_path):
    folder = policy_folder(tmp_path)
    index = Index(tmp_path / "index", Zeros())
    index.ingest_tree(folder)
    (folder / "catalog.json").write_text('{"new.md": {"roles": ["everyone"]}}')
    with pytest.raises(StoreError):
        index.ingest_tree(folder)
    assert index.search("REVIEW-CODE")
    index.close()


def test_identical_text_with_different_permissions_is_not_deduplicated(tmp_path):
    folder = policy_folder(tmp_path)
    (folder / "private.md").write_text((folder / "new.md").read_text())
    index = Index(tmp_path / "index", Zeros())
    result = index.ingest_tree(folder)
    assert result.added == 4
    assert all(hit.doc != "private.md" for hit in index.search("REVIEW-CODE", role="analyst"))
    index.close()


def test_catalog_must_cover_every_policy_file(tmp_path):
    folder = policy_folder(tmp_path)
    (folder / "unlisted.md").write_text("# Private\nDo not accidentally publish this.")
    with pytest.raises(ValueError, match="catalog"):
        load_dir(folder)


def test_invalid_search_mode_and_role_are_rejected(tmp_path):
    index = Index(tmp_path / "index", Zeros())
    index.ingest_tree(policy_folder(tmp_path))
    with pytest.raises(ValueError):
        index.search("REVIEW-CODE", role="everyone")
    with pytest.raises(ValueError):
        index.search("REVIEW-CODE", mode="magic")
    index.close()
