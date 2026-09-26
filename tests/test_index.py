import gc
import json
from pathlib import Path

import pytest

from runbook_qa.chunk import Chunk
from runbook_qa.index import MIN_FUSED, Index, rrf_merge, strong_enough

ROOT = Path(__file__).resolve().parents[1]
RUNBOOKS = ROOT / "runbooks"


class Zeros:
    def embed(self, texts):
        return [[0.0, 0.0, 0.0] for _ in texts]


class FnEmbed:
    def __init__(self, fn):
        self.fn = fn

    def embed(self, texts):
        return [self.fn(text) for text in texts]


def _index(tmp_path, embedder):
    store = Index(tmp_path / "chroma", embedder)
    return store


def test_rrf_agrees_beats_a_single_list():
    # a is on both lists, b is only on the second. Deleting the merge drops b's vote for a.
    scores = rrf_merge([["a"], ["b", "a"]])
    assert scores["a"] > scores["b"]
    assert "b" in scores


def test_rank3_is_kept_rank4_is_not():
    # 1/(60+3) is the line we froze. Rank 4 on one list sits under it.
    assert strong_enough(1 / 63)
    assert not strong_enough(1 / 64)
    assert MIN_FUSED == pytest.approx(1 / 63)


def test_error_code_wins_when_embeddings_are_zeros(tmp_path):
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "a.md").write_text("# Gateway\n\nThe edge returns ERR-5031.\n", encoding="utf-8")
    (folder / "b.md").write_text("# Mail\n\nHow to reset a password.\n", encoding="utf-8")
    store = _index(tmp_path, Zeros())
    store.ingest_tree(folder)

    hits = store.search("what is ERR-5031")
    assert hits
    assert hits[0].doc == "a.md"
    assert hits[0].section == "Gateway"
    store.close()
    gc.collect()


def test_no_shared_tokens_and_far_vector_returns_nothing(tmp_path):
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "a.md").write_text("# Gateway\n\nCheck the health URL.\n", encoding="utf-8")

    def embed(text):
        if "zzzz-query" in text.lower():
            return [0.0, 1.0, 0.0]
        return [1.0, 0.0, 0.0]

    store = _index(tmp_path, FnEmbed(embed))
    store.ingest_tree(folder)
    assert store.search("zzzz-query nothing") == []
    store.close()
    gc.collect()


def test_reingest_replaces_old_text(tmp_path):
    folder = tmp_path / "docs"
    folder.mkdir()
    path = folder / "a.md"
    path.write_text("# Steps\n\nThe old sentinel OLD-TOKEN stays.\n", encoding="utf-8")
    store = _index(tmp_path, Zeros())
    first = store.ingest_tree(folder)
    assert first.added >= 1
    assert store.search("OLD-TOKEN")

    path.write_text("# Steps\n\nThe new sentinel NEW-TOKEN stays.\n", encoding="utf-8")
    second = store.ingest_tree(folder)
    assert second.added >= 1
    assert store.search("OLD-TOKEN") == []
    hits = store.search("NEW-TOKEN")
    assert hits and hits[0].section == "Steps"

    third = store.ingest_tree(folder)
    assert third.added == 0
    assert third.unchanged >= 1
    assert len(store.search("NEW-TOKEN")) == 1
    store.close()
    gc.collect()


def test_duplicate_chunk_text_is_not_stored_twice(tmp_path):
    store = _index(tmp_path, Zeros())
    same = "# Note\nsame body"
    chunks = [
        Chunk(doc="a.md", section="Note", text=same),
        Chunk(doc="b.md", section="Note", text=same),
    ]
    result = store.ingest_chunks(chunks)
    assert result.added == 1
    assert result.unchanged == 1
    # Second ingest of the same text should not grow a second row.
    again = store.ingest_chunks(chunks)
    assert again.added == 0
    assert store.search("same body")
    store.close()
    gc.collect()


def test_new_index_sees_what_the_last_one_wrote(tmp_path):
    folder = tmp_path / "docs"
    folder.mkdir()
    (folder / "a.md").write_text("# Steps\n\nKeep TOKEN-KEEP here.\n", encoding="utf-8")
    store = _index(tmp_path, Zeros())
    store.ingest_tree(folder)
    store.close()
    gc.collect()

    again = _index(tmp_path, Zeros())
    hits = again.search("TOKEN-KEEP")
    assert hits and hits[0].section == "Steps"
    again.close()
    gc.collect()


def test_missing_folder_is_a_store_error(tmp_path):
    from runbook_qa.index import StoreError

    store = _index(tmp_path, Zeros())
    with pytest.raises(StoreError):
        store.ingest_tree(tmp_path / "nope")
    store.close()
    gc.collect()


def test_lexical_eval_questions_hit_the_right_section(tmp_path):
    questions = json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))
    lexical = [q for q in questions if q["kind"] == "lexical"]
    assert len(questions) == 15
    assert len(lexical) == 12

    store = _index(tmp_path, Zeros())
    store.ingest_tree(RUNBOOKS)
    for item in lexical:
        hits = store.search(item["question"])
        assert hits, item["question"]
        assert hits[0].doc == item["doc"], item["question"]
        assert hits[0].section == item["section"], item["question"]
    store.close()
    gc.collect()
