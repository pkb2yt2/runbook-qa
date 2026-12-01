import pytest

from runbook_qa.embed import LexicalEmbedder, OnnxMiniLMEmbedder


def test_lexical_mode_has_no_semantic_signal():
    embedder = LexicalEmbedder()
    assert embedder.embed(["a payment", "a statement"]) == [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    assert "lexical" in embedder.name


def test_minilm_requires_an_explicit_download_for_missing_weights(tmp_path):
    with pytest.raises(ValueError, match="download-embeddings"):
        OnnxMiniLMEmbedder(tmp_path / "missing")
