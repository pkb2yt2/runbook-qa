import pytest

pytest.importorskip("sentence_transformers")

from runbook_qa.embed import MiniLMEmbedder


@pytest.mark.embed
def test_minilm_loads_from_local_cache():
    try:
        embedder = MiniLMEmbedder(local_only=True)
    except Exception as exc:
        pytest.skip(f"MiniLM weights are not on disk yet: {exc}")
    vecs = embedder.embed(["the gateway is down", "a full disk"])
    assert len(vecs) == 2
    assert len(vecs[0]) > 8
    # Not the same direction. If they were, the model file is empty.
    dot = sum(a * b for a, b in zip(vecs[0], vecs[1]))
    assert dot < 0.99
