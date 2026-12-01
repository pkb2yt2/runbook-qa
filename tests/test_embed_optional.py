from pathlib import Path

import pytest

from runbook_qa.embed import OnnxMiniLMEmbedder

CACHE = Path(__file__).resolve().parents[1] / "data" / "embedding-model"


@pytest.mark.embed
def test_minilm_loads_from_local_cache_and_separates_unrelated_text():
    if not (CACHE / "onnx" / "model.onnx").is_file():
        pytest.skip("run download-embeddings to include the real-model test")
    embedder = OnnxMiniLMEmbedder(CACHE)
    vectors = embedder.embed(
        [
            "The borrower cannot afford repayments.",
            "The customer is struggling to pay.",
            "Jupiter has a giant red storm.",
        ]
    )
    similar = sum(a * b for a, b in zip(vectors[0], vectors[1], strict=True))
    unrelated = sum(a * b for a, b in zip(vectors[0], vectors[2], strict=True))
    assert len(vectors[0]) == 384
    assert similar > unrelated + 0.2
