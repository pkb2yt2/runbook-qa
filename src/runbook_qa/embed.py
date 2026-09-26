"""Embedders. Tests pass a fake. MiniLM is the one we actually want."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

_TOKEN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


def tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def norm(vec: list[float]) -> float:
    return math.sqrt(sum(x * x for x in vec))


class MiniLMEmbedder:
    """Local all-MiniLM-L6-v2. No API key. First load downloads weights unless they are cached."""

    def __init__(self, local_only: bool = False) -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2",
            local_files_only=local_only,
        )

    def embed(self, texts: list[str]) -> list[list[float]]:
        vecs = self._model.encode(texts, normalize_embeddings=True)
        return [row.tolist() for row in vecs]


class HashEmbedder:
    """Bag-of-tokens into a fixed vector. Offline stand-in, not a substitute for MiniLM."""

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [_hash_vec(text, self.dim) for text in texts]


def _hash_vec(text: str, dim: int) -> list[float]:
    vec = [0.0] * dim
    for tok in tokens(text):
        digest = hashlib.sha256(tok.encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:4], "little") % dim
        vec[bucket] += 1.0
    length = norm(vec)
    if length < 1e-9:
        return vec
    return [x / length for x in vec]
