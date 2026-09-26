"""Chroma for vectors, BM25 for exact tokens, RRF so the two ranks can share a score."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path

# Chroma phones home on import unless this is set first.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

import chromadb
from rank_bm25 import BM25Okapi

from runbook_qa.chunk import Chunk, load_dir
from runbook_qa.embed import Embedder, norm, tokens

# Frozen. Rank-1 on one list is 1/61. We keep a hit if it is at least rank 3
# on one list (1/63), or better when both lists agree.
RRF_K = 60
MIN_FUSED = 1.0 / (RRF_K + 3)
# Chroma cosine distance is 1 - similarity. 0.35 means similarity about 0.65.
MAX_COSINE_DISTANCE = 0.35
COLLECTION = "runbooks"


class StoreError(Exception):
    pass


@dataclass(frozen=True)
class Hit:
    doc: str
    section: str
    text: str
    score: float


@dataclass(frozen=True)
class IngestResult:
    added: int
    unchanged: int


@dataclass
class _Row:
    id: str
    doc: str
    section: str
    text: str
    embedding: list[float]


def rrf_merge(rankings: list[list[str]], k: int = RRF_K) -> dict[str, float]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        seen: set[str] = set()
        for rank, item in enumerate(ranking, start=1):
            if item in seen:
                continue
            seen.add(item)
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return scores


def strong_enough(score: float) -> bool:
    return score + 1e-9 >= MIN_FUSED


class _StoredVectors:
    """We always pass embeddings ourselves. This exists so Chroma does not download a model."""

    def __call__(self, input):  # noqa: A002 - chromadb names the arg this
        raise StoreError("embeddings are computed before they reach chroma")

    def is_legacy(self) -> bool:
        # Chroma 1.5 warns and drops the config if this is missing.
        return True

    def name(self) -> str:
        return "precomputed"

    def embed_query(self, input):  # noqa: A002
        raise StoreError("embeddings are computed before they reach chroma")

    @staticmethod
    def build_from_config(config):
        return _StoredVectors()

    def get_config(self) -> dict:
        return {}


class Index:
    def __init__(self, path: Path, embedder: Embedder) -> None:
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder
        self._client = chromadb.PersistentClient(path=str(self.path))

    def close(self) -> None:
        # PersistentClient holds sqlite. Windows won't delete the temp dir until we drop it.
        self._client = None

    def ingest_tree(self, folder: Path) -> IngestResult:
        try:
            chunks = load_dir(folder)
        except FileNotFoundError as exc:
            raise StoreError(str(exc)) from exc
        return self.ingest_chunks(chunks)

    def ingest_chunks(self, chunks: list[Chunk]) -> IngestResult:
        previous = {row.id for row in self._rows()}
        unique: list[Chunk] = []
        seen: set[str] = set()
        skipped_dupes = 0
        for chunk in chunks:
            if chunk.digest in seen:
                skipped_dupes += 1
                continue
            seen.add(chunk.digest)
            unique.append(chunk)

        try:
            vectors = self.embedder.embed([c.text for c in unique]) if unique else []
        except Exception as exc:
            raise StoreError("embed failed") from exc
        if len(vectors) != len(unique):
            raise StoreError("embedder returned the wrong count")

        self._reset()
        if unique:
            ids = [c.digest for c in unique]
            try:
                self._collection().add(
                    ids=ids,
                    documents=[c.text for c in unique],
                    metadatas=[{"doc": c.doc, "section": c.section} for c in unique],
                    embeddings=[_store_vec(v) for v in vectors],
                )
            except Exception as exc:
                raise StoreError("chroma write failed") from exc

        added = sum(1 for c in unique if c.digest not in previous)
        # A repeated chunk in this run counts as already there, same as a hash we stored last time.
        unchanged = sum(1 for c in unique if c.digest in previous) + skipped_dupes
        return IngestResult(added=added, unchanged=unchanged)

    def search(self, question: str, limit: int = 4) -> list[Hit]:
        rows = self._rows()
        if not rows or limit <= 0:
            return []

        lexical = _bm25_rank(rows, question)
        vector = self._vector_rank(rows, question)
        rankings = [ranking for ranking in (lexical, vector) if ranking]
        if not rankings:
            return []

        scores = rrf_merge(rankings)
        bm25_pos = {item: i for i, item in enumerate(lexical)}
        ordered = sorted(
            scores,
            key=lambda item: (-scores[item], bm25_pos.get(item, 10**9), item),
        )
        by_id = {row.id: row for row in rows}
        hits: list[Hit] = []
        for item in ordered:
            if not strong_enough(scores[item]):
                continue
            row = by_id.get(item)
            if row is None:
                continue
            hits.append(
                Hit(doc=row.doc, section=row.section, text=row.text, score=scores[item])
            )
            if len(hits) >= limit:
                break
        return hits

    def _vector_rank(self, rows: list[_Row], question: str) -> list[str]:
        try:
            query_vec = self.embedder.embed([question])[0]
        except Exception as exc:
            raise StoreError("embed failed") from exc
        if norm(query_vec) < 1e-9:
            # All-zero query. Chroma would still invent an order. BM25 is the signal.
            return []

        try:
            result = self._collection().query(
                query_embeddings=[_store_vec(query_vec)],
                n_results=len(rows),
                include=["distances"],
            )
        except Exception as exc:
            raise StoreError("chroma read failed") from exc

        ids = (result.get("ids") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]
        if not ids:
            return []
        # One neighbour is not a tie. A tie across the whole set means the vectors
        # didn't separate anything (identical embeddings), so ignore them.
        if len(distances) >= 2 and max(distances) - min(distances) < 1e-6:
            return []
        ranked = [
            doc_id
            for doc_id, dist in zip(ids, distances)
            if dist <= MAX_COSINE_DISTANCE
        ]
        return ranked

    def _rows(self) -> list[_Row]:
        try:
            collection = self._existing()
        except Exception as exc:
            raise StoreError("chroma read failed") from exc
        if collection is None:
            return []
        try:
            got = collection.get(include=["documents", "metadatas", "embeddings"])
        except Exception as exc:
            raise StoreError("chroma read failed") from exc
        ids = got.get("ids") or []
        docs = got.get("documents") or []
        metas = got.get("metadatas") or []
        vectors = got.get("embeddings")
        if vectors is None:
            vectors = [[] for _ in ids]
        rows: list[_Row] = []
        for doc_id, text, meta, vec in zip(ids, docs, metas, vectors):
            meta = meta or {}
            rows.append(
                _Row(
                    id=doc_id,
                    doc=str(meta.get("doc", "")),
                    section=str(meta.get("section", "")),
                    text=text or "",
                    embedding=list(vec) if vec is not None else [],
                )
            )
        return rows

    def _reset(self) -> None:
        try:
            names = [c.name for c in self._client.list_collections()]
        except Exception as exc:
            raise StoreError("chroma read failed") from exc
        if COLLECTION in names:
            self._client.delete_collection(COLLECTION)
        self._client.create_collection(
            name=COLLECTION,
            metadata={"hnsw:space": "cosine"},
            embedding_function=_StoredVectors(),
        )

    def _collection(self):
        if self._client is None:
            raise StoreError("index is closed")
        return self._client.get_collection(COLLECTION, embedding_function=_StoredVectors())

    def _existing(self):
        if self._client is None:
            raise StoreError("index is closed")
        names = [c.name for c in self._client.list_collections()]
        if COLLECTION not in names:
            return None
        return self._client.get_collection(COLLECTION, embedding_function=_StoredVectors())


def _bm25_rank(rows: list[_Row], question: str) -> list[str]:
    query = tokens(question)
    if not query:
        return []
    corpus = [tokens(row.text) or ["__empty__"] for row in rows]
    try:
        model = BM25Okapi(corpus)
        # The stock idf is ~0 when a token sits in one of two chunks, so an error
        # code scores nothing on a small folder. Lucene's form stays positive.
        _lucene_idf(model)
        scores = model.get_scores(query)
    except Exception as exc:
        raise StoreError("bm25 failed") from exc
    ranked = sorted(
        ((float(score), row.id) for score, row in zip(scores, rows) if score > 0),
        key=lambda pair: (-pair[0], pair[1]),
    )
    return [doc_id for _, doc_id in ranked]


def _lucene_idf(model: BM25Okapi) -> None:
    df: dict[str, int] = {}
    for doc in model.doc_freqs:
        for word in doc:
            df[word] = df.get(word, 0) + 1
    n = model.corpus_size
    for word, freq in df.items():
        model.idf[word] = math.log(1.0 + (n - freq + 0.5) / (freq + 0.5))


def _store_vec(vec: list[float]) -> list[float]:
    if not vec:
        raise StoreError("empty embedding")
    if norm(vec) < 1e-9:
        # Cosine on a true zero vector is undefined. Keep a hair of length so the
        # row can be stored; search ignores a zero query before this matters.
        stored = [0.0] * len(vec)
        stored[-1] = 1e-6
        return stored
    return [float(x) for x in vec]
