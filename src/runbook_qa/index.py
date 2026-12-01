"""Chroma for vectors, BM25 for exact tokens, RRF so the two ranks can share a score."""

from __future__ import annotations

import json
import math
import os
import re
import threading
import uuid
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

# Chroma phones home on import unless this is set first.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

import chromadb
from rank_bm25 import BM25Okapi

from runbook_qa.chunk import Chunk, load_dir
from runbook_qa.embed import Embedder, norm, tokens
from runbook_qa.policy_catalog import visible_rows

# Frozen. Rank-1 on one list is 1/61. We keep a hit if it is at least rank 3
# on one list (1/63), or better when both lists agree.
RRF_K = 60
MIN_FUSED = 1.0 / (RRF_K + 3)
# Chroma distance is 1 - cosine similarity. Selected on the separate development set.
MAX_COSINE_DISTANCE = 0.55
COLLECTION = "runbooks"


class StoreError(Exception):
    pass


@dataclass(frozen=True)
class Hit:
    doc: str
    section: str
    text: str
    score: float
    policy: dict = field(default_factory=dict)
    generation: str = ""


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
    policy: dict = field(default_factory=dict)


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
        self._lock = threading.RLock()
        self._manifest = self.path / "active.json"
        self._active = COLLECTION
        self.embedding_name = str(
            getattr(embedder, "name", type(embedder).__module__ + "." + type(embedder).__qualname__)
        )
        self._read_manifest()

    def _read_manifest(self):
        if self._manifest.exists():
            try:
                manifest = json.loads(self._manifest.read_text(encoding="utf-8"))
                if manifest["embedding"] != self.embedding_name:
                    raise StoreError("embedding model changed; rebuild using a separate index directory")
                self._active = manifest["collection"]
            except (OSError, ValueError, KeyError) as exc:
                raise StoreError("index manifest is unreadable") from exc

    def close(self) -> None:
        # PersistentClient holds sqlite. Windows won't delete the temp dir until we drop it.
        self._client = None

    def ingest_tree(self, folder: Path) -> IngestResult:
        try:
            chunks = load_dir(folder)
        except (FileNotFoundError, ValueError, OSError) as exc:
            raise StoreError(str(exc)) from exc
        return self.ingest_chunks(chunks)

    def ingest_chunks(self, chunks: list[Chunk]) -> IngestResult:
        with self._lock:
            return self._ingest_chunks(chunks)

    def _ingest_chunks(self, chunks: list[Chunk]) -> IngestResult:
        self._read_manifest()
        previous = {row.id for row in self._rows()}
        unique = list({chunk.digest: chunk for chunk in reversed(chunks)}.values())
        unique.reverse()
        try:
            vectors = self.embedder.embed([c.text for c in unique]) if unique else []
            if len(vectors) != len(unique):
                raise ValueError("embedding count differs from chunk count")
            dimensions = {len(v) for v in vectors}
            if vectors and (len(dimensions) != 1 or 0 in dimensions):
                raise ValueError("embedding dimensions differ")
            if any(not math.isfinite(float(x)) for vector in vectors for x in vector):
                raise ValueError("embedding values must be finite")
        except Exception as exc:
            raise StoreError("embed failed or returned invalid vectors") from exc

        # A generation is immutable once published. Readers keep the previous
        # collection until the new one and its manifest are both ready.
        generation = "runbooks-" + uuid.uuid4().hex
        temp_manifest = self.path / (generation + ".tmp")
        try:
            collection = self._client.create_collection(
                name=generation,
                metadata={"hnsw:space": "cosine"},
                embedding_function=_StoredVectors(),
            )
            for start in range(0, len(unique), 1000):
                batch = unique[start : start + 1000]
                collection.add(
                    ids=[c.digest for c in batch],
                    documents=[c.text for c in batch],
                    metadatas=[
                        {
                            "doc": c.doc,
                            "section": c.section,
                            "chunk_id": c.digest,
                            "policy": json.dumps(c.policy, sort_keys=True),
                        }
                        for c in batch
                    ],
                    embeddings=[_store_vec(v) for v in vectors[start : start + 1000]],
                )
            manifest = {"collection": generation, "embedding": self.embedding_name, "chunks": len(unique)}
            with temp_manifest.open("w", encoding="utf-8") as stream:
                json.dump(manifest, stream)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp_manifest, self._manifest)
        except Exception as exc:
            if temp_manifest.exists():
                temp_manifest.unlink()
            raise StoreError("index rebuild failed; previous generation retained") from exc
        self._active = generation
        added = sum(c.digest not in previous for c in unique)
        return IngestResult(added=added, unchanged=len(chunks) - added)

    @property
    def generation(self):
        with self._lock:
            self._read_manifest()
            return self._active

    def search(
        self, question: str, limit: int = 4, *, role="analyst", product=None, as_of=None, mode="hybrid"
    ) -> list[Hit]:
        with self._lock:
            self._read_manifest()
            if role not in {"analyst", "admin"} or mode not in {"bm25", "vector", "hybrid"}:
                raise ValueError("unknown role or search mode")
            if product not in {None, "credit_card", "personal_loan", "general"}:
                raise ValueError("unknown product")
            stamp = date.fromisoformat(as_of).isoformat() if as_of else date.today().isoformat()
            rows = visible_rows(self._rows(), role, product, stamp)
            return self._search(question, limit, rows, mode)

    def _search(self, question: str, limit: int, rows, mode) -> list[Hit]:
        codes = re.findall(r"\b[A-Z][A-Z0-9]*-[A-Z0-9]+\b", question)
        if codes:
            rows = [row for row in rows if all(code.lower() in tokens(row.text) for code in codes)]
        if not rows or limit <= 0:
            return []

        lexical = _bm25_rank(rows, question) if mode != "vector" else []
        vector = self._vector_rank(rows, question) if mode != "bm25" else []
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
                Hit(
                    doc=row.doc,
                    section=row.section,
                    text=row.text,
                    score=scores[item],
                    policy=row.policy,
                    generation=self._active,
                )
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
                **(
                    {"where": {"chunk_id": {"$in": [row.id for row in rows]}}}
                    if self._active != COLLECTION
                    else {}
                ),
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
        ranked = [doc_id for doc_id, dist in zip(ids, distances, strict=True) if dist <= MAX_COSINE_DISTANCE]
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
        for doc_id, text, meta, vec in zip(ids, docs, metas, vectors, strict=True):
            meta = meta or {}
            rows.append(
                _Row(
                    id=doc_id,
                    doc=str(meta.get("doc", "")),
                    section=str(meta.get("section", "")),
                    text=text or "",
                    embedding=list(vec) if vec is not None else [],
                    policy=json.loads(meta.get("policy", "{}")),
                )
            )
        return rows

    def _collection(self):
        if self._client is None:
            raise StoreError("index is closed")
        return self._client.get_collection(self._active, embedding_function=_StoredVectors())

    def _existing(self):
        if self._client is None:
            raise StoreError("index is closed")
        names = [c.name for c in self._client.list_collections()]
        if self._active not in names:
            return None
        return self._client.get_collection(self._active, embedding_function=_StoredVectors())


def _bm25_rank(rows: list[_Row], question: str) -> list[str]:
    stopwords = set(
        "a an the is are was were be been to of and or in on at for from with it its this that these those what when where which who how do does did can could should would i we you me my our your before after about as by than then there not".split()
    )
    query = [token for token in tokens(question) if token not in stopwords]
    if not query:
        return []
    required_overlap = 1 if len(set(query)) < 3 or re.search(r"\b[A-Z][A-Z0-9]*-[A-Z0-9]+\b", question) else 2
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
        (
            (float(score), row.id)
            for score, row in zip(scores, rows, strict=True)
            if score > 0 and len(set(query) & set(tokens(row.text))) >= required_overlap
        ),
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
