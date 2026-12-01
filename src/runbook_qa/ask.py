"""Refuse on a weak match. Only then call the model, and only with the passages we kept."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Protocol

import httpx

from runbook_qa import REFUSAL
from runbook_qa.index import Hit, Index, StoreError

log = logging.getLogger("runbook_qa")


class ModelError(Exception):
    pass


class Model(Protocol):
    def complete(self, prompt: str) -> str: ...


@dataclass(frozen=True)
class Citation:
    doc: str
    section: str
    score: float


@dataclass(frozen=True)
class Answer:
    answer: str
    refused: bool
    citations: list[Citation]


def build_prompt(question: str, hits: list[Hit]) -> str:
    blocks = []
    for hit in hits:
        blocks.append(f"[{hit.doc} / {hit.section}]\n{hit.text}")
    passages = "\n\n".join(blocks)
    return (
        "Answer the question using only the passages.\n"
        "If they don't contain the answer, say you don't know.\n\n"
        f"Passages:\n{passages}\n\n"
        f"Question: {question}\n"
    )


def answer_question(index: Index, model: Model, question: str, limit: int = 4) -> Answer:
    try:
        hits = index.search(question, limit=limit)
    except StoreError:
        raise
    if not hits:
        log.info("ask refused=true doc= section= score=0")
        return Answer(answer=REFUSAL, refused=True, citations=[])

    best = hits[0]
    log.info(
        "ask refused=false doc=%s section=%s score=%.4f",
        best.doc,
        best.section,
        best.score,
    )
    if model is None:
        return Answer(
            answer="\n\n".join(hit.text.split("\n", 1)[-1] for hit in hits),
            refused=False,
            citations=[Citation(doc=h.doc, section=h.section, score=h.score) for h in hits],
        )
    prompt = build_prompt(question, hits)
    try:
        text = model.complete(prompt).strip()
    except ModelError:
        raise
    except Exception as exc:
        raise ModelError("model call failed") from exc
    if not text:
        raise ModelError("empty model response")
    citations = [Citation(doc=hit.doc, section=hit.section, score=hit.score) for hit in hits]
    return Answer(answer=text, refused=False, citations=citations)


class HttpModel:
    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        transport: httpx.BaseTransport | None = None,
        timeout: float = 30.0,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.transport = transport
        self.timeout = timeout

    def complete(self, prompt: str) -> str:
        if not self.api_key:
            raise ModelError("no api key")
        payload = {
            "model": self.model,
            "temperature": 0,
            "messages": [{"role": "user", "content": prompt}],
        }
        try:
            with httpx.Client(transport=self.transport, timeout=self.timeout) as client:
                response = client.post(
                    f"{self.base_url}/chat/completions",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json=payload,
                )
        except httpx.HTTPError as exc:
            raise ModelError("model call failed") from exc
        if response.status_code >= 400:
            raise ModelError("model call failed")
        try:
            body = response.json()
            return str(body["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise ModelError("model call failed") from exc
