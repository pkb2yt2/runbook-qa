"""HTTP front. The index and the model are passed in so tests don't need a key."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from runbook_qa.ask import Answer, Model, ModelError, answer_question
from runbook_qa.index import Index, IngestResult, StoreError

MAX_QUESTION_CHARS = 2000


class AskBody(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)

    @field_validator("question")
    @classmethod
    def not_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("empty question")
        return stripped


class CitationBody(BaseModel):
    doc: str
    section: str
    score: float


class AskResponse(BaseModel):
    answer: str
    refused: bool
    citations: list[CitationBody]


class IngestResponse(BaseModel):
    added: int
    unchanged: int


def create_app(index: Index, model: Model, runbook_dir: Path) -> FastAPI:
    app = FastAPI()
    folder = Path(runbook_dir)

    @app.get("/health")
    def health() -> dict[str, bool]:
        return {"ok": True}

    @app.post("/ingest", response_model=IngestResponse)
    def ingest() -> IngestResult:
        try:
            return index.ingest_tree(folder)
        except StoreError as exc:
            raise HTTPException(status_code=503, detail="upstream failed") from exc

    @app.post("/ask", response_model=AskResponse)
    def ask(body: AskBody) -> Answer:
        try:
            return answer_question(index, model, body.question)
        except (StoreError, ModelError) as exc:
            raise HTTPException(status_code=503, detail="upstream failed") from exc

    return app
