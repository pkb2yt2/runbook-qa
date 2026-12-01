"""Analyst endpoints share the validated feature pipeline and policy index."""

from __future__ import annotations

import hmac
import json
import sqlite3
import threading
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from fastapi import HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.middleware.trustedhost import TrustedHostMiddleware

from runbook_qa.api import create_app
from runbook_qa.credit.features import FEATURE_DEFINITIONS, FEATURE_VERSION
from runbook_qa.credit.metrics import drift_report
from runbook_qa.credit.model import ModelError, RiskModel
from runbook_qa.index import StoreError
from runbook_qa.policies import policy_answer


@dataclass(frozen=True)
class AuthSettings:
    analyst_key: str = ""
    admin_key: str = ""

    def __post_init__(self):
        if self.analyst_key and self.analyst_key == self.admin_key:
            raise ValueError("analyst and admin keys must be different")

    @property
    def enabled(self):
        return bool(self.analyst_key or self.admin_key)

    def role(self, key):
        if not self.enabled:
            return "analyst"
        if key and self.admin_key and hmac.compare_digest(key, self.admin_key):
            return "admin"
        if key and self.analyst_key and hmac.compare_digest(key, self.analyst_key):
            return "analyst"
        return None


class PolicyQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=2000)
    customer_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,64}$")
    product: Literal["credit_card", "personal_loan", "general"] | None = None
    as_of: date | None = None
    mode: Literal["bm25", "vector", "hybrid"] = "hybrid"

    @field_validator("question")
    @classmethod
    def question_not_blank(cls, value):
        if not value.strip():
            raise ValueError("Enter a question.")
        return value.strip()


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    customer_ids: list[str] = Field(min_length=1, max_length=100)

    @field_validator("customer_ids")
    @classmethod
    def unique_ids(cls, values):
        import re

        if len(values) != len(set(values)) or any(
            not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", v) for v in values
        ):
            raise ValueError("Use distinct, valid customer IDs.")
        return values


def create_analyst_app(store, artifact_dir, index, policy_dir, auth=None, evaluation_path=None):
    auth = auth or AuthSettings()
    artifact_dir = Path(artifact_dir)
    app = create_app(index, None, policy_dir)
    app.title = "Credit analyst"
    app.description = "Customer repayment evidence, risk estimates, and versioned sample policies."
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "[::1]", "testserver"])
    static = Path(__file__).parent / "static"
    app.mount("/static", StaticFiles(directory=static), name="static")
    lock = threading.RLock()
    cache = {"model": None, "pointer": None, "snapshot": None}

    @app.middleware("http")
    async def access(request: Request, call_next):
        path = request.url.path
        origin = request.headers.get("origin")
        if origin and urlparse(origin).netloc != request.url.netloc:
            return JSONResponse(
                {"detail": "This service accepts same-origin requests only."}, status_code=403
            )
        public = path in {"/", "/health"} or path.startswith("/static/")
        role = auth.role(request.headers.get("x-api-key", ""))
        if not public and role is None:
            response = JSONResponse({"detail": "Enter a valid API key."}, status_code=401)
        elif auth.enabled and (path == "/ingest" or path == "/api/audit") and role != "admin":
            response = JSONResponse({"detail": "This action needs an admin key."}, status_code=403)
        else:
            request.state.role = role or "analyst"
            response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self'; "
            "img-src 'self' data:; object-src 'none'; frame-ancestors 'none'; base-uri 'none'"
        )
        return response

    @app.exception_handler(sqlite3.Error)
    async def database_error(request, exc):
        return JSONResponse({"detail": "The customer database is unavailable."}, status_code=503)

    def state(customer_id=None):
        with lock:
            pointer_path = artifact_dir / "current.json"
            pointer = pointer_path.read_bytes() if pointer_path.exists() else b""
            if cache["model"] is None or pointer != cache["pointer"]:
                cache["model"] = RiskModel.load(artifact_dir)
                cache["pointer"] = pointer
            snapshot = store.snapshot(customer_id=customer_id, cached=cache["snapshot"])
            if customer_id and snapshot.customer is None:
                raise HTTPException(status_code=404, detail="Customer not found.")
            cache["model"].assert_dataset(snapshot.metadata.get("fingerprint", ""))
            cache["snapshot"] = snapshot
            return cache["model"], snapshot

    def model_state(customer_id=None):
        try:
            return state(customer_id)
        except (ModelError, OSError) as exc:
            detail = str(exc) if isinstance(exc, ModelError) else "Model files are unavailable."
            raise HTTPException(status_code=503, detail=detail) from exc

    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(static / "index.html")

    @app.get("/api/overview")
    def overview(request: Request):
        metadata = store.metadata()
        return {
            "dataset": metadata,
            "feature_version": FEATURE_VERSION,
            "feature_definitions": FEATURE_DEFINITIONS,
            "role": request.state.role,
            "authentication": auth.enabled,
            "policy_generation": index.generation,
            "embedding": index.embedding_name,
            "sample_policies": True,
        }

    @app.get("/api/customers")
    def customers(limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0)):
        return store.customer_page(limit, offset)

    @app.get("/api/customers/{customer_id}")
    def customer(customer_id: str, request: Request):
        model, snapshot = model_state(customer_id)
        found = snapshot.customer
        frame = snapshot.frame
        try:
            risk = model.score(frame.loc[frame["customer_id"] == customer_id])[0]
        except (ModelError, IndexError) as exc:
            raise HTTPException(
                status_code=422, detail="This customer has insufficient payment history."
            ) from exc
        store.log(
            request.state.role,
            "risk_view",
            customer_id,
            {"run_id": risk["run_id"], "feature_version": FEATURE_VERSION},
        )
        return {"customer": found, "risk": risk, "dataset": snapshot.metadata}

    @app.post("/api/score")
    def score(body: BatchRequest, request: Request):
        model, snapshot = model_state()
        frame = snapshot.frame
        indexed = frame.set_index("customer_id", drop=False)
        if not set(body.customer_ids).issubset(indexed.index):
            raise HTTPException(status_code=404, detail="One or more customers were not found.")
        try:
            scores = model.score(indexed.loc[body.customer_ids], explain=False)
        except ModelError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        store.log(
            request.state.role, "batch_score", "", {"count": len(scores), "run_id": model.report["run_id"]}
        )
        return {"scores": scores}

    @app.post("/api/policy/ask")
    def ask_policy(body: PolicyQuestion, request: Request):
        product = body.product
        stamp = body.as_of.isoformat() if body.as_of else None
        if body.customer_id:
            customer = store.customer(body.customer_id)
            if customer is None:
                raise HTTPException(status_code=404, detail="Customer not found.")
            product = product or customer["product"]
            stamp = stamp or customer["snapshot_date"]
        try:
            answer = policy_answer(
                index, body.question, role=request.state.role, product=product, as_of=stamp, mode=body.mode
            )
        except StoreError as exc:
            raise HTTPException(
                status_code=503, detail="Policy search is unavailable. Rebuild the index and retry."
            ) from exc
        store.log(
            request.state.role,
            "policy_lookup",
            body.customer_id or "",
            {
                "generation": answer["generation"],
                "as_of": stamp,
                "product": product,
                "refused": answer["refused"],
                "citations": [{"doc": c["doc"], "version": c["version"]} for c in answer["citations"]],
            },
        )
        return answer

    @app.get("/api/model")
    def model_report():
        model, _ = model_state()
        report = dict(model.report)
        report["split_counts"] = {key: len(value) for key, value in report.pop("splits").items()}
        return report

    @app.get("/api/drift")
    def drift():
        model, snapshot = model_state()
        frame = snapshot.frame
        return drift_report(frame, model.reference)

    @app.get("/api/evaluation")
    def retrieval_evaluation(request: Request):
        path = Path(evaluation_path) if evaluation_path else artifact_dir.parent / "retrieval-evaluation.json"
        if not path.is_file():
            return {"available": False, "message": "Run the evaluate command to compare retrieval methods."}
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise HTTPException(status_code=503, detail="The evaluation report could not be read.") from exc
        if report.get("generation") != index.generation or report.get("embedding") != index.embedding_name:
            return {
                "available": False,
                "stale": True,
                "message": "The policy index changed. Run evaluate with the active embedding to refresh results.",
            }
        details = request.state.role == "admin"
        if not details:
            for result in report["modes"].values():
                result.pop("cases", None)
        return {"available": True, "stale": False, "details_available": details, "report": report}

    @app.get("/api/audit")
    def audit(limit: int = Query(50, ge=1, le=200)):
        return {"events": store.audit(limit)}

    return app
