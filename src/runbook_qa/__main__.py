"""Start the API. Needs MiniLM weights and, for real answers, OPENAI_API_KEY."""

from __future__ import annotations

import os
from pathlib import Path

import uvicorn

from runbook_qa.api import create_app
from runbook_qa.ask import HttpModel
from runbook_qa.embed import MiniLMEmbedder
from runbook_qa.index import Index


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    runbook_dir = Path(os.environ.get("RUNBOOK_DIR", root / "runbooks"))
    chroma_dir = Path(os.environ.get("CHROMA_DIR", root / "data" / "chroma"))
    index = Index(chroma_dir, MiniLMEmbedder())
    model = HttpModel(
        api_key=os.environ.get("OPENAI_API_KEY", ""),
        base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
    )
    app = create_app(index, model, runbook_dir)
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("PORT", "8000")))


if __name__ == "__main__":
    main()
