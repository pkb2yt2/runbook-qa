"""Reproducible data, training, evaluation, and serving commands."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import tempfile
from pathlib import Path

import httpx

from runbook_qa.credit.data import CreditStore, DataError
from runbook_qa.credit.demo import make_demo
from runbook_qa.credit.model import ModelError, RiskModel, train
from runbook_qa.credit.uci import download_uci, read_uci
from runbook_qa.embed import LexicalEmbedder, OnnxMiniLMEmbedder
from runbook_qa.evaluation import evaluate_retrieval
from runbook_qa.index import Index, StoreError

RESOURCES = Path(__file__).parent / "resources"


def parser():
    root = argparse.ArgumentParser(
        description="Customer evidence, credit-risk models, and sample policy search."
    )
    sub = root.add_subparsers(dest="command", required=True)
    for name in (
        "demo",
        "import-uci",
        "train",
        "index",
        "evaluate",
        "serve",
        "score",
        "drift",
        "export-mlflow",
    ):
        command = sub.add_parser(name)
        command.add_argument("--workspace", type=Path, default=Path("data/demo"))
        if name in {"demo", "index", "evaluate", "serve"}:
            command.add_argument("--embedding", choices=("lexical", "minilm"), default="lexical")
            command.add_argument("--embedding-cache", type=Path, default=Path("data/embedding-model"))
            command.add_argument("--policies", type=Path, default=RESOURCES / "policies")
        if name in {"demo", "evaluate"}:
            command.add_argument("--questions", type=Path, default=RESOURCES / "questions.json")
        if name in {"demo", "train"}:
            command.add_argument("--seed", type=int, default=42)
        if name == "demo":
            command.add_argument("--customers", type=int, default=1200)
        if name == "import-uci":
            command.add_argument("--file", type=Path)
            command.add_argument("--download", action="store_true")
        if name == "serve":
            command.add_argument("--host", default="127.0.0.1")
            command.add_argument("--port", type=int, default=8000)
        if name == "score":
            command.add_argument("--output", type=Path, required=True)
        if name == "export-mlflow":
            command.add_argument("--tracking-uri")
    download = sub.add_parser("download-embeddings")
    download.add_argument("--cache", type=Path, default=Path("data/embedding-model"))
    return root


def _index(args):
    embedder = LexicalEmbedder() if args.embedding == "lexical" else OnnxMiniLMEmbedder(args.embedding_cache)
    return Index(args.workspace / ("index-" + args.embedding), embedder)


def _evaluate(args, index):
    questions = json.loads(args.questions.read_text(encoding="utf-8"))
    modes = ("bm25",) if args.embedding == "lexical" else ("bm25", "vector", "hybrid")
    report = evaluate_retrieval(index, questions, modes=modes)
    path = args.workspace / "retrieval-evaluation.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def execute(args):
    if args.command == "download-embeddings":
        model = OnnxMiniLMEmbedder(args.cache, allow_download=True)
        model.embed(["Confirm the model is ready."])
        return {"embedding": model.name, "cache": str(args.cache.resolve())}
    workspace = args.workspace
    workspace.mkdir(parents=True, exist_ok=True)
    store = CreditStore(workspace / "credit.sqlite")
    models = workspace / "models"
    if args.command == "demo":
        c, p, o, metadata = make_demo(args.customers, seed=args.seed)
        store.replace(c, p, o, metadata=metadata)
        report = train(store, models, seed=args.seed)
        index = _index(args)
        try:
            index.ingest_tree(args.policies)
            _evaluate(args, index)
        finally:
            index.close()
        return {
            "customers": len(c),
            "synthetic": True,
            "run_id": report["run_id"],
            "selected_model": report["selected_model"],
            "workspace": str(workspace.resolve()),
        }
    if args.command == "import-uci":
        if not args.file and not args.download:
            raise DataError("Use --file PATH or --download to import the public UCI dataset.")
        path = args.file or download_uci(workspace / "raw" / "uci-credit.zip")
        c, p, o, metadata = read_uci(path)
        return store.replace(c, p, o, metadata=metadata)
    if args.command == "train":
        report = train(store, models, seed=args.seed)
        return {key: report[key] for key in ("run_id", "selected_model", "test")}
    if args.command in {"index", "evaluate"}:
        index = _index(args)
        try:
            if args.command == "index":
                result = index.ingest_tree(args.policies)
                return {
                    "added": result.added,
                    "unchanged": result.unchanged,
                    "generation": index.generation,
                    "embedding": index.embedding_name,
                }
            return _evaluate(args, index)
        finally:
            index.close()
    if args.command == "score":
        destination = args.output.resolve()
        root = workspace.resolve()
        protected = [root / name for name in ("models", "raw", "index-lexical", "index-minilm")]
        if destination.suffix.lower() != ".csv" or any(destination.is_relative_to(p) for p in protected):
            raise DataError("Choose a CSV output path outside database, model, raw-data, and index storage.")
        if destination.exists():
            raise DataError("The output already exists. Choose a new CSV filename.")
        model = RiskModel.load(models)
        snapshot = store.snapshot()
        model.assert_dataset(snapshot.metadata.get("fingerprint", ""))
        frame = snapshot.frame
        import pandas as pd

        scores = model.score(frame, explain=False)
        output = pd.DataFrame(
            [
                {k: row[k] for k in ("customer_id", "probability", "run_id", "feature_version")}
                for row in scores
            ]
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".tmp", delete=False) as handle:
            temp = Path(handle.name)
        try:
            output.to_csv(temp, index=False)
            os.replace(temp, destination)
        finally:
            temp.unlink(missing_ok=True)
        return {"scored": len(scores), "output": str(args.output.resolve()), "run_id": model.report["run_id"]}
    if args.command == "drift":
        from runbook_qa.credit.metrics import drift_report

        model = RiskModel.load(models)
        return drift_report(store.features(), model.reference)
    if args.command == "export-mlflow":
        from runbook_qa.credit.tracking import export_run

        return export_run(
            models, args.tracking_uri or "sqlite:///" + (workspace / "mlflow.sqlite").resolve().as_posix()
        )
    if args.command == "serve":
        import uvicorn

        from runbook_qa.analyst import AuthSettings, create_analyst_app

        auth = AuthSettings(os.getenv("ANALYST_API_KEY", ""), os.getenv("ADMIN_API_KEY", ""))
        if args.host not in {"127.0.0.1", "localhost", "::1"} and not auth.enabled:
            raise ValueError("Set analyst/admin API keys before binding beyond localhost.")
        if not 1 <= args.port <= 65535:
            raise ValueError("port must be between 1 and 65535")
        if not store.metadata():
            raise DataError("No customer data is available. Run the demo or import-uci command first.")
        index = _index(args)
        app = create_analyst_app(store, models, index, args.policies, auth=auth)
        try:
            uvicorn.run(app, host=args.host, port=args.port)
        finally:
            index.close()
        return None
    raise ValueError("unknown command")


def main(argv=None):
    args = parser().parse_args(argv if argv is not None else sys.argv[1:] or ["serve"])
    try:
        result = execute(args)
    except (
        DataError,
        ModelError,
        StoreError,
        ValueError,
        OSError,
        sqlite3.Error,
        httpx.HTTPError,
        ImportError,
    ) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    if result is not None:
        print(json.dumps(result, indent=2, allow_nan=False))
    return 0
