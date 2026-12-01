# Credit analyst implementation plan

> Use superpowers:executing-plans for inline implementation. Keep a fresh review for the final integrated result.

**Goal:** Extend runbook-qa into a reproducible credit-risk analyst project with evaluated policy retrieval.
**Architecture:** One Python service, separate data/model/retrieval modules, offline demo and optional public benchmark.
**Tech Stack:** SQLite, pandas, scikit-learn, Chroma, BM25, FastAPI, plain HTML/CSS/JavaScript.
**Spec:** docs/superpowers/specs/2026-12-01-credit-analyst-design.md

## Global constraints
Python >=3.11. Preserve original runbook contracts. No API key required for the demo. Local-only default server. Plain wording. Explicit synthetic/public-data provenance. No fabricated metrics. Work in the requested repository.

## Review focus
1. Future or late-arriving observations must not enter snapshot features.
2. Training and serving must reject mismatched feature/dataset artifacts.
3. Failed ingestion must preserve the last usable document generation.
4. Permissions and effective dates must be applied before retrieval and generation.
5. Missing data, malformed input, and unavailable optional dependencies must produce useful errors.

## Task 1: Relational data and features
Files: credit/data.py, credit/features.py, credit/demo.py, credit/uci.py under src/runbook_qa; tests/test_credit_data.py.
Interface: CreditStore(path).replace(customers, payments, outcomes, metadata); .features() -> DataFrame; .customers() / .customer(id); feature names and version constants.
- [x] Write tests for known SQL aggregates, future/late records, duplicates, missing parents, nonfinite values, all-or-nothing replacement, and deterministic demo.
- [x] Run these tests and observe the missing behavior.
- [x] Implement canonical schemas, validation, SQL feature query, synthetic generator, and UCI adapter.
- [x] Run focused tests and existing suite.

## Task 2: Risk modelling and experiment artifacts
Files: credit/model.py, credit/metrics.py, credit/tracking.py; tests/test_credit_model.py.
Consumes: CreditStore.features(); explicit FEATURE_NAMES.
Produces: train(store, artifact_dir, seed) -> report; RiskModel.load(artifact_dir).score(frame) -> records; drift report.
- [x] Write tests for disjoint customer splits, training-only preprocessing, bounded predictions, stable reload, no target in features, corrupt artifacts, and missing models.
- [x] Observe failures, implement logistic/tree comparison and validation selection, local run tracking, model fingerprint checks, batch scoring, measured sensitivities, calibration and drift.
- [x] Run focused tests and full suite.

## Task 3: Policy retrieval and ingestion safety
Files: chunk.py, index.py, policies.py, policy_answers.py; tests/test_policies.py, tests/test_index_safety.py.
Consumes: existing embedder interface and Chunk.
Produces: index.search(question, ..., filters/mode) and grounded policy evidence with lineage.
- [x] Reproduce interrupted-write, access/date filtering, weak lexical matches, metadata changes, embedding mismatch, and citation support errors.
- [x] Implement metadata catalogs, immutable generations with atomic pointer switch, filtered ranking, and extractive evidence answers.
- [x] Preserve legacy runbook tests; run all retrieval tests.

## Task 4: Analyst API, interface, CLI, evaluations
Files: analyst.py, cli.py, static/*, evaluation.py, policies/*, eval/policies.json, tests/test_analyst.py, tests/test_evaluation.py, tests/test_cli.py.
Consumes: validated stores, RiskModel, policy retrieval.
- [x] Test customer lookup, unknown IDs, authentication/role denial, audit persistence, invalid input, missing model, no-key demo, and CLI output.
- [x] Implement local analyst UI and commands for demo, import, train, batch score, evaluate, serve, and optional MLflow export.
- [x] Add representative fictional policies and independent labeled evaluation questions.
- [x] Exercise API and browser flows; run synthetic and UCI training and real embedding evaluation if available.

## Task 5: Packaging, documentation, final review
Files: README.md, docs/*, pyproject.toml, requirements*.txt, Dockerfile, .github/workflows/tests.yml.
- [x] Document quickstart, feature definitions, dataset/model cards, experiment interpretation, failure recovery, and honest CV wording.
- [x] Run all tests, lint, package build/install check, benchmark evaluation, and startup smoke tests.
- [x] Obtain fresh read-only code review, fix actionable findings with regression tests, rerun affected checks.
- [x] Leave changes in the requested checkout and report evidence and limits. No push or deployment.

## Implementation notes
- Bundled policies and evaluation questions live under src/runbook_qa/resources so the installed wheel works outside the repository.
- Policy catalog validation is in policy_catalog.py; evidence responses are in policies.py. No separate policy_answers.py was needed.
- The SQL result includes the label for training assembly, but only the explicit FEATURE_NAMES whitelist enters the estimator. The label is never a predictor.
- MiniLM runs through Chroma's ONNX runtime. The default lexical mode does not download weights; the optional sentence-transformers adapter remains available.
- Fresh review completed and all actionable findings were reproduced and fixed. Complete suite: 93 passed; final browser correction: 3 passed. See docs/results.md for evidence and execution limits.
