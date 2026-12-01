# Development log
Plan: docs/superpowers/plans/2026-12-01-credit-analyst.md

- Baseline: 24 passed, 1 optional embedding test skipped. One dependency deprecation warning.
- User approved the integrated project and requested implementation in this checkout. Work will stay here on a feature branch; no additional worktree or publication.
- Default: local SQLite, offline synthetic data, extractive policy answers. These keep the demonstration reproducible without external services.
- Preflight: API consumes CreditStore features and RiskModel artifacts; use one explicit feature schema and fingerprint across training and serving. Policy catalog filters feed ranking before prompt construction.

## Completed implementation
- Added validated relational imports, snapshot-safe SQL features, deterministic synthetic data, and the official UCI adapter.
- Added disjoint customer splits, logistic/tree comparison, training-only calibration and preprocessing, immutable artifacts, measured sensitivities, drift checks, and real MLflow export.
- Added policy catalogs, access/date/product filters, atomic index publication, exact-quote answers, optional ONNX MiniLM, and separate development/regression evaluations.
- Added the local analyst UI, API roles, audit events, CLI commands, package resources, build configuration, and CI.
- Ran the public UCI experiment on 30,000 customers and 180,000 monthly records. Selected calibrated tree: test ROC-AUC 0.780918, log loss 0.427883.
- Evaluated all three retrieval methods with real MiniLM weights. Hybrid recall@3: 0.861111 on 36 answerable cases within a 42-case regression set.

## Review fixes and verification
A fresh read-only review found mixed dataset reads during concurrent imports, admin evaluation details exposed to analysts, unsafe CSV destinations, stale retrieval reports, noncanonical policy dates, stale UI metrics, and a disabled control after a key change. Regression tests failed first, then passed after fixes. An additional cross-instance index refresh test caught and fixed stale generation reads.

The complete suite passed 93 tests without warnings or skips, with 86% Python statement coverage. Browser flows used real Chrome; embedding tests used cached real MiniLM; tracking tests used a real SQLite MLflow store. Visual inspection found an encoding blemish after the full run; it was corrected and all three browser tests passed again.

The wheel ran a fresh demo and API checks from a temporary directory outside the source tree. Lint, dependency checks, and package builds passed. Raw data, model files, local tracking databases, and caches remain ignored. Measured evidence is summarized under docs/results/.

Docker was unavailable, so the image was not executed. GitHub CI is configured but was not remotely run. Work remains on the credit-analyst branch in the requested checkout, without a push or deployment.
