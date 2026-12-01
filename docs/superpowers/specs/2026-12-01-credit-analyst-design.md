# Credit analyst assistant

The user approved expanding runbook-qa into one CV project covering customer data, credit-risk modelling, policy retrieval, evaluation, and serving. Work stays in D:/Project/Github/runbook-qa.

## Intent
An analyst selects a customer, inspects repayment features and a predicted probability of next-month default, and looks up relevant policy evidence. Model outputs are computed by the risk pipeline; language generation cannot change a score or authorize a lending decision. Code, interface text, and documentation use plain language.

## Approach
Extend the existing Python service in one repository. Retain the original runbook endpoints and tests. Use SQLite for relational customer/history data and SQL feature engineering, scikit-learn for a logistic baseline and tree challenger, the existing Chroma/BM25/MiniLM retrieval components for documents, FastAPI for serving, and a small local HTML interface.
Alternatives considered: a separate credit platform duplicates the existing service; RAG-only improvements leave structured ML uncovered. The accepted integrated extension reuses the service while covering both halves of the job description.

## Data and model
- A deterministic synthetic demo runs without credentials or downloads. It is labeled synthetic everywhere.
- A UCI credit-card dataset adapter supports a real public benchmark, with source attribution, checksum, and dataset card. No personal names or protected attributes enter model features.
- Canonical customer, monthly repayment, and outcome tables. Validate identifiers, dates, finite values, uniqueness, foreign keys, and target range before replacing data.
- SQL features use only observations known at each snapshot; outcomes never enter the predictor whitelist. Feature definitions are versioned.
- Split by customer with a frozen seed and disjoint train/validation/test sets. Fit preprocessing on train only, choose models on validation only, report final test metrics separately. UCI is a static cohort: do not claim temporal validation.
- Log parameters, dataset/feature fingerprints, split membership, metrics, and immutable run artifacts locally; offer MLflow export.
- ROC-AUC, average precision, log loss, Brier score, calibration bins, and error examples. Explanations are measured feature sensitivities and explicitly not causal or additive.
- Single and batch scoring, feature lineage, drift summaries against training reference, and audit records.

## Retrieval
- Keep headings, document metadata, versions, effective dates, product, and role permissions.
- Filter before ranking. Select active policy versions and prevent hidden documents entering prompts or citations.
- Compare BM25, vector, and hybrid retrieval on labeled questions, including paraphrases and unanswerable questions.
- Default analyst answers quote retrieved evidence, requiring no API key. The legacy optional generator remains isolated from the analyst workflow; only the extractive route reports checked source support.
- Publish a rebuilt collection only after validation and persistence succeed. Failed ingestion leaves the current collection usable. Persist embedding identity and reject incompatible reopen.
- Report Recall@k, MRR, refusal behavior, and citation support separately. MiniLM results are reported only when the real model ran.

## Serving and interface
Local demo binds to 127.0.0.1. Optional analyst/admin API keys enforce roles; administrative writes are protected when authentication is configured. The interface shows customer history, features, model results, policy evidence, evaluation results, and natural error messages. No secrets, raw exception strings, or HTML from user data are rendered.
Use the existing /health, /ask, /ingest routes and add /api/customer, model, policy, and audit routes. Heavy training/import operations are CLI tasks rather than request handlers.

## Verification
Preserve old behavior where valid. Add tests for invalid and future-dated records, duplicate entities, split leakage, finite metrics, artifact mismatch, interrupted ingestion, permission/date filters, unknown customers, missing artifacts, input validation, and service integration. Run actual synthetic and public-data pipelines, retrieval evaluations, a browser smoke test when available, packaging checks, lint, and the complete suite.
Document measured results and remaining limits. No claims of bug-free software, production-scale operation, regulatory compliance, or real-world lending suitability.

## Decisions delegated to implementation
Exact module boundaries, UI layout, sensible demo defaults, and test fixtures. Keep dependency count modest and all network activity explicit.
