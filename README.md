# Credit analyst · runbook-qa

A local workspace for reviewing a customer's repayment history, estimating next-month default risk, and finding the policy that supports an analyst's next step.

This project extends the original runbook search service with a relational feature pipeline, two supervised models, evaluated policy retrieval, and a browser interface. The default demo runs without API keys or a paid model. Policy answers quote the source and include its version and effective date.

![Customer workspace](docs/images/customer-workspace.png)

## Run it

Python 3.11 or later. These commands use PowerShell and do not require activating the environment:

```powershell
cd D:\Project\Github\runbook-qa
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m runbook_qa demo
.\.venv\Scripts\python.exe -m runbook_qa serve
```

Open **http://127.0.0.1:8000**. Load `C00001`, review the history and estimate, then ask: “What does HARDSHIP-01 require?” Open **Evaluation** to see the model comparison, calibration, retrieval results, and data checks.

On Linux or macOS, use `.venv/bin/python`. The installed `credit-analyst` command provides the same CLI.

The demo creates 1,200 synthetic customers in `data/demo`. Running `demo` again replaces that workspace's dataset and publishes a new model. Use a separate `--workspace` to keep experiments apart.

## What is implemented

- **SQL features:** 16 repayment and utilization features, computed only from observations available at the customer snapshot. Training and serving use the same query and feature version.
- **Risk modelling:** logistic regression against a sigmoid-calibrated gradient-boosted tree model. Disjoint customer splits; training-only preprocessing; validation-based selection; a separate test report.
- **Model explanations:** measured changes when one feature is replaced with its training median. These are sensitivities, not causal effects or additive contributions.
- **Policy retrieval:** BM25, optional MiniLM vectors, and reciprocal-rank fusion. Product, role, and effective-date filters run before ranking.
- **Evidence and refusal:** source excerpts with citations; an explicit refusal when retrieval finds no adequate evidence.
- **Operational safeguards:** validated transactional imports, consistent database snapshots, immutable model/index generations, checksums, dataset compatibility checks, API roles, audit events, and stale-evaluation detection.
- **Evaluation:** model discrimination and calibration, retrieval recall/MRR/refusals, batch scoring, descriptive drift checks, and optional MLflow export.

The original `/health`, `/ingest`, and `/ask` routes remain available. The analyst interface uses `/api/policy/ask` for extractive evidence.

## Enable semantic retrieval

Download the MiniLM ONNX weights once, then index, evaluate, and serve with the same embedding option:

```powershell
.\.venv\Scripts\python.exe -m runbook_qa download-embeddings
.\.venv\Scripts\python.exe -m runbook_qa index --embedding minilm
.\.venv\Scripts\python.exe -m runbook_qa evaluate --embedding minilm
.\.venv\Scripts\python.exe -m runbook_qa serve --embedding minilm
```

The download is about 79 MB. Subsequent runs use the local cache. The default `lexical` mode is explicitly keyword-only; it does not pretend to provide semantic vectors.

## Reproduce the public-data experiment

The adapter imports the [UCI Default of Credit Card Clients dataset](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients), with 30,000 customers and six months of records.

```powershell
.\.venv\Scripts\python.exe -m runbook_qa import-uci --workspace data/uci --download
.\.venv\Scripts\python.exe -m runbook_qa train --workspace data/uci --seed 42
.\.venv\Scripts\python.exe -m runbook_qa index --workspace data/uci --embedding minilm
.\.venv\Scripts\python.exe -m runbook_qa evaluate --workspace data/uci --embedding minilm
.\.venv\Scripts\python.exe -m runbook_qa serve --workspace data/uci --embedding minilm
```

For a downloaded archive or spreadsheet, replace `--download` with `--file PATH`. Customer IDs are `U00001` through `U30000`. Amounts are in TWD. These are historical Taiwanese research data; they do not establish performance for current Indian lending.

Measured on the 6,000-customer test split:

| Selected model | ROC-AUC | Average precision | Log loss | Brier score |
| --- | ---: | ---: | ---: | ---: |
| Calibrated tree | 0.781 | 0.561 | 0.428 | 0.134 |

Policy retrieval on 42 authored cases, including 36 answerable questions:

| Method | Recall @ 3 | MRR | Unanswerable refusal |
| --- | ---: | ---: | ---: |
| BM25 | 83.3% | 0.815 | 6/6 |
| MiniLM vectors | 75.0% | 0.750 | 6/6 |
| Hybrid | 86.1% | 0.843 | 6/6 |

The benchmark still has misses. Exact quote support is 100% on this set, which verifies that excerpts exist in the source; it does not prove that every answer is relevant or complete. See [measured results](docs/results.md) for the protocol and evidence.

## Batch scoring and tracking

```powershell
.\.venv\Scripts\python.exe -m runbook_qa score --workspace data/uci --output data/uci/scores.csv
.\.venv\Scripts\python.exe -m runbook_qa drift --workspace data/uci
.\.venv\Scripts\python.exe -m pip install -e ".[tracking]"
.\.venv\Scripts\python.exe -m runbook_qa export-mlflow --workspace data/uci
```

CSV output must be a new filename outside protected model/index/raw storage. MLflow exports to a local SQLite tracking store by default; `--tracking-uri` selects another configured store. Run artifacts remain usable without MLflow.

## Access and API

Localhost demo mode needs no credentials. To enable roles, set different keys before starting the server:

```powershell
$env:ANALYST_API_KEY = "replace-with-a-long-random-analyst-key"
$env:ADMIN_API_KEY = "replace-with-a-different-long-random-admin-key"
.\.venv\Scripts\python.exe -m runbook_qa serve
```

Enter the relevant key under **Access key**, or send it as `X-API-Key`. Keys stay in the browser tab's memory. With authentication enabled, ingestion and audit access require an admin key. Detailed evaluation cases also require an admin key; analysts receive aggregate metrics. The `.env.example` file documents variables but is not loaded automatically.

API documentation is at `/docs`. Endpoint examples and recovery instructions are in [operations](docs/operations.md).

## Verification

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check src tests
.\.venv\Scripts\python.exe -m build
```

For browser tests, install `".[browser]"`, install Chrome, start the demo service, and set `RUNBOOK_BROWSER_URL=http://127.0.0.1:8000`. For the real embedding test, download the weights first. The MLflow integration test runs when `".[tracking]"` is installed. Missing optional integrations are reported as skips.

The GitHub Actions workflow runs core checks on Python 3.11 and 3.13, plus an integration job with Chrome, cached MiniLM weights, and MLflow. Local verification evidence is recorded in [results](docs/results.md).

## Project notes

- [Architecture and feature definitions](docs/architecture.md)
- [Dataset and model cards](docs/model-card.md)
- [Operations, API, and recovery](docs/operations.md)
- [Results and limitations](docs/results.md)
- [Demo walkthrough and CV wording](docs/presentation.md)

All bundled lending policies are fictional. This is a portfolio and research project, with local role controls rather than a complete production identity system. It has no live bureau integration, lending decisions, fairness certification, or deployed monitoring service. See the model card for the limits of the data and evaluation.
