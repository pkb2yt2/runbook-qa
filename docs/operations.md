# Running and recovering the workspace

## Files and commands

Each workspace contains `credit.sqlite`, `models/current.json`, immutable runs under `models/runs/`, an index directory per embedding, and `retrieval-evaluation.json`. The embedding cache is shared at `data/embedding-model` unless overridden.

| Command | Purpose |
| --- | --- |
| `demo` | Replace a workspace with synthetic data, train, index bundled policies, and evaluate |
| `import-uci --file PATH` or `--download` | Validate and replace a workspace's customer dataset |
| `train --seed 42` | Train both candidates and publish a selected model |
| `index --embedding lexical|minilm` | Publish a validated policy index generation |
| `evaluate --embedding lexical|minilm` | Evaluate the active index using bundled questions |
| `serve` | Start the local API and UI |
| `score --output PATH.csv` | Score all customers into a new CSV |
| `drift` | Compare the current cohort with training reference statistics |
| `export-mlflow` | Export the current local model run to MLflow |
| `download-embeddings` | Explicitly download and verify MiniLM weights |

Workspace commands accept `--workspace PATH`. Retrieval commands accept `--policies PATH` and `--embedding-cache PATH`. Evaluation accepts `--questions PATH`. Run a command with `--help` for its exact options.

Imports are transactional and preserve the prior dataset if validation fails. Training captures features and metadata in one read transaction, so a simultaneous import cannot relabel a trained model with another dataset's identity. API responses use a consistent snapshot for customer history, features, and metadata.

Model and index generations are retained to avoid breaking readers during publication. They are not garbage-collected automatically. For this local project, run one training/index writer at a time and manage storage during planned maintenance.

## API

All authenticated requests use the `X-API-Key` header. When keys are absent, the service is a localhost analyst demo.

| Route | Request / response |
| --- | --- |
| `GET /health` | Process health; public |
| `GET /api/overview` | Dataset provenance, feature definitions, role, index identity |
| `GET /api/customers?limit=50&offset=0` | Paginated directory; limit at most 200 |
| `GET /api/customers/C00001` | Snapshot history, estimate, sensitivities, features, lineage |
| `POST /api/score` | `{"customer_ids":["C00001","C00002"]}`; at most 100 distinct IDs |
| `POST /api/policy/ask` | `{"question":"What does HARDSHIP-01 require?","customer_id":"C00001"}` |
| `GET /api/model` | Model metrics and split counts |
| `GET /api/drift` | Descriptive cohort shifts |
| `GET /api/evaluation` | Current retrieval metrics; detailed cases require admin |
| `GET /api/audit` | Recent audit events; admin when keys are enabled |
| `POST /ingest` | Reindex the configured document folder; admin when keys are enabled |
| `POST /ask` | Original runbook answer contract |

Policy requests can also supply `product`, `as_of` in YYYY-MM-DD, and `mode` as bm25/vector/hybrid. Without explicit values, a selected customer's product and snapshot date apply. The caller cannot choose its role in the request body.

Unknown IDs return 404. Invalid input returns 422. Missing or incompatible models return 503. Invalid credentials return 401; insufficient roles return 403. Database failures produce a controlled 503 response.

Audit records contain risk-view model IDs, batch counts, and policy citation lineage. Raw questions and credentials are not logged. This is a local application audit trail, not a tamper-resistant external log.

## Recovery

| Symptom | Action |
| --- | --- |
| No model is available | Run `train` for the selected workspace |
| Dataset changed after training | Train for the new dataset; do not reuse the previous model |
| Model checksum or library-version mismatch | Inspect local files, then retrain using the installed environment |
| Missing MiniLM weights | Run `download-embeddings`; serving never silently downloads them |
| Embedding identity mismatch | Use the matching embedding and its separate index directory |
| Stale retrieval evaluation | Rerun `evaluate` with the embedding used by the server |
| Catalog validation error | Fix metadata for every policy file, then rerun `index`; the previous generation survives |
| Existing score CSV | Select a new filename; exports refuse to overwrite files |
| Browser shows a failed refresh | Retry after correcting the underlying problem; old metrics are cleared |
| MLflow dependency missing | Install `".[tracking]"`, then export again |

The evaluation report is tied to its index generation and embedding. A changed index hides the old metrics from the UI until reevaluated. Concurrent index changes during evaluation cause a retryable error.

For new policy folders, supply a `catalog.json` entry for every Markdown file. Each entry needs policy_id, version, roles, product, and effective_from; effective_to is optional. Roles are analyst/admin and products are general/credit_card/personal_loan. Dates must be canonical YYYY-MM-DD. During overlap, the newest effective version wins.

## Docker

The supplied image runs as a nonroot user. Example commands from the repository root:

```powershell
docker build -t credit-analyst .
docker volume create credit-analyst-data
docker run --rm -v credit-analyst-data:/app/data credit-analyst demo
docker run --rm -p 127.0.0.1:8000:8000 -v credit-analyst-data:/app/data --env-file .env credit-analyst
```

Create `.env` from the example and replace both keys first. Docker loads this file through `--env-file`; the Python CLI itself does not read it. Container serving binds to 0.0.0.0 and therefore requires credentials. The host port remains bound to localhost. Docker execution was not tested on the development machine because Docker was unavailable.

The current trusted-host list supports localhost access. Internet deployment needs explicit hostname configuration, TLS termination, proper user identity, rate limits, backups, and operational monitoring. It is outside the demonstrated local setup.
