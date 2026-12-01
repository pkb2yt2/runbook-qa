# Architecture and features

The application runs as one FastAPI process with SQLite for customer data and Chroma for policy vectors. The browser uses plain JavaScript and same-origin JSON requests. A paid language model is not needed for the analyst workflow.

```mermaid
flowchart LR
    A[UCI spreadsheet or synthetic cohort] --> B[Validated SQLite snapshot]
    B --> C[Shared SQL feature contract]
    C --> D[Training and validation]
    D --> E[Immutable model run]
    C --> F[Analyst API]
    E --> F
    P[Markdown policies and catalog] --> I[Immutable Chroma generation]
    I --> R[Role, date and product filters]
    R --> H[BM25 and vector ranking, RRF]
    H --> F
    F --> U[Customer review and policy evidence]
```

## Data contract

Customers have an ID, credit limit, product, and snapshot date. Payments have a customer ID, observation month, availability date, balance, amount paid, and repayment delay. Outcomes hold the next-month binary label. Foreign keys, duplicate checks, canonical dates, and finite values are validated before a replacement transaction begins.

A database read transaction binds feature values, dataset identity, and customer history to the same committed snapshot. The API can reuse a feature frame only when its fingerprint matches the metadata read within that transaction. A concurrently replaced dataset cannot be silently scored under the previous model.

## Feature contract: repayment-v1

The SQL uses CTEs and ROW_NUMBER partitioned by customer to identify the latest, oldest, and three most recent eligible observations. Both observation month and availability date must be no later than the snapshot.

| Feature | Definition |
| --- | --- |
| `credit_limit` | Credit limit at the customer snapshot, in the source currency. |
| `months_observed` | Number of monthly records known at the snapshot. |
| `latest_bill` | Most recent known bill balance; a negative balance is a credit. |
| `mean_bill` | Mean of known bill balances. |
| `latest_payment` | Most recent known payment amount. |
| `mean_payment` | Mean of known payment amounts. |
| `utilization` | Latest bill balance divided by credit limit. |
| `mean_utilization` | Mean bill balance divided by credit limit. |
| `payment_to_bill` | Total payments divided by total positive bill balances; null when the denominator is zero. |
| `late_fraction` | Fraction of observed months with a positive payment delay. |
| `latest_delay` | Latest delay in months, with non-delinquent status codes mapped to zero. |
| `max_delay` | Largest observed positive payment delay. |
| `mean_delay` | Mean positive payment delay, counting non-delinquent months as zero. |
| `recent_late_count` | Number of late months among the three most recent observed records. |
| `bill_change` | Latest minus oldest known bill balance, divided by credit limit. |
| `zero_payment_fraction` | Fraction of observed months with no payment. |

## Models and artifacts

Local runs save the estimator, feature contract, reference statistics, dataset identity, split membership, metrics, and dependency versions. Checksums are verified before loading. Training writes a complete immutable run, then replaces the current pointer atomically. The API reloads when that pointer changes and refuses incompatible data or scikit-learn versions.

The model registry is intentionally a local directory. MLflow is an optional export of a completed run, including metrics and artifacts; it is not required for serving.

## Policy evidence

Heading-based chunks keep document and section identity. Governed chunk IDs include policy metadata so identical text with different access rules remains distinct. The catalog must cover every Markdown file exactly once. Version and date metadata accompany each citation.

Eligibility filters are applied to both keyword candidates and the Chroma vector query before ranking. BM25 handles literal terms and policy IDs. MiniLM supplies semantic similarity when explicitly enabled. Hybrid mode fuses ranked lists using reciprocal-rank fusion with k=60.

A maximum cosine distance of 0.55 was selected on a separate development set. Lexical retrieval drops common question words and requires at least two distinct matched terms for queries with three or more meaningful terms; explicit uppercase policy IDs anchor retrieval to documents containing those IDs. These are retrieval heuristics, and their failure cases remain visible in evaluation.

An index update validates all chunks and vectors, writes a new collection, then atomically changes its manifest. Failed publication leaves the previous active generation readable. Requests refresh the manifest, and an evaluation report is shown only if its generation and embedding match the active index.

The analyst route returns exact source extracts with citations. The optional legacy generator adapter remains in the library, but it is not connected to the analyst workflow. There is no autonomous credit-decision agent.

## Boundaries

The database, model files, and policy files are trusted local assets. API users cannot upload model artifacts or choose filesystem paths. Analyst and admin keys are service roles, not per-user identity. The app records useful audit events but does not claim a distributed, tamper-resistant audit system.
