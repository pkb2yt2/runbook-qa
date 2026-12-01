# Measured results

These results were produced locally on 1 December 2026. The saved summaries contain dataset identity, parameters, versions, and run IDs. Raw customer data, model binaries, caches, and local databases are excluded from Git.

## Public-data model

[Model report](results/uci-model.json). UCI cohort: 30,000 customers, 180,000 monthly records. Seed: 42. Train/validation/test sizes: 18,000 / 6,000 / 6,000. Test default prevalence: 22.12%.

| Candidate | Validation log loss | Selected |
| --- | ---: | --- |
| calibrated_tree | 0.428963 | Yes |
| logistic | 0.446439 | No |

| Test metric | Value |
| --- | ---: |
| roc_auc | 0.780918 |
| average_precision | 0.561382 |
| log_loss | 0.427883 |
| brier_score | 0.134222 |

The test confusion matrix at 0.5 is TN=4,439, FP=234, FN=851, TP=476. This threshold is a reporting convention, not a validated business decision rule. Calibration bins are preserved in the JSON report. The result is a static customer holdout and does not establish future performance.

## Policy retrieval

[Retrieval summary](results/policy-retrieval.json). Corpus: 13 fictional documents, 26 heading-based chunks. Evaluation: 42 authored cases, of which 36 are answerable and six exercise refusals or access/product exclusions. The expected document and section define a correct retrieval hit. The response includes at most three excerpts, so recall@3 and MRR are measured on that returned list.

The 12-question development set was used to compare cosine-distance thresholds 0.35, 0.45, 0.55, and 0.60. The selected value, 0.55, was the smallest tested threshold recovering all eight development positives for vector retrieval without accepting its four negatives. A separate lexical regression fixed an incidental match on the word "score". [Threshold comparison](results/retrieval-development.json) preserves that intermediate measurement, before the lexical correction.

These are small authored regression sets. They do not provide an independent estimate of production accuracy. Frozen labels and visible misses help track behavior as the code changes.

| Method | Recall @ 3 | MRR | Answerable refusals | Unanswerable refusals | Mean latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| bm25 | 83.3% | 0.815 | 13.9% | 100.0% | 9.5 ms |
| vector | 75.0% | 0.750 | 25.0% | 100.0% | 336.5 ms |
| hybrid | 86.1% | 0.843 | 11.1% | 100.0% | 385.1 ms |

Quote support was 100% for all three methods: every quoted passage occurred in a returned source. This checks provenance, not semantic relevance or completeness. Latency includes policy-answer retrieval on one Windows CPU environment; it is not a load test. Timings vary with caching and concurrent work.

Hybrid misses retained in the measured report:

- The borrower lost their income and cannot keep up. What should I do?
- The customer says our model used incorrect information about them.
- They would rather hear from us by email than by phone.
- Two people have similar names. Can I combine their accounts?
- Several unrelated accounts used one phone. Is that proof of wrongdoing?

## Verification

The complete suite passed **93 tests, with no skips or warnings**, including real Chrome, MiniLM, and MLflow integrations. Python statement coverage was **86%** (1,242 of 1,441 statements). After a visual check found a UTF-8 text blemish, the UI was corrected and all three browser tests passed again. JavaScript behavior is exercised by browser tests; it is not included in the Python coverage percentage.

- Invalid imports, duplicate entities, future observations, and late arrivals.
- Customer split isolation, train-only reference statistics, bounded scores, and stable model reload.
- Corrupt artifacts, changed datasets, and concurrent data replacement.
- Policy permissions, date/version filters, exact citations, weak matches, and failed index publication.
- API roles, malformed requests, missing customers/models, and audit persistence.
- Restricted evaluation details, cross-process stale reports, and protected export destinations.
- Customer/policy/evaluation browser flows, mobile overflow, failed refreshes, and credential changes during loading.
- Real wheel installation and application use from outside the source folder.

Batch scoring completed for all 30,000 public-data customers, and the selected run exported successfully to a local SQLite MLflow store.

Lint and dependency checks passed. The wheel and source distribution built successfully. The fresh code review identified data-consistency, access, export, date, and UI edge cases; regression tests reproduced them before the fixes.

The Docker image was not executed because Docker is unavailable locally. The CI workflow is provided but has not been run on GitHub in this session. Local execution used Python 3.13.7; the additional Python 3.11 CI configuration is not a locally verified result.

[Verification details](results/verification.json) and [complete pytest output](results/test-results.txt) preserve the evidence. No finite test suite guarantees that software has no remaining bugs.

![Evaluation screen](images/evaluation.png)
