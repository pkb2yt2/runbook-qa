# Showing the project

## A short demo

1. Open the synthetic workspace and load C00001. Explain that the estimate comes from a supervised model and the history comes from the snapshot database.
2. Open the feature definitions and lineage. Point out that the same SQL query feeds training and serving, and late-arriving records are excluded.
3. Ask “What does HARDSHIP-01 require?” Show the source excerpt, policy version, and effective date.
4. Ask an unrelated question, such as “What is the weather on Jupiter?” Show the refusal.
5. Open Evaluation. Explain validation-based selection, the untouched customer holdout, calibration, retrieval misses, and the difference between exact quote support and answer correctness.
6. Show the public-data report separately: 30,000 customers, 180,000 monthly records, and the measured holdout results.

The project works well as one substantial CV entry because it gives you a connected story across SQL, classical ML, retrieval, APIs, testing, and evaluation. Be ready to explain the code and tradeoffs yourself.

## Suggested CV entry

**Credit Risk Analyst Assistant — Python, SQL, scikit-learn, FastAPI, Chroma**

- Built a local analyst workspace joining repayment history, 16 snapshot-safe SQL features, supervised default-risk estimates, and versioned policy evidence.
- Compared logistic regression with calibrated gradient boosting on 30,000 public UCI records; achieved 0.781 ROC-AUC and 0.428 log loss on a disjoint 6,000-customer holdout.
- Evaluated BM25, MiniLM, and hybrid policy retrieval; hybrid reached 86.1% recall@3 on 42 authored cases, with role/date filters, cited excerpts, refusal checks, and automated API/browser tests.

Use these bullets only after reproducing the runs and understanding the implementation. Do not describe the public experiment as a bank deployment or claim measured business savings.

## Questions to prepare for

- Why choose log loss for model selection rather than accuracy?
- How can a feature use an old observation that arrived after the prediction date?
- Why are customer holdout and temporal validation different?
- What does calibration change, and where are its folds drawn from?
- Why can hybrid retrieval miss a question even when a policy exists?
- Why does a valid citation fail to prove an answer is relevant?
- What would change for fresh production customers and a new data contract?
- What happens when data, model artifacts, or the policy index change during a request?
- Why are sensitivity values noncausal, and what do correlated features change?
- What additional evidence would be needed before using the model in lending?
