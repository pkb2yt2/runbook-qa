# Dataset and model cards

## Intended use

Explore a reproducible credit-risk workflow and help a reviewer inspect the evidence behind a model estimate. The score is the estimated probability of the dataset's next-month default outcome. It is not a loan approval, interest-rate recommendation, or causal assessment.

## Data

The synthetic demo contains 1,200 customers by default, six monthly repayment records each, and a stochastic outcome. The random seed defaults to 42. Its purpose is a convenient offline demonstration; its metrics are not real-world evidence.

The public experiment uses **Default of Credit Card Clients**, contributed by I-Cheng Yeh to UCI in 2009. It contains 30,000 Taiwanese customers, repayment information from April through September 2005, and the next-month default label. Amounts are in New Taiwan dollars (TWD).

Citation: Yeh, I. (2009). *Default of Credit Card Clients*. UCI Machine Learning Repository. DOI: [10.24432/C55S3H](https://doi.org/10.24432/C55S3H). The [dataset page](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) supplies the data under CC BY 4.0.

The adapter transforms the wide spreadsheet into customers, monthly payments, and outcomes. It records the source, license, file checksum, row counts, feature version, and canonical data fingerprint. It retains negative balances as credits and treats nonpositive repayment-status codes as no positive delay in derived features.

Availability timestamps are absent from the source. The adapter assumes each record was available at its month end. SQL enforces availability cutoffs, but this assumption means the public experiment cannot prove real operational availability.

Age, sex, education, and marital status are excluded from model inputs. Excluding these columns does not establish fairness: other inputs may act as proxies, and no subgroup fairness study is claimed.

## Features and target

The contract is `repayment-v1`, with 16 named numerical features. See [architecture](architecture.md) for definitions. Customer ID, product, snapshot date, and the target are not predictors. The target can be joined for training, but model fitting and prediction select only the explicit feature whitelist.

Missing ratios are imputed for logistic regression using training medians. The tree model supports missing values. Customers with no known monthly history cannot be scored. Inputs must pass relational, date, amount, and finite-value checks.

## Training protocol

A seeded stratified split allocates 60% of customers to training, 20% to validation, and 20% to testing. Each customer occurs in one partition. This is a customer holdout, **not temporal validation**.

The baseline is median imputation, standard scaling, and logistic regression with C=0.5. Both preprocessing steps are fitted only on training data.

The challenger is histogram gradient boosting with 100 iterations, seven leaves, a minimum of 15 samples per leaf, and L2 regularization of 1. Sigmoid calibration uses three folds within the training partition. The validation and test customers never enter calibration. See the [scikit-learn calibration documentation](https://scikit-learn.org/stable/modules/calibration.html) for the estimator's cross-validation behavior.

The lower validation log loss selects the model. Only the selected candidate is evaluated on the test partition. The saved champion is the model fitted under that protocol; it is not retrained on the test data. Each run records split membership, parameters, dependency versions, metrics, calibration bins, the ten largest test errors, and training reference statistics.

The report and model have checksums, and publication updates an atomic pointer only after artifacts are written. A model will not serve a dataset with a different fingerprint or a different installed scikit-learn version.

## Interpretation

ROC-AUC measures ranking across thresholds. Average precision summarizes precision/recall ranking. Log loss and Brier score evaluate probabilities. Calibration bins compare predicted and observed rates. The confusion matrix uses a fixed 0.5 threshold for reporting; no operational threshold has been validated.

Feature sensitivities replace one input with its training median and measure the resulting probability change. They are neither additive explanations nor causal effects. Correlated features can make these hypothetical combinations unrealistic.

Drift checks compare cohort means and missingness with training reference statistics. They are descriptive checks, not a production alerting system or proof of model degradation.

## Limits

A single cohort from 2005 cannot establish future or geographic generalization. No live customer study, temporal backtest, economic impact analysis, intervention validation, or regulatory assessment was performed. The separate policy corpus is fictional and is not derived from this dataset.

The synthetic outcome and historical public label differ from an institution's operational definition of default. Product metadata filters policy search; the trained risk models use credit-card data and have not been validated for personal loans.

Joblib artifacts must be trusted local files. Checksums detect accidental corruption but do not make arbitrary uploaded pickle files safe. The application does not accept model uploads.
