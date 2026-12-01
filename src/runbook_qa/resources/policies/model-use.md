# Interpreting a risk estimate

MODEL-01: A default probability is an estimate for the model's stated outcome and horizon. Review the repayment evidence, missing data, model version, and validation results before using it. The score does not approve or reject an application.

# Feature sensitivity

MODEL-02: A feature sensitivity compares the current estimate with the estimate after replacing one feature with its training median. Sensitivities are not causal effects and do not add up to the total probability.

# A disputed risk score

MODEL-03: If a customer disputes the data behind a score, record the disputed fields and request a correction. Preserve the original score and its data version. Recalculate after the corrected data is validated.
