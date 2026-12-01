"""The same SQL feature definitions are used for training and serving."""

FEATURE_VERSION = "repayment-v1"
FEATURE_DEFINITIONS = {
    "credit_limit": "Credit limit at the customer snapshot, in the source currency.",
    "months_observed": "Number of monthly records known at the snapshot.",
    "latest_bill": "Most recent known bill balance; a negative balance is a credit.",
    "mean_bill": "Mean of known bill balances.",
    "latest_payment": "Most recent known payment amount.",
    "mean_payment": "Mean of known payment amounts.",
    "utilization": "Latest bill balance divided by credit limit.",
    "mean_utilization": "Mean bill balance divided by credit limit.",
    "payment_to_bill": "Total payments divided by total positive bill balances; null when the denominator is zero.",
    "late_fraction": "Fraction of observed months with a positive payment delay.",
    "latest_delay": "Latest delay in months, with non-delinquent status codes mapped to zero.",
    "max_delay": "Largest observed positive payment delay.",
    "mean_delay": "Mean positive payment delay, counting non-delinquent months as zero.",
    "recent_late_count": "Number of late months among the three most recent observed records.",
    "bill_change": "Latest minus oldest known bill balance, divided by credit limit.",
    "zero_payment_fraction": "Fraction of observed months with no payment.",
}
FEATURE_NAMES = list(FEATURE_DEFINITIONS)

FEATURE_SQL = """
WITH eligible AS (
    SELECT p.*,
           ROW_NUMBER() OVER (PARTITION BY p.customer_id ORDER BY p.month DESC) AS rn,
           ROW_NUMBER() OVER (PARTITION BY p.customer_id ORDER BY p.month ASC) AS oldest
    FROM payments p JOIN customers c ON c.customer_id = p.customer_id
    WHERE p.month <= c.snapshot_date AND p.available_date <= c.snapshot_date
), aggregates AS (
    SELECT customer_id, COUNT(*) AS months_observed,
           MAX(CASE WHEN rn=1 THEN bill_amount END) AS latest_bill,
           AVG(bill_amount) AS mean_bill,
           MAX(CASE WHEN rn=1 THEN payment_amount END) AS latest_payment,
           AVG(payment_amount) AS mean_payment,
           SUM(payment_amount) / NULLIF(SUM(MAX(bill_amount, 0)), 0) AS payment_to_bill,
           AVG(CASE WHEN delay_months > 0 THEN 1.0 ELSE 0.0 END) AS late_fraction,
           MAX(CASE WHEN rn=1 THEN MAX(delay_months, 0) END) AS latest_delay,
           MAX(MAX(delay_months, 0)) AS max_delay,
           AVG(MAX(delay_months, 0)) AS mean_delay,
           SUM(CASE WHEN rn <= 3 AND delay_months > 0 THEN 1 ELSE 0 END) AS recent_late_count,
           MAX(CASE WHEN oldest=1 THEN bill_amount END) AS oldest_bill,
           AVG(CASE WHEN payment_amount=0 THEN 1.0 ELSE 0.0 END) AS zero_payment_fraction
    FROM eligible GROUP BY customer_id
)
SELECT c.customer_id, c.snapshot_date, c.product, c.credit_limit,
       COALESCE(a.months_observed, 0) AS months_observed,
       a.latest_bill, a.mean_bill, a.latest_payment, a.mean_payment,
       a.latest_bill/c.credit_limit AS utilization,
       a.mean_bill/c.credit_limit AS mean_utilization,
       a.payment_to_bill, a.late_fraction, a.latest_delay, a.max_delay, a.mean_delay,
       a.recent_late_count, (a.latest_bill-a.oldest_bill)/c.credit_limit AS bill_change,
       a.zero_payment_fraction, o.defaulted
FROM customers c LEFT JOIN aggregates a ON a.customer_id=c.customer_id
LEFT JOIN outcomes o ON o.customer_id=c.customer_id
ORDER BY c.customer_id
"""
