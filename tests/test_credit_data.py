import math
from copy import deepcopy

import pandas as pd
import pytest

from runbook_qa.credit.data import CreditStore, DataError
from runbook_qa.credit.demo import make_demo
from runbook_qa.credit.features import FEATURE_NAMES


def records():
    customers = [
        {
            "customer_id": "C1",
            "credit_limit": 1000.0,
            "snapshot_date": "2025-06-30",
            "product": "credit_card",
        },
        {
            "customer_id": "C2",
            "credit_limit": 2000.0,
            "snapshot_date": "2025-06-30",
            "product": "credit_card",
        },
    ]
    payments = [
        {
            "customer_id": "C1",
            "month": "2025-05-31",
            "available_date": "2025-05-31",
            "bill_amount": 400.0,
            "payment_amount": 100.0,
            "delay_months": 0,
        },
        {
            "customer_id": "C1",
            "month": "2025-06-30",
            "available_date": "2025-06-30",
            "bill_amount": 600.0,
            "payment_amount": 200.0,
            "delay_months": 2,
        },
        {
            "customer_id": "C2",
            "month": "2025-06-30",
            "available_date": "2025-06-30",
            "bill_amount": 100.0,
            "payment_amount": 100.0,
            "delay_months": 0,
        },
    ]
    outcomes = [{"customer_id": "C1", "defaulted": 1}, {"customer_id": "C2", "defaulted": 0}]
    return customers, payments, outcomes


def test_sql_features_have_known_values_and_exclude_target(tmp_path):
    store = CreditStore(tmp_path / "credit.sqlite")
    store.replace(*records(), metadata={"source": "test"})
    frame = store.features().set_index("customer_id")
    assert frame.loc["C1", "months_observed"] == 2
    assert frame.loc["C1", "latest_bill"] == 600
    assert frame.loc["C1", "mean_bill"] == 500
    assert frame.loc["C1", "utilization"] == pytest.approx(0.6)
    assert frame.loc["C1", "late_fraction"] == pytest.approx(0.5)
    assert frame.loc["C1", "payment_to_bill"] == pytest.approx(0.3)
    assert "defaulted" not in FEATURE_NAMES
    assert "customer_id" not in FEATURE_NAMES
    assert frame.loc["C1", "defaulted"] == 1


def test_future_and_late_arriving_records_cannot_change_features(tmp_path):
    store = CreditStore(tmp_path / "credit.sqlite")
    customers, payments, outcomes = records()
    store.replace(customers, payments, outcomes, metadata={"source": "test"})
    before = store.features()
    payments.extend(
        [
            {
                "customer_id": "C1",
                "month": "2025-07-31",
                "available_date": "2025-07-31",
                "bill_amount": 99000,
                "payment_amount": 0,
                "delay_months": 8,
            },
            {
                "customer_id": "C1",
                "month": "2025-04-30",
                "available_date": "2025-07-01",
                "bill_amount": 99000,
                "payment_amount": 0,
                "delay_months": 8,
            },
        ]
    )
    store.replace(customers, payments, outcomes, metadata={"source": "test"})
    pd.testing.assert_frame_equal(before, store.features())


@pytest.mark.parametrize(
    "problem",
    [
        "duplicate_customer",
        "orphan_payment",
        "duplicate_month",
        "nan",
        "infinity",
        "bad_date",
        "zero_limit",
        "bad_target",
    ],
)
def test_invalid_input_does_not_replace_previous_data(tmp_path, problem):
    store = CreditStore(tmp_path / "credit.sqlite")
    store.replace(*records(), metadata={"source": "original"})
    before = store.fingerprint()
    c, p, o = deepcopy(records())
    if problem == "duplicate_customer":
        c.append(c[0])
    if problem == "orphan_payment":
        p[0]["customer_id"] = "missing"
    if problem == "duplicate_month":
        p.append(p[0])
    if problem == "nan":
        p[0]["bill_amount"] = math.nan
    if problem == "infinity":
        c[0]["credit_limit"] = math.inf
    if problem == "bad_date":
        p[0]["month"] = "2025-02-30"
    if problem == "zero_limit":
        c[0]["credit_limit"] = 0
    if problem == "bad_target":
        o[0]["defaulted"] = 2
    with pytest.raises(DataError):
        store.replace(c, p, o, metadata={"source": "bad"})
    assert store.fingerprint() == before
    assert store.metadata()["source"] == "original"


def test_customer_without_history_is_reported_not_fabricated(tmp_path):
    store = CreditStore(tmp_path / "credit.sqlite")
    c, p, o = records()
    p = [row for row in p if row["customer_id"] == "C1"]
    store.replace(c, p, o, metadata={"source": "test"})
    features = store.features().set_index("customer_id")
    assert features.loc["C2", "months_observed"] == 0
    assert pd.isna(features.loc["C2", "latest_bill"])
    assert store.customer("absent") is None


def test_demo_is_reproducible_with_both_classes(tmp_path):
    first = make_demo(240, seed=17)
    assert first == make_demo(240, seed=17)
    assert first != make_demo(240, seed=18)
    store = CreditStore(tmp_path / "demo.sqlite")
    store.replace(*first[:3], metadata=first[3])
    assert len(store.features()) == 240
    assert set(store.features()["defaulted"]) == {0, 1}
    assert store.metadata()["synthetic"] is True


def test_dataset_fingerprint_changes_when_source_data_changes(tmp_path):
    store = CreditStore(tmp_path / "credit.sqlite")
    c, p, o = records()
    store.replace(c, p, o, metadata={"source": "test"})
    before = store.fingerprint()
    p[0]["payment_amount"] = 51
    store.replace(c, p, o, metadata={"source": "test"})
    assert store.fingerprint() != before
