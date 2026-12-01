import pandas as pd
import pytest

from runbook_qa.credit.data import CreditStore, DataError
from runbook_qa.credit.uci import from_frame


def uci_frame():
    row = {
        "ID": 1,
        "LIMIT_BAL": 100000,
        "SEX": 2,
        "EDUCATION": 1,
        "MARRIAGE": 2,
        "AGE": 35,
        "PAY_0": 2,
        "default payment next month": 1,
    }
    for month in range(1, 7):
        row[f"BILL_AMT{month}"] = month * 100
        row[f"PAY_AMT{month}"] = month * 10
        if month > 1:
            row[f"PAY_{month}"] = -1
    return pd.DataFrame([row])


def test_uci_mapping_preserves_month_order_without_sensitive_attributes(tmp_path):
    c, p, o, meta = from_frame(uci_frame())
    store = CreditStore(tmp_path / "uci.sqlite")
    store.replace(c, p, o, metadata=meta)
    features = store.features().iloc[0]
    assert features["latest_bill"] == 100
    assert features["latest_delay"] == 2
    assert len(p) == 6
    assert set(c[0]) == {"customer_id", "credit_limit", "snapshot_date", "product"}
    assert meta["currency"] == "TWD"
    assert meta["synthetic"] is False


def test_uci_missing_columns_are_rejected():
    with pytest.raises(DataError, match="columns"):
        from_frame(uci_frame().drop(columns=["PAY_AMT6"]))
