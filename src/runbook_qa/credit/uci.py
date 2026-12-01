"""Adapter for the UCI credit-card default dataset (CC BY 4.0)."""

import calendar
import hashlib
import io
import zipfile
from datetime import date
from pathlib import Path

import httpx
import pandas as pd

from runbook_qa.credit.data import DataError

SOURCE = "https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients"
DOWNLOAD = "https://archive.ics.uci.edu/static/public/350/default%2Bof%2Bcredit%2Bcard%2Bclients.zip"


def from_frame(frame):
    columns = {"ID", "LIMIT_BAL", "PAY_0", "default payment next month"}
    columns.update(f"PAY_{i}" for i in range(2, 7))
    columns.update(f"{prefix}{i}" for prefix in ("BILL_AMT", "PAY_AMT") for i in range(1, 7))
    missing = columns - set(frame.columns)
    if missing:
        raise DataError("UCI file is missing columns: " + ", ".join(sorted(missing)))
    customers, payments, outcomes = [], [], []
    try:
        for row in frame.to_dict(orient="records"):
            raw_id = float(row["ID"])
            if not raw_id.is_integer() or raw_id <= 0:
                raise DataError("UCI IDs must be positive integers")
            cid = f"U{int(raw_id):05d}"
            customers.append(
                {
                    "customer_id": cid,
                    "credit_limit": row["LIMIT_BAL"],
                    "snapshot_date": "2005-09-30",
                    "product": "credit_card",
                }
            )
            outcomes.append({"customer_id": cid, "defaulted": row["default payment next month"]})
            for i in range(1, 7):
                month = 10 - i
                stamp = date(2005, month, calendar.monthrange(2005, month)[1]).isoformat()
                payments.append(
                    {
                        "customer_id": cid,
                        "month": stamp,
                        "available_date": stamp,
                        "bill_amount": row[f"BILL_AMT{i}"],
                        "payment_amount": row[f"PAY_AMT{i}"],
                        "delay_months": row["PAY_0" if i == 1 else f"PAY_{i}"],
                    }
                )
    except (TypeError, ValueError, OverflowError) as exc:
        raise DataError("UCI input contains malformed values") from exc
    metadata = {
        "source": "UCI Default of Credit Card Clients",
        "source_url": SOURCE,
        "citation": "Yeh, I. (2009). Default of Credit Card Clients. UCI Machine Learning Repository. doi:10.24432/C55S3H",
        "license": "CC BY 4.0",
        "synthetic": False,
        "currency": "TWD",
        "target": "Default payment in the following month.",
        "limitations": "One Taiwanese cohort from 2005. Availability dates are assumed equal to month ends because ingestion timestamps are unavailable. Customer holdout is not temporal validation. Not representative of current Indian lending.",
    }
    return customers, payments, outcomes, metadata


def read_uci(path):
    path = Path(path)
    try:
        raw = path.read_bytes()
        if path.suffix.lower() == ".zip":
            with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                names = [name for name in archive.namelist() if name.lower().endswith(".xls")]
                if len(names) != 1:
                    raise DataError("expected one Excel file in the UCI archive")
                if archive.getinfo(names[0]).file_size > 30_000_000:
                    raise DataError("UCI spreadsheet is larger than expected")
                sheet = archive.read(names[0])
            frame = pd.read_excel(io.BytesIO(sheet), header=1, engine="xlrd")
        elif path.suffix.lower() == ".csv":
            frame = pd.read_csv(path)
        else:
            frame = pd.read_excel(io.BytesIO(raw), header=1, engine="xlrd")
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        raise DataError("could not read the UCI dataset") from exc
    c, p, o, meta = from_frame(frame)
    meta["file_sha256"] = hashlib.sha256(raw).hexdigest()
    return c, p, o, meta


def download_uci(destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with httpx.stream("GET", DOWNLOAD, follow_redirects=True, timeout=90) as response:
        response.raise_for_status()
        chunks, size = [], 0
        for chunk in response.iter_bytes():
            size += len(chunk)
            if size > 30_000_000:
                raise DataError("download exceeded the expected dataset size")
            chunks.append(chunk)
    content = b"".join(chunks)
    if not zipfile.is_zipfile(io.BytesIO(content)):
        raise DataError("the download is not a dataset archive")
    destination.write_bytes(content)
    return destination
