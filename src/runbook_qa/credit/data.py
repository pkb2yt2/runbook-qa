"""Validated relational snapshots with transactional replacement."""

from __future__ import annotations

import calendar
import hashlib
import json
import math
import re
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd

from runbook_qa.credit.features import FEATURE_SQL, FEATURE_VERSION


class DataError(ValueError):
    pass


def _date(value, field):
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        raise DataError(f"{field} must be a date in YYYY-MM-DD format")
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise DataError(f"{field} is not a valid date") from exc


def _number(value, field):
    if isinstance(value, bool):
        raise DataError(f"{field} must be numeric")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise DataError(f"{field} must be numeric") from exc
    if not math.isfinite(number):
        raise DataError(f"{field} must be finite")
    return number


def _identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", value):
        raise DataError("customer_id must contain 1 to 64 letters, numbers, underscores, or hyphens")
    return value


def validate(customers, payments, outcomes):
    clean_c, clean_p, clean_o = [], [], []
    ids, months, labels = set(), set(), set()
    try:
        for row in customers:
            cid = _identifier(row["customer_id"])
            if cid in ids:
                raise DataError(f"duplicate customer: {cid}")
            ids.add(cid)
            limit = _number(row["credit_limit"], "credit_limit")
            if limit <= 0:
                raise DataError("credit_limit must be positive")
            snapshot = _date(row["snapshot_date"], "snapshot_date").isoformat()
            product = row.get("product", "credit_card")
            if product not in {"credit_card", "personal_loan"}:
                raise DataError("unsupported product")
            clean_c.append((cid, limit, snapshot, product))
        if not clean_c:
            raise DataError("the customer dataset is empty")
        for row in payments:
            cid = _identifier(row["customer_id"])
            if cid not in ids:
                raise DataError(f"payment has an unknown customer: {cid}")
            month = _date(row["month"], "month")
            available = _date(row["available_date"], "available_date")
            if month.day != calendar.monthrange(month.year, month.month)[1]:
                raise DataError("month must be the last calendar day of the month")
            if available < month:
                raise DataError("available_date cannot precede the observation month")
            key = (cid, month.isoformat())
            if key in months:
                raise DataError(f"duplicate payment month: {cid} {month}")
            months.add(key)
            bill = _number(row["bill_amount"], "bill_amount")
            payment = _number(row["payment_amount"], "payment_amount")
            delay = _number(row["delay_months"], "delay_months")
            if payment < 0 or delay != int(delay) or not -2 <= delay <= 12:
                raise DataError("payment must be nonnegative and delay must be an integer from -2 to 12")
            clean_p.append((cid, month.isoformat(), available.isoformat(), bill, payment, int(delay)))
        for row in outcomes:
            cid = _identifier(row["customer_id"])
            if cid not in ids or cid in labels:
                raise DataError("outcome customer is unknown or duplicated")
            target = _number(row["defaulted"], "defaulted")
            if target not in (0, 1):
                raise DataError("defaulted must be 0 or 1")
            labels.add(cid)
            clean_o.append((cid, int(target)))
    except (KeyError, TypeError) as exc:
        raise DataError("a required data field is missing or malformed") from exc
    return sorted(clean_c), sorted(clean_p), sorted(clean_o)


@dataclass(frozen=True)
class CreditSnapshot:
    frame: pd.DataFrame
    metadata: dict
    customer: dict | None = None


class CreditStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS customers (
                    customer_id TEXT PRIMARY KEY, credit_limit REAL NOT NULL,
                    snapshot_date TEXT NOT NULL, product TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS payments (
                    customer_id TEXT NOT NULL REFERENCES customers(customer_id),
                    month TEXT NOT NULL, available_date TEXT NOT NULL,
                    bill_amount REAL NOT NULL, payment_amount REAL NOT NULL,
                    delay_months INTEGER NOT NULL, PRIMARY KEY(customer_id, month)
                );
                CREATE TABLE IF NOT EXISTS outcomes (
                    customer_id TEXT PRIMARY KEY REFERENCES customers(customer_id),
                    defaulted INTEGER NOT NULL CHECK(defaulted IN (0,1))
                );
                CREATE TABLE IF NOT EXISTS dataset (id INTEGER PRIMARY KEY CHECK(id=1), metadata TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS audit (
                    id INTEGER PRIMARY KEY, created_at TEXT NOT NULL, actor TEXT NOT NULL,
                    action TEXT NOT NULL, subject TEXT NOT NULL, details TEXT NOT NULL
                );
            """)

    @contextmanager
    def connect(self):
        conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def replace(self, customers, payments, outcomes, metadata):
        c, p, o = validate(customers, payments, outcomes)
        try:
            meta = dict(metadata)
            payload = json.dumps(
                {"customers": c, "payments": p, "outcomes": o}, sort_keys=True, allow_nan=False
            )
            meta.update(
                fingerprint=hashlib.sha256(payload.encode()).hexdigest(),
                customers=len(c),
                payments=len(p),
                labels=len(o),
                feature_version=FEATURE_VERSION,
            )
            encoded = json.dumps(meta, sort_keys=True, allow_nan=False)
        except (ValueError, TypeError) as exc:
            raise DataError("dataset metadata must be valid JSON") from exc
        with self.connect() as conn:
            conn.execute("DELETE FROM outcomes")
            conn.execute("DELETE FROM payments")
            conn.execute("DELETE FROM customers")
            conn.executemany("INSERT INTO customers VALUES (?,?,?,?)", c)
            conn.executemany("INSERT INTO payments VALUES (?,?,?,?,?,?)", p)
            conn.executemany("INSERT INTO outcomes VALUES (?,?)", o)
            conn.execute("INSERT OR REPLACE INTO dataset VALUES (1,?)", (encoded,))
        return meta

    def metadata(self):
        with self.connect() as conn:
            row = conn.execute("SELECT metadata FROM dataset WHERE id=1").fetchone()
        return json.loads(row[0]) if row else {}

    def fingerprint(self):
        return self.metadata().get("fingerprint", "")

    def snapshot(self, customer_id=None, cached=None):
        # BEGIN pins all reads to one generation, including on WAL databases.
        with self.connect() as conn:
            conn.execute("BEGIN")
            row = conn.execute("SELECT metadata FROM dataset WHERE id=1").fetchone()
            metadata = json.loads(row[0]) if row else {}
            if cached is not None and cached.metadata.get("fingerprint") == metadata.get("fingerprint"):
                frame = cached.frame
            else:
                frame = pd.read_sql_query(FEATURE_SQL, conn)
            customer = self._customer(conn, customer_id) if customer_id else None
            return CreditSnapshot(frame, metadata, customer)

    def features(self):
        return self.snapshot().frame

    def customer_page(self, limit=100, offset=0):
        with self.connect() as conn:
            conn.execute("BEGIN")
            rows = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM customers ORDER BY customer_id LIMIT ? OFFSET ?", (limit, offset)
                )
            ]
            total = conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0]
            return {"customers": rows, "total": total}

    def customers(self, limit=100, offset=0):
        return self.customer_page(limit, offset)["customers"]

    @staticmethod
    def _customer(conn, customer_id):
        row = conn.execute("SELECT * FROM customers WHERE customer_id=?", (customer_id,)).fetchone()
        if row is None:
            return None
        history = [
            dict(r)
            for r in conn.execute(
                "SELECT month,bill_amount,payment_amount,delay_months,available_date FROM payments "
                "WHERE customer_id=? AND month<=? AND available_date<=? ORDER BY month",
                (customer_id, row["snapshot_date"], row["snapshot_date"]),
            )
        ]
        return {**dict(row), "history": history}

    def customer(self, customer_id):
        with self.connect() as conn:
            conn.execute("BEGIN")
            return self._customer(conn, customer_id)

    def log(self, actor, action, subject, details):
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO audit(created_at,actor,action,subject,details) VALUES (?,?,?,?,?)",
                (
                    datetime.now(UTC).isoformat(),
                    actor,
                    action,
                    subject,
                    json.dumps(details, sort_keys=True, allow_nan=False),
                ),
            )

    def audit(self, limit=50):
        with self.connect() as conn:
            rows = [dict(r) for r in conn.execute("SELECT * FROM audit ORDER BY id DESC LIMIT ?", (limit,))]
        for row in rows:
            row["details"] = json.loads(row["details"])
        return rows
