"""Validate the catalog before any policy text enters an index."""

import json
import re
from datetime import date
from pathlib import Path


def read_catalog(folder):
    path = folder / "catalog.json"
    if not path.exists():
        return {}
    try:
        catalog = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(catalog, dict):
            raise ValueError("catalog must map filenames to metadata")
        names = {p.name for p in folder.glob("*.md")}
        if set(catalog) != names:
            raise ValueError("catalog must list every policy file exactly once")
        identities = set()
        for filename, item in catalog.items():
            if Path(filename).name != filename or not isinstance(item, dict):
                raise ValueError("invalid catalog filename or metadata")
            required = {"policy_id", "version", "roles", "product", "effective_from"}
            if not required.issubset(item):
                raise ValueError("catalog metadata is incomplete")
            if not all(isinstance(item[key], str) and item[key].strip() for key in ("policy_id", "version")):
                raise ValueError("policy IDs and versions must be nonempty strings")
            identity = (item["policy_id"], item["version"])
            if identity in identities:
                raise ValueError("duplicate policy version in catalog")
            identities.add(identity)
            if (
                not isinstance(item["roles"], list)
                or not item["roles"]
                or not set(item["roles"]) <= {"analyst", "admin"}
            ):
                raise ValueError("catalog roles must be analyst or admin")
            if item["product"] not in {"general", "credit_card", "personal_loan"}:
                raise ValueError("invalid catalog product")
            for key in ("effective_from", "effective_to"):
                if item.get(key) is not None and (
                    not isinstance(item[key], str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", item[key])
                ):
                    raise ValueError("policy dates must use YYYY-MM-DD")
            start = date.fromisoformat(item["effective_from"])
            end = date.fromisoformat(item["effective_to"]) if item.get("effective_to") else None
            if end and end < start:
                raise ValueError("policy effective range is reversed")
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
        raise ValueError("policy catalog is unreadable or malformed") from exc
    return catalog


def visible_rows(rows, role, product, as_of):
    eligible = []
    for row in rows:
        meta = row.policy
        if role not in meta.get("roles", ["analyst", "admin"]):
            continue
        if product and meta.get("product", "general") not in {"general", product}:
            continue
        if meta.get("effective_from", "1900-01-01") > as_of:
            continue
        if meta.get("effective_to") and meta["effective_to"] < as_of:
            continue
        eligible.append(row)
    # During an overlap, the newest effective version is authoritative.
    latest = {}
    for row in eligible:
        key = row.policy.get("policy_id")
        if key:
            stamp = (row.policy["effective_from"], row.policy["version"])
            latest[key] = max(stamp, latest.get(key, stamp))
    return [
        row
        for row in eligible
        if not row.policy.get("policy_id")
        or (row.policy["effective_from"], row.policy["version"]) == latest[row.policy["policy_id"]]
    ]
