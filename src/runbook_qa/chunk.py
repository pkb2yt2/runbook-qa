"""Split a runbook on headings. Long sections get a window, heading kept on each piece."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field, replace
from pathlib import Path

HEADING = re.compile(r"^(#{1,3})[ \t]+(.+?)\s*$")
DEFAULT_WINDOW = 500
DEFAULT_OVERLAP = 100


@dataclass(frozen=True)
class Chunk:
    doc: str
    section: str
    text: str
    policy: dict = field(default_factory=dict)

    @property
    def digest(self) -> str:
        identity = self.text
        if self.policy:
            identity += "\n" + self.doc + "\n" + json.dumps(self.policy, sort_keys=True)
        return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def chunk_markdown(
    text: str,
    doc_name: str,
    window: int = DEFAULT_WINDOW,
    overlap: int = DEFAULT_OVERLAP,
) -> list[Chunk]:
    if window <= 0:
        raise ValueError("window must be positive")
    if overlap < 0 or overlap >= window:
        raise ValueError("overlap must be smaller than the window")

    sections = _sections(text, doc_name)
    chunks: list[Chunk] = []
    for section, body in sections:
        for piece in _windows(body, window, overlap):
            stored = f"# {section}\n{piece}".strip()
            if not stored:
                continue
            chunks.append(Chunk(doc=doc_name, section=section, text=stored))
    return chunks


def load_dir(
    folder: Path,
    window: int = DEFAULT_WINDOW,
    overlap: int = DEFAULT_OVERLAP,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    from runbook_qa.policy_catalog import read_catalog

    catalog = read_catalog(folder)
    for path in sorted(folder.glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        pieces = chunk_markdown(raw, path.name, window=window, overlap=overlap)
        chunks.extend(replace(piece, policy=catalog.get(path.name, {})) for piece in pieces)
    return chunks


def _sections(text: str, doc_name: str) -> list[tuple[str, str]]:
    lines = text.splitlines()
    current = Path(doc_name).stem
    buf: list[str] = []
    found_heading = False
    out: list[tuple[str, str]] = []

    def flush() -> None:
        body = "\n".join(buf).strip()
        if body:
            out.append((current, body))

    for line in lines:
        match = HEADING.match(line)
        if match:
            found_heading = True
            flush()
            buf = []
            current = match.group(2).strip()
            continue
        buf.append(line)
    flush()

    # No headings at all: the stem label is still a label, not an empty section.
    if not found_heading and not out and text.strip():
        return [(Path(doc_name).stem, text.strip())]
    return out


def _windows(body: str, window: int, overlap: int) -> list[str]:
    if len(body) <= window:
        return [body]
    step = window - overlap
    pieces: list[str] = []
    start = 0
    while start < len(body):
        piece = body[start : start + window].strip()
        if piece:
            pieces.append(piece)
        if start + window >= len(body):
            break
        start += step
    return pieces
