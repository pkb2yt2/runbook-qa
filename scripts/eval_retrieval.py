"""Print how many frozen questions land on the expected section.

Uses a zero embedder on purpose. This number is the lexical floor, not the MiniLM one.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from runbook_qa.index import Index  # noqa: E402


class Zeros:
    def embed(self, texts):
        return [[0.0, 0.0, 0.0] for _ in texts]


def main() -> None:
    questions = json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))
    store = Index(ROOT / "data" / "eval-chroma", Zeros())
    store.ingest_tree(ROOT / "runbooks")
    hit = 0
    for item in questions:
        if item["kind"] != "lexical":
            continue
        found = store.search(item["question"])
        ok = bool(found) and found[0].doc == item["doc"] and found[0].section == item["section"]
        hit += int(ok)
        mark = "ok" if ok else "miss"
        print(f"{mark}  {item['section']}  {item['question']}")
    lexical = [q for q in questions if q["kind"] == "lexical"]
    print(f"{hit}/{len(lexical)} lexical")
    store.close()


if __name__ == "__main__":
    main()
