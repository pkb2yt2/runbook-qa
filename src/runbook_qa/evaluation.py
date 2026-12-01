"""Retrieval metrics use frozen labels; quoted support is measured separately."""

from datetime import UTC, datetime

from runbook_qa.index import StoreError
from runbook_qa.policies import policy_answer


def evaluate_retrieval(index, questions, modes=("bm25", "vector", "hybrid")):
    if not questions:
        raise ValueError("evaluation needs labeled questions")
    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "embedding": index.embedding_name,
        "generation": index.generation,
        "questions": len(questions),
        "modes": {},
        "note": "A small hand-authored regression set. Quote support checks exact source text, not semantic answer correctness.",
    }
    for mode in modes:
        cases, reciprocal, recalled, positives, negatives, refused_pos, refused_neg = [], 0.0, 0, 0, 0, 0, 0
        supported, citation_count = 0, 0
        for item in questions:
            options = {key: item[key] for key in ("role", "product", "as_of") if key in item}
            result = policy_answer(index, item["question"], mode=mode, **options)
            expected = (item.get("doc"), item.get("section"))
            ranks = [(c["doc"], c["section"]) for c in result["citations"]]
            rank = ranks.index(expected) + 1 if expected in ranks else None
            positive = bool(item.get("doc"))
            positives += positive
            negatives += not positive
            if positive:
                recalled += rank is not None
                reciprocal += 1 / rank if rank else 0
                refused_pos += result["refused"]
            else:
                refused_neg += result["refused"]
            hits = index.search(item["question"], limit=3, mode=mode, **options)
            for citation in result["citations"]:
                citation_count += 1
                supported += any(
                    citation["doc"] == hit.doc
                    and citation["section"] == hit.section
                    and citation["quote"] in hit.text
                    for hit in hits
                )
            cases.append(
                {
                    "question": item["question"],
                    "role": item.get("role", "analyst"),
                    "product": item.get("product"),
                    "as_of": item.get("as_of"),
                    "kind": item.get("kind", ""),
                    "expected_doc": expected[0],
                    "rank": rank,
                    "refused": result["refused"],
                    "latency_ms": result["latency_ms"],
                    "retrieved": [{"doc": c["doc"], "section": c["section"]} for c in result["citations"]],
                }
            )
        report["modes"][mode] = {
            "answerable": positives,
            "unanswerable": negatives,
            "recall_at_3": recalled / positives if positives else None,
            "mrr": reciprocal / positives if positives else None,
            "answerable_refusal_rate": refused_pos / positives if positives else None,
            "unanswerable_refusal_rate": refused_neg / negatives if negatives else None,
            "quote_support_rate": supported / citation_count if citation_count else None,
            "mean_latency_ms": sum(c["latency_ms"] for c in cases) / len(cases),
            "cases": cases,
        }
    if index.generation != report["generation"]:
        raise StoreError("The policy index changed during evaluation. Retry against a stable index.")
    return report
