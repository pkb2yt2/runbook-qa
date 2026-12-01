"""Evidence-first policy answers. No model is needed to quote a document."""

import time

from runbook_qa import REFUSAL


def policy_answer(index, question, *, role="analyst", product=None, as_of=None, mode="hybrid"):
    started = time.perf_counter()
    hits = index.search(question, limit=3, role=role, product=product, as_of=as_of, mode=mode)
    citations = []
    for hit in hits:
        body = hit.text.split("\n", 1)[1].strip() if "\n" in hit.text else hit.text
        citations.append(
            {
                "doc": hit.doc,
                "section": hit.section,
                "quote": body,
                "score": hit.score,
                "policy_id": hit.policy.get("policy_id", ""),
                "version": hit.policy.get("version", ""),
                "effective_from": hit.policy.get("effective_from", ""),
                "effective_to": hit.policy.get("effective_to", ""),
            }
        )
    return {
        "answer": "\n\n".join(c["quote"] for c in citations) if citations else REFUSAL,
        "refused": not citations,
        "citations": citations,
        "support": "quoted" if citations else "none",
        "generation": hits[0].generation if hits else index.generation,
        "mode": mode,
        "latency_ms": round((time.perf_counter() - started) * 1000, 2),
    }
