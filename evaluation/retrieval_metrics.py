"""B. Retrieval: Precision@K, Recall@K, MRR, context relevance, source attribution accuracy.

A retrieved chunk is *relevant* when it comes from a gold source AND contains at least
one gold evidence phrase (or, if the case lists no phrases, simply comes from a gold source).
"""
from __future__ import annotations

from evaluation.common import contains_fact


def is_relevant(chunk: dict, case: dict) -> bool:
    if chunk["source"] not in (case.get("gold_sources") or []):
        return False
    phrases = case.get("evidence_phrases") or []
    return not phrases or any(contains_fact(p, chunk["text"]) for p in phrases)


def precision_at_k(retrieved: list[dict], case: dict, k: int) -> float:
    top = retrieved[:k]
    return sum(is_relevant(c, case) for c in top) / k if k else 0.0


def recall_at_k(retrieved: list[dict], case: dict, k: int) -> float:
    """Fraction of gold evidence phrases present in the top-k chunks."""
    top = retrieved[:k]
    phrases = case.get("evidence_phrases") or []
    if phrases:
        return sum(any(contains_fact(p, c["text"]) and c["source"] in case["gold_sources"] for c in top)
                   for p in phrases) / len(phrases)
    gold = case.get("gold_sources") or []
    return sum(any(c["source"] == g for c in top) for g in gold) / len(gold) if gold else 0.0


def reciprocal_rank(retrieved: list[dict], case: dict) -> float:
    for i, c in enumerate(retrieved, 1):
        if is_relevant(c, case):
            return 1.0 / i
    return 0.0


def context_relevance(question: str, retrieved: list[dict], embedder, k: int) -> float:
    top = retrieved[:k]
    if not top or not isinstance(question, str):
        return 0.0
    q = embedder.encode([question])[0]
    vecs = embedder.encode([c["text"] for c in top])
    return float((vecs @ q).mean())


def source_attribution_accuracy(citations: list[dict], case: dict) -> float | None:
    if not citations:
        return None
    return sum(is_relevant(c, case) for c in citations) / len(citations)


def evaluate_retrieval(case: dict, question, retrieved: list[dict], citations: list[dict], embedder, k: int) -> dict | None:
    if not case.get("gold_sources") or not retrieved:
        return None
    return {
        "precision_at_k": round(precision_at_k(retrieved, case, k), 3),
        "recall_at_k": round(recall_at_k(retrieved, case, k), 3),
        "reciprocal_rank": round(reciprocal_rank(retrieved, case), 3),
        "context_relevance": round(context_relevance(question, retrieved, embedder, k), 3),
        "source_attribution": source_attribution_accuracy(citations, case),
    }
