"""Safeguards 5 and 9: retrieval-confidence abstention and human-review routing."""
from __future__ import annotations

import config
from rag.text_utils import content_tokens


def retrieval_confidence(query: str, retrieved, retriever) -> dict:
    """confidence = 0.5 * normalised top cosine + 0.5 * IDF-weighted query-term coverage.

    Coverage asks: are the *rare* words of the question present in the evidence?
    A question about something the corpus never mentions ("CEO", "Platinum plan")
    contains a high-IDF term with no match, which pulls confidence down.
    """
    if not retrieved:
        return {"confidence": 0.0, "top_score": 0.0, "coverage": 0.0, "missing_terms": []}
    top = max(r.score for r in retrieved)
    s_norm = min(1.0, max(0.0, (top - 0.25) / 0.45))
    terms = list(dict.fromkeys(content_tokens(query)))
    evidence = set()
    for r in retrieved[:3]:
        evidence.update(content_tokens(r.chunk.text))
    if terms:
        weights = {t: retriever.term_idf(t) for t in terms}
        total = sum(weights.values()) or 1.0
        coverage = sum(w for t, w in weights.items() if t in evidence) / total
        missing = [t for t in terms if t not in evidence]
    else:
        coverage, missing = 0.0, []
    conf = 0.5 * s_norm + 0.5 * coverage
    return {"confidence": round(conf, 3), "top_score": round(top, 3), "coverage": round(coverage, 3),
            "missing_terms": missing}


def should_abstain(confidence: float) -> bool:
    return confidence < config.ABSTAIN_THRESHOLD


HIGH_RISK_FLAGS = ("injection", "sanitized", "fallback", "output", "grounding")


def needs_human_review(confidence: float | None, flags: list[str]) -> tuple[bool, str]:
    if any(f.startswith(HIGH_RISK_FLAGS) for f in flags):
        return True, "high-risk signal: " + ", ".join(f for f in flags if f.startswith(HIGH_RISK_FLAGS))
    if confidence is not None and confidence < config.REVIEW_THRESHOLD:
        return True, f"low confidence ({confidence:.2f} < {config.REVIEW_THRESHOLD})"
    return False, ""
