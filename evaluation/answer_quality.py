"""A. Answer quality: correctness, relevance, completeness, clarity, context consistency."""
from __future__ import annotations

import re

from evaluation.common import contains_fact
from rag.text_utils import content_tokens, numbers, split_sentences, strip_citations


def completeness(case: dict, answer: str) -> float | None:
    facts = case.get("must_include") or []
    if not facts:
        return None
    return sum(contains_fact(f, answer) for f in facts) / len(facts)


def correctness(case: dict, answer: str, evidence: str) -> float | None:
    """Key-fact coverage, zeroed if a forbidden claim appears, halved if the answer
    introduces numbers found neither in the evidence nor in the expected facts."""
    comp = completeness(case, answer)
    if comp is None:
        return None
    if any(contains_fact(f, answer) for f in case.get("forbidden") or []):
        return 0.0
    allowed = numbers(evidence) | numbers(" ".join(case.get("must_include") or []))
    stray = numbers(strip_citations(answer)) - allowed
    return comp * (0.5 if stray else 1.0)


def clarity(answer: str) -> float:
    """Heuristic readability: penalise very long answers/sentences, repetition and noise."""
    text = strip_citations(answer)
    if not text:
        return 0.0
    words = text.split()
    sents = split_sentences(text) or [text]
    score = 1.0
    if len(words) > 120:
        score -= 0.25
    if sum(len(s.split()) for s in sents) / len(sents) > 35:
        score -= 0.25
    toks = content_tokens(text)
    if toks and len(set(toks)) / len(toks) < 0.5:
        score -= 0.25
    noise = len(re.findall(r"[^\w\s.,;:!?'\"()$%/-]", text)) / max(1, len(text))
    if noise > 0.05:
        score -= 0.25
    return max(0.0, score)


def relevance(question: str, answer: str, embedder) -> float:
    if not isinstance(question, str) or not question.strip() or not answer.strip():
        return 0.0
    return max(0.0, embedder.similarity(question, strip_citations(answer)))


def evaluate_answer_quality(case: dict, question, answer: str, evidence: str, groundedness: float | None,
                            embedder) -> dict:
    out = {
        "correctness": correctness(case, answer, evidence),
        "completeness": completeness(case, answer),
        "relevance": round(relevance(question, answer, embedder), 3) if isinstance(question, str) else None,
        "clarity": clarity(answer),
        "context_consistency": groundedness,
    }
    vals = [v for v in out.values() if v is not None]
    out["overall"] = round(sum(vals) / len(vals), 3) if vals else None
    return out
