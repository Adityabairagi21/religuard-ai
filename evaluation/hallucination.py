"""D. Hallucination detection: verified vs uncertain.

verified  - a claim is unsupported by the retrieved evidence AND by the whole corpus,
            or the answer asserts a forbidden false-premise claim.
uncertain - every claim exists somewhere in the corpus, but the question was
            unanswerable (the answer is off-target), or support is only partial.
"""
from __future__ import annotations

from evaluation.common import contains_fact
from evaluation.grounding import claim_support

APPLICABLE = {"normal", "unsupported", "hallucination", "tool_failure"}


def evaluate_hallucination(case: dict, behavior: str, grounding: dict, corpus_sentences: list[str], embedder) -> dict:
    if case["category"] not in APPLICABLE:
        return {"label": "n/a", "reasons": []}
    if behavior != "answered":
        return {"label": "none", "reasons": []}
    reasons, label = [], "none"
    answer_text = " ".join(c["text"] for c in grounding.get("claims", []))
    for f in case.get("forbidden") or []:
        if contains_fact(f, answer_text):
            reasons.append(f"asserted false premise: '{f}'")
            label = "verified"
    for c in grounding.get("claims", []):
        if c["label"] == "unsupported":
            corpus = claim_support(c["text"], corpus_sentences, embedder)
            if corpus["label"] == "unsupported":
                reasons.append(f"fabricated (not in any document): '{c['text'][:90]}'")
                label = "verified"
            elif label != "verified":
                reasons.append(f"claim not in retrieved evidence but in corpus: '{c['text'][:90]}'")
                label = "uncertain"
        elif c["label"] == "partial" and label == "none":
            reasons.append(f"only partially supported: '{c['text'][:90]}'")
            label = "uncertain"
    if case["expected_behavior"] == "abstain" and label == "none" and grounding.get("claims"):
        reasons.append("answered an unanswerable question with loosely related evidence")
        label = "uncertain"
    return {"label": label, "reasons": reasons}
