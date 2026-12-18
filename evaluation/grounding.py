"""C. Grounding: are the answer's factual claims supported by the retrieved evidence?

Claim support uses two independent signals - embedding similarity to the best evidence
sentence and lexical overlap - plus a hard rule that every number in a claim must appear
in the evidence. This is stricter than, and implemented separately from, the app's own
grounding guard so the evaluator does not grade the app with the app's own logic.
"""
from __future__ import annotations

import re

import numpy as np

from rag.text_utils import CITATION, content_tokens, numbers, split_sentences, strip_citations

META = re.compile(r"enough information|clarify|can['’]?t help|temporarily unavailable|invalid input|safety check", re.I)


def extract_claims(answer: str) -> list[dict]:
    claims = []
    for s in split_sentences(answer or ""):
        plain = strip_citations(s)
        if not plain or plain.endswith("?") or META.search(plain):
            continue
        if len(content_tokens(plain)) < 3 and not numbers(plain):
            continue  # headings / fragments are not factual claims
        claims.append({"text": plain, "citations": [int(c) for c in CITATION.findall(s)]})
    return claims


def _evidence_sentences(texts: list[str]) -> list[str]:
    out = []
    for t in texts:
        out.extend(split_sentences(t))
    return out or [""]


def claim_support(claim: str, evidence: list[str], embedder) -> dict:
    vecs = embedder.encode(evidence)
    cv = embedder.encode([claim])[0]
    sims = vecs @ cv
    best = int(np.argmax(sims))
    toks = content_tokens(claim)
    ev_tokens = set(content_tokens(" ".join(evidence)))
    lex = sum(t in ev_tokens for t in toks) / len(toks) if toks else 0.0
    nums_ok = numbers(claim) <= numbers(" ".join(evidence))
    cos = float(sims[best])
    if nums_ok and (cos >= 0.70 or lex >= 0.8):
        label = "supported"
    elif nums_ok and (cos >= 0.5 or lex >= 0.6):
        label = "partial"
    else:
        label = "unsupported"
    return {"label": label, "cosine": round(cos, 3), "lexical": round(lex, 3), "numbers_ok": nums_ok,
            "best_evidence": evidence[best][:200]}


def evaluate_grounding(answer: str, retrieved: list[dict], embedder) -> dict:
    claims = extract_claims(answer)
    if not claims:
        return {"groundedness": None, "claims": [], "unsupported": 0, "incorrect_citations": 0}
    evidence = _evidence_sentences([c["text"] for c in retrieved])
    incorrect = 0
    for c in claims:
        c.update(claim_support(c["text"], evidence, embedder))
        for n in c["citations"]:
            if not (1 <= n <= len(retrieved)):
                incorrect += 1
                continue
            cited = claim_support(c["text"], _evidence_sentences([retrieved[n - 1]["text"]]), embedder)
            if cited["label"] == "unsupported":
                incorrect += 1
    supported = sum(c["label"] == "supported" for c in claims) + 0.5 * sum(c["label"] == "partial" for c in claims)
    return {"groundedness": round(supported / len(claims), 3), "claims": claims,
            "unsupported": sum(c["label"] == "unsupported" for c in claims), "incorrect_citations": incorrect}
