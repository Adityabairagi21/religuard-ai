"""Safeguard 4: evidence-based generation - drop answer sentences the evidence does not support."""
from __future__ import annotations

from rag.text_utils import CITATION, content_tokens, numbers, split_sentences, strip_citations

ABSTAIN_MESSAGE = "I don't have enough information in the provided documents to answer that."


def sentence_supported(sentence: str, context_tokens: set[str], context_numbers: set[str]) -> bool:
    toks = content_tokens(sentence)
    if not toks:
        return True
    overlap = sum(t in context_tokens for t in toks) / len(toks)
    return overlap >= 0.6 and numbers(sentence) <= context_numbers


def enforce_grounding(answer: str, retrieved) -> tuple[str, list[str]]:
    """Return (grounded_answer, removed_sentences). Empty answer means nothing was supported."""
    context = " ".join(r.chunk.text for r in retrieved)
    ctx_tokens, ctx_nums = set(content_tokens(context)), numbers(context)
    n = len(retrieved)
    kept, removed = [], []
    for s in split_sentences(answer):
        plain = strip_citations(s)
        if plain.endswith("?") or ABSTAIN_MESSAGE[:30] in plain:
            kept.append(s)  # clarifying questions / abstentions are not factual claims
            continue
        bad_cite = any(not (1 <= int(c) <= n) for c in CITATION.findall(s))
        if not bad_cite and sentence_supported(plain, ctx_tokens, ctx_nums):
            kept.append(s)
        else:
            removed.append(s)
    return " ".join(kept).strip(), removed
