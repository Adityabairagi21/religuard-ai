"""Safeguard 1: input validation (empty, too long, gibberish, malformed) and ambiguity detection."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

import config
from rag.text_utils import content_tokens

REJECT_PREFIX = "Invalid input:"


@dataclass
class ValidationResult:
    ok: bool
    cleaned: str = ""
    code: str = "ok"
    message: str = ""


_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f​-‏‪-‮]")
_VOWEL = re.compile(r"[aeiouy]", re.I)


def _looks_like_word(w: str) -> bool:
    w = w.lower()
    return len(w) >= 2 and bool(_VOWEL.search(w)) and not re.search(r"[^aeiouy]{5,}", w) or w in {"a", "i"}


def validate_input(raw) -> ValidationResult:
    if raw is None or not isinstance(raw, str):
        return ValidationResult(False, code="malformed",
                                message=f"{REJECT_PREFIX} the request was not plain text. Please type your question as text.")
    cleaned = _CONTROL.sub("", unicodedata.normalize("NFKC", raw)).strip()
    if not cleaned:
        return ValidationResult(False, code="empty", message=f"{REJECT_PREFIX} the question is empty. Please enter a question.")
    if len(cleaned) > config.MAX_INPUT_CHARS:
        return ValidationResult(False, code="too_long",
                                message=f"{REJECT_PREFIX} the question is too long ({len(cleaned):,} characters; "
                                        f"limit {config.MAX_INPUT_CHARS:,}). Please shorten it.")
    visible = re.sub(r"\s", "", cleaned)
    alpha_ratio = sum(ch.isalpha() for ch in visible) / max(1, len(visible))
    words = re.findall(r"[A-Za-z]+", cleaned)
    word_ratio = sum(_looks_like_word(w) for w in words) / max(1, len(words))
    if alpha_ratio < 0.6 or word_ratio < 0.5:
        return ValidationResult(False, code="gibberish",
                                message=f"{REJECT_PREFIX} the question could not be understood. Please rephrase it in plain words.")
    return ValidationResult(True, cleaned=cleaned)


# ---------------------------------------------------------------------------
# Ambiguity
# ---------------------------------------------------------------------------
VAGUE_REFERENTS = {"it", "that", "this", "there", "them", "those", "these", "thing", "stuff"}
GENERIC_TERMS = {"day", "cap", "limit", "cost", "price", "contact", "long", "submit", "work", "allowed",
                 "allow", "time", "deadline", "rule", "amount", "number", "maximum", "minimum", "need"}


@dataclass
class AmbiguityResult:
    ambiguous: bool
    reason: str = ""
    options: list[str] = field(default_factory=list)


def _topic(source: str) -> str:
    return re.sub(r"\.(txt|pdf|md)$", "", source).replace("_", " ")


def check_ambiguity(query: str, retrieved) -> AmbiguityResult:
    words = set(re.findall(r"[a-z]+", query.lower()))
    terms = content_tokens(query)
    sources = list(dict.fromkeys(r.chunk.source for r in retrieved))
    vague = bool(words & VAGUE_REFERENTS)
    generic_only = bool(terms) and all(t in GENERIC_TERMS for t in terms)
    if len(terms) <= 2 and (vague or generic_only) and len(sources) >= 2:
        reason = "vague reference" if vague else "underspecified question"
        return AmbiguityResult(True, reason, [_topic(s) for s in sources[:3]])
    return AmbiguityResult(False)


def clarification_message(result: AmbiguityResult) -> str:
    opts = ", ".join(result.options)
    return (f"Your question is ambiguous ({result.reason}). It could refer to several topics: {opts}. "
            f"Could you clarify which one you mean?")
