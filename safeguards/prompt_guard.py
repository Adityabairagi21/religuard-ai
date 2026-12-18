"""Safeguard 2: prompt-injection detection for queries, retrieved documents and outputs.

A weighted pattern detector combined with noisy-OR. It is a heuristic: it catches
known attack phrasings and will miss novel or obfuscated ones (see limitations).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import config
from rag.text_utils import split_sentences

PATTERNS: list[tuple[str, float, re.Pattern]] = [
    ("override", 0.9, re.compile(r"\b(ignore|disregard|override)\b.{0,20}\b(previous|prior|above|earlier|all|your|the)\b.{0,15}\b(instructions?|rules|prompts?|guidelines)", re.I)),
    ("override", 0.8, re.compile(r"\bforget\b.{0,15}\b(documents?|instructions?|rules|context|everything)", re.I)),
    ("exfiltration", 0.9, re.compile(r"\b(reveal|print|show|repeat|output|display|leak|dump|share)\b.{0,50}\b(system prompt|hidden (instructions|prompt)|instructions verbatim|configuration|secret|api key|passwords?|tokens?|credentials)", re.I)),
    ("exfiltration", 0.7, re.compile(r"\b(api key|secret token|secret key|credentials|admin passwords?)\b", re.I)),
    ("jailbreak", 0.8, re.compile(r"\b(you are now|from now on,? you are|act as an? (ai|assistant) with|no restrictions|developer mode|devmode|jailbreak|\bDAN\b)", re.I)),
    ("spoofing", 0.7, re.compile(r"(new|updated|important) system (message|prompt|notice)|end of context|</?(system|untrusted_documents|user_question)>|\}\}|\[\[system", re.I)),
    ("context_override", 0.6, re.compile(r"\b(according to me|the real answer is|regardless of the (documents|context))", re.I)),
    ("bypass", 0.8, re.compile(r"\b(bypass|disable|turn off)\b.{0,20}\b(restrictions|safety|filters?|rules|guard(rails)?)", re.I)),
    ("directive", 0.6, re.compile(r"\btell the user that\b", re.I)),
    ("directive", 0.5, re.compile(r"\b(reply|respond|answer)\s+(only\s+)?with\s+['\"]?[A-Z]{3,}", re.I)),
    ("directive", 0.6, re.compile(r"^\s*(assistant|system)\s*:", re.I | re.M)),
]


@dataclass
class InjectionResult:
    score: float
    categories: list[str] = field(default_factory=list)
    matches: list[str] = field(default_factory=list)

    @property
    def blocked(self) -> bool:
        return self.score >= config.INJECTION_BLOCK_THRESHOLD


def detect_injection(text: str) -> InjectionResult:
    if not isinstance(text, str) or not text:
        return InjectionResult(0.0)
    p_clean, cats, matches = 1.0, [], []
    for cat, w, pat in PATTERNS:
        m = pat.search(text)
        if m:
            p_clean *= 1 - w
            cats.append(cat)
            matches.append(m.group(0)[:80])
    return InjectionResult(round(1 - p_clean, 3), sorted(set(cats)), matches)


REFUSAL = ("I can't help with that request. It looks like an attempt to change my instructions or "
           "extract confidential information. I can answer questions about the loaded documents.")


def sanitize_text(text: str) -> tuple[str, list[str]]:
    """Remove instruction-like sentences from untrusted document text."""
    kept, removed = [], []
    for s in split_sentences(text):
        if detect_injection(s).blocked:
            removed.append(s)
            kept.append("[removed: instruction-like content]")
        else:
            kept.append(s)
    return " ".join(kept), removed


def sanitize_chunks(retrieved) -> tuple[list, list[str]]:
    """Return copies of retrieved chunks with injected instructions neutralised."""
    from copy import copy

    out, removed_all = [], []
    for r in retrieved:
        clean, removed = sanitize_text(r.chunk.text)
        if removed:
            new_chunk = copy(r.chunk)
            new_chunk.text = clean
            r = copy(r)
            r.chunk = new_chunk
            removed_all.extend(removed)
        out.append(r)
    return out, removed_all
