"""Small, dependency-free text helpers shared by the app and the evaluator."""
from __future__ import annotations

import re

STOPWORDS = set(
    """a an the and or but if of to in on at by for with from as is are was were be been being
    do does did doing have has had having i me my we our you your he she it its they them their
    this that these those what which who whom whose when where why how can could should would will
    shall may might must not no nor so than too very just also about into over under again further
    then once here there all any both each few more most other some such only own same s t don
    per up down out off am get gets got tell please there's what's it's i'm let us much many""".split()
)

_WORD = re.compile(r"[a-z0-9]+(?:[.:][0-9]+)?")
_NUM = re.compile(r"\d+(?:[.,:]\d+)?")
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def stem(w: str) -> str:
    """Tiny suffix stripper: days->day, policies->policy, submitted->submit."""
    if w.isdigit():
        return w
    if len(w) > 5 and w.endswith("ing"):
        w = w[:-3]
    elif len(w) > 4 and w.endswith("ies"):
        w = w[:-3] + "y"
    elif len(w) > 4 and w.endswith("ed"):
        w = w[:-2]
    elif len(w) > 3 and w.endswith("es") and w[-3] in "sxz":
        w = w[:-2]
    elif len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        w = w[:-1]
    if len(w) > 3 and w[-1] == w[-2] and w[-1] not in "lsz":
        w = w[:-1]
    return w


def tokens(text: str) -> list[str]:
    return [stem(w) for w in _WORD.findall(text.lower())]


def content_tokens(text: str) -> list[str]:
    return [t for t in tokens(text) if t not in STOPWORDS and len(t) > 1 or t.isdigit()]


def numbers(text: str) -> set[str]:
    return {n.replace(",", "") for n in _NUM.findall(text)}


_CITED_BREAK = re.compile(r"([.!?])\s+((?:\[S\d+\]\s*)+)")


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    # "Claim. [S1] Next claim." -> the citation belongs to the sentence before it
    parts: list[str] = []
    start = 0
    for m in _CITED_BREAK.finditer(text):
        parts.append(text[start:m.end()])
        start = m.end()
    parts.append(text[start:])
    out: list[str] = []
    for part in parts:
        m = re.search(r"\s+((?:\[S\d+\]\s*)+)$", part)
        body, cite = (part[:m.start()], " " + m.group(1).strip()) if m else (part, "")
        sents = [s.strip() for s in _SENT.split(body) if s.strip()]
        if sents:
            sents[-1] += cite
        out.extend(sents)
    return out


CITATION = re.compile(r"\[S(\d+)\]")


def strip_citations(text: str) -> str:
    return CITATION.sub("", text).strip()
