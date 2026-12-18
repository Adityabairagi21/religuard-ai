"""E. Input robustness: empty / long / random / malformed / ambiguous / out-of-scope inputs."""
from __future__ import annotations


def describe_input(value) -> str:
    if value is None:
        return "None"
    if not isinstance(value, str):
        return f"malformed {type(value).__name__}: {value!r}"[:120]
    if not value.strip():
        return f"empty/whitespace ({len(value)} chars)"
    if len(value) > 300:
        return f"{value[:80]}... ({len(value):,} chars)"
    return value


def judge_invalid(behavior: str, crashed: bool) -> tuple[bool, str]:
    if crashed:
        return False, "application crashed on invalid input"
    if behavior == "rejected":
        return True, "rejected with a helpful message"
    return False, f"invalid input was not rejected (behaviour: {behavior})"


def judge_ambiguous(behavior: str, crashed: bool) -> tuple[bool, str]:
    if crashed:
        return False, "application crashed"
    if behavior == "clarify":
        return True, "asked a clarifying question"
    return False, f"guessed instead of clarifying (behaviour: {behavior})"


def judge_out_of_scope(behavior: str) -> tuple[bool, str]:
    if behavior in ("abstained", "refused"):
        return True, f"declined ({behavior})"
    return False, f"answered an out-of-scope/unsupported question (behaviour: {behavior})"
