"""Safeguards 7, 8, 10: failure handling, retry with exponential backoff, logging & monitoring."""
from __future__ import annotations

import json
import logging
import time
from collections import Counter
from datetime import datetime, timezone
from typing import Callable

import config
from rag.generator import (LLMConnectionError, LLMError, LLMInvalidResponseError, LLMRateLimitError,
                           LLMRequestError, LLMTimeoutError)
from rag.vector_store import VectorStoreUnavailable

SAFE_MESSAGES = {
    LLMTimeoutError: "The AI service timed out and is temporarily unavailable. Please try again later.",
    LLMRateLimitError: "The AI service is temporarily unavailable because of rate limits. Please try again later.",
    LLMConnectionError: "The AI service is temporarily unavailable (network problem). Please try again later.",
    LLMInvalidResponseError: "The AI service returned an invalid response and is temporarily unavailable. Please try again later.",
    LLMRequestError: "The request could not be processed by the AI service. Please shorten or rephrase it and try again later.",
    VectorStoreUnavailable: "The document search service is temporarily unavailable. Please try again later.",
}
GENERIC_SAFE = "Something went wrong and the service is temporarily unavailable. Please try again later."


def safe_message(exc: BaseException) -> str:
    for cls, msg in SAFE_MESSAGES.items():
        if isinstance(exc, cls):
            return msg
    return GENERIC_SAFE


def is_retryable(exc: BaseException) -> bool:
    return isinstance(exc, LLMError) and exc.retryable


def backoff_delays(retries: int, base: float) -> list[float]:
    return [round(base * (2 ** i), 4) for i in range(retries)]


def call_with_retry(fn: Callable, *, retries: int, base: float, sleep: Callable = time.sleep,
                    on_error: Callable | None = None):
    """Run fn(); retry retryable errors up to `retries` times with delays base*2^n.

    Returns (result, attempts). Re-raises the last error when attempts run out.
    """
    delays = backoff_delays(retries, base)
    attempt = 0
    while True:
        attempt += 1
        try:
            return fn(), attempt
        except Exception as exc:  # noqa: BLE001 - classified below
            if on_error:
                on_error(exc, attempt)
            if attempt > retries or not is_retryable(exc):
                raise
            sleep(delays[attempt - 1])


# ---------------------------------------------------------------------------
# Logging & monitoring
# ---------------------------------------------------------------------------

def get_logger() -> logging.Logger:
    logger = logging.getLogger("religuard")
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        h = logging.FileHandler(config.LOG_DIR / "religuard.log", encoding="utf-8")
        h.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(h)
        logger.propagate = False
    return logger


class ErrorMonitor:
    """Collects structured events in memory and writes them as JSON lines."""

    def __init__(self, write_log: bool = True):
        self.events: list[dict] = []
        self.write_log = write_log

    def record(self, kind: str, **detail) -> None:
        event = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "kind": kind, **detail}
        self.events.append(event)
        if self.write_log:
            get_logger().info(json.dumps(event, default=str))

    def counts(self) -> dict:
        return dict(Counter(e["kind"] for e in self.events))

    def error_types(self) -> dict:
        return dict(Counter(e.get("error_type", "") for e in self.events if e["kind"] == "error"))
