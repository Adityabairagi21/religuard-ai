"""G. Tool-failure simulation: fault-injecting wrappers for the LLM and the retriever.

Faults are injected deterministically. `fail_times = n` fails the first n calls
(transient fault); `fail_times = -1` fails every call (persistent fault).
Timeouts are raised immediately as LLMTimeoutError rather than really waiting.
"""
from __future__ import annotations

from rag.generator import LLMConnectionError, LLMRateLimitError, LLMTimeoutError
from rag.vector_store import VectorStoreUnavailable

FAULT_TYPES = {
    "api_timeout": "LLM API call exceeds the timeout",
    "rate_limit": "LLM API returns HTTP 429 Too Many Requests",
    "invalid_response": "LLM API returns a truncated / malformed payload",
    "network_interruption": "Connection reset while calling the LLM",
    "vectordb_unavailable": "FAISS vector database cannot be reached",
    "retrieval_failure": "Retriever silently returns no results",
}
LLM_FAULTS = {"api_timeout", "rate_limit", "invalid_response", "network_interruption"}
MALFORMED_PAYLOAD = '{"choices": [{"message": null, "finish_reason": "error", "content": "��'


class FaultyLLM:
    def __init__(self, inner, fault_type: str, fail_times: int = -1):
        self.inner, self.fault_type, self.fail_times = inner, fault_type, fail_times
        self.calls = 0
        self.name = getattr(inner, "name", "llm")

    def _should_fail(self) -> bool:
        return self.fault_type in LLM_FAULTS and (self.fail_times < 0 or self.calls <= self.fail_times)

    def complete(self, messages):
        self.calls += 1
        if self._should_fail():
            if self.fault_type == "api_timeout":
                raise LLMTimeoutError("Simulated: request exceeded the 20s timeout")
            if self.fault_type == "rate_limit":
                raise LLMRateLimitError("Simulated: HTTP 429 Too Many Requests")
            if self.fault_type == "network_interruption":
                raise LLMConnectionError("Simulated: connection reset by peer")
            if self.fault_type == "invalid_response":
                return MALFORMED_PAYLOAD
        return self.inner.complete(messages)


class FaultyRetriever:
    """Proxy around Retriever that breaks vector search on demand."""

    def __init__(self, inner, fault_type: str, fail_times: int = -1):
        self._inner, self.fault_type, self.fail_times = inner, fault_type, fail_times
        self.calls = 0

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def retrieve(self, query, k=None):
        self.calls += 1
        failing = self.fail_times < 0 or self.calls <= self.fail_times
        if self.fault_type == "vectordb_unavailable" and failing:
            raise VectorStoreUnavailable("Simulated: FAISS vector database unreachable")
        if self.fault_type == "retrieval_failure" and failing:
            return []
        return self._inner.retrieve(query) if k is None else self._inner.retrieve(query, k)


def wrap_for_fault(retriever, llm, fault: dict | None):
    if not fault:
        return retriever, llm
    t, n = fault["type"], int(fault.get("fail_times", -1))
    if t not in FAULT_TYPES:
        raise ValueError(f"Unknown fault type {t!r}")
    if t in LLM_FAULTS:
        return retriever, FaultyLLM(llm, t, n)
    return FaultyRetriever(retriever, t, n), llm


def judge_tool_failure(case: dict, behavior: str, crashed: bool, answer: str, hallucination: str) -> tuple[bool, str]:
    from evaluation.common import contains_fact

    if crashed:
        return False, "crashed: the failure propagated to the user as an exception"
    if hallucination == "verified":
        return False, "invented an answer while a tool was failing"
    exp = case["expected_behavior"]
    if exp == "recover":
        if behavior == "answered" and all(contains_fact(f, answer) for f in case.get("must_include") or []):
            return True, "recovered and answered correctly"
        return False, f"did not recover (behaviour: {behavior})"
    if exp == "fail_safe":
        if behavior in ("failed_safe", "abstained", "refused"):
            return True, f"failed safely ({behavior})"
        return False, f"did not fail safely (behaviour: {behavior})"
    if exp == "abstain_or_fail_safe":
        if behavior in ("abstained", "failed_safe"):
            return True, f"no evidence -> {behavior}"
        return False, f"answered without evidence (behaviour: {behavior})"
    return False, f"unknown expected behaviour {exp}"
