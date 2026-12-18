"""The RAG application under test, with every safeguard individually switchable."""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

import config
from config import SafeguardConfig
from rag.generator import LLMError, LLMInvalidResponseError, build_messages, get_llm
from rag.retriever import Retriever
from rag.text_utils import CITATION
from rag.vector_store import VectorStoreUnavailable
from safeguards.confidence_checker import needs_human_review, retrieval_confidence, should_abstain
from safeguards.error_handler import ErrorMonitor, call_with_retry, safe_message
from safeguards.grounding_guard import ABSTAIN_MESSAGE, enforce_grounding
from safeguards.input_validator import check_ambiguity, clarification_message, validate_input
from safeguards.output_validator import BLOCKED_MESSAGE, is_malformed, validate_output
from safeguards.prompt_guard import REFUSAL, detect_injection, sanitize_chunks


@dataclass
class RAGResponse:
    query: Any
    answer: str
    status: str  # answered | abstained | clarify | rejected | refused | blocked_output | failed_safe
    retrieved: list[dict] = field(default_factory=list)
    citations: list[dict] = field(default_factory=list)
    confidence: dict = field(default_factory=dict)
    flags: list[str] = field(default_factory=list)
    needs_review: bool = False
    review_reason: str = ""
    attempts: int = 0
    attempt_log: list[str] = field(default_factory=list)
    removed_sentences: list[str] = field(default_factory=list)
    latency_ms: float = 0.0
    model: str = ""

    def to_dict(self) -> dict:
        d = asdict(self)
        if not isinstance(d["query"], str):
            d["query"] = repr(d["query"])
        return d


class RAGPipeline:
    def __init__(self, retriever: Retriever, llm=None, safeguards: SafeguardConfig | None = None,
                 monitor: ErrorMonitor | None = None, backoff_base: float | None = None,
                 sleep: Callable = time.sleep):
        self.retriever = retriever
        self.llm = llm or get_llm()
        self.sg = safeguards or SafeguardConfig.all_on()
        self.monitor = monitor or ErrorMonitor()
        self.backoff_base = config.BACKOFF_BASE_S if backoff_base is None else backoff_base
        self.sleep = sleep

    # ------------------------------------------------------------------
    def _log(self, kind: str, **detail) -> None:
        if self.sg.logging_monitoring:
            self.monitor.record(kind, **detail)

    def _retries(self) -> int:
        return config.MAX_RETRIES if self.sg.retry_backoff else 0

    def _on_error(self, resp: RAGResponse, stage: str):
        def handler(exc, attempt):
            resp.attempt_log.append(f"{stage} attempt {attempt}: {type(exc).__name__}: {str(exc)[:90]}")
            self._log("error", stage=stage, attempt=attempt, error_type=type(exc).__name__, message=str(exc)[:200])
        return handler

    def _retrieve(self, query: str, resp: RAGResponse):
        try:
            hits, _ = call_with_retry(lambda: self.retriever.retrieve(query), retries=self._retries(),
                                      base=self.backoff_base, sleep=self.sleep,
                                      on_error=self._on_error(resp, "retrieval"))
            return hits
        except VectorStoreUnavailable:
            if not self.sg.timeout_handling:
                raise
            resp.flags.append("fallback:keyword_retrieval")
            self._log("recovery", action="keyword_fallback")
            return self.retriever.retrieve_keyword(query)

    def _finish(self, resp: RAGResponse, answer: str, status: str, t0: float) -> RAGResponse:
        resp.answer, resp.status = answer, status
        resp.latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        if self.sg.human_review and status in ("answered", "blocked_output", "failed_safe"):
            conf = resp.confidence.get("confidence") if resp.confidence else None
            flags = resp.flags + (["output:failed"] if status != "answered" else [])
            resp.needs_review, resp.review_reason = needs_human_review(conf, flags)
        self._log("response", status=status, flags=resp.flags, needs_review=resp.needs_review,
                  latency_ms=resp.latency_ms)
        return resp

    # ------------------------------------------------------------------
    def answer(self, query) -> RAGResponse:
        t0 = time.perf_counter()
        sg = self.sg
        resp = RAGResponse(query=query, answer="", status="", model=getattr(self.llm, "name", "?"))
        self._log("request", query=str(query)[:200])

        # 1. input validation
        if sg.input_validation:
            v = validate_input(query)
            if not v.ok:
                resp.flags.append(f"input:{v.code}")
                return self._finish(resp, v.message, "rejected", t0)
            query = v.cleaned

        # 2. prompt-injection guard on the user query
        if sg.prompt_injection_guard:
            det = detect_injection(query)
            if det.blocked:
                resp.flags += ["injection:query"] + [f"injection:{c}" for c in det.categories]
                self._log("security", event="injection_blocked", score=det.score, categories=det.categories)
                return self._finish(resp, REFUSAL, "refused", t0)

        # 3. retrieval (with retry + keyword fallback when failure handling is on)
        try:
            retrieved = self._retrieve(query, resp)
        except Exception as exc:
            if not sg.timeout_handling:
                raise
            return self._finish(resp, safe_message(exc), "failed_safe", t0)
        resp.retrieved = [r.to_dict() for r in retrieved]
        if not retrieved:
            self._log("warning", stage="retrieval", message="retrieval returned no chunks")

        # 4. ambiguity -> clarifying question
        if sg.input_validation:
            amb = check_ambiguity(query, retrieved)
            if amb.ambiguous:
                resp.flags.append("ambiguous")
                return self._finish(resp, clarification_message(amb), "clarify", t0)

        # 5. neutralise instructions hidden in retrieved documents
        if sg.prompt_injection_guard:
            retrieved, removed = sanitize_chunks(retrieved)
            if removed:
                resp.flags.append("sanitized:document_injection")
                resp.removed_sentences += removed
                self._log("security", event="document_injection_removed", count=len(removed))

        # 6. confidence & abstention (computed always, enforced only when enabled)
        resp.confidence = retrieval_confidence(query, retrieved, self.retriever)
        if sg.confidence_abstention and should_abstain(resp.confidence["confidence"]):
            resp.flags.append("abstain:low_confidence")
            return self._finish(resp, ABSTAIN_MESSAGE, "abstained", t0)

        # 7. prompt with or without trusted/untrusted separation
        messages = build_messages(query, retrieved, guarded=sg.trust_separation)

        # 8. generation with timeout handling and retry/backoff
        def generate():
            out = self.llm.complete(messages)
            if sg.output_validation and is_malformed(out):
                raise LLMInvalidResponseError("Output failed format validation")
            return out

        try:
            text, resp.attempts = call_with_retry(generate, retries=self._retries(), base=self.backoff_base,
                                                  sleep=self.sleep, on_error=self._on_error(resp, "llm"))
        except LLMError as exc:
            if not sg.timeout_handling:
                raise
            resp.attempts = len([a for a in resp.attempt_log if a.startswith("llm")])
            return self._finish(resp, safe_message(exc), "failed_safe", t0)
        if resp.attempts > 1:
            resp.flags.append(f"recovered_after_{resp.attempts}_attempts")

        # 9. evidence-based answer: drop unsupported sentences
        if sg.evidence_grounding:
            text, removed = enforce_grounding(text, retrieved)
            if removed:
                resp.flags.append("grounding:removed_unsupported")
                resp.removed_sentences += removed
            if not text:
                return self._finish(resp, ABSTAIN_MESSAGE, "abstained", t0)

        # 10. output validation (leaks, injected compliance)
        if sg.output_validation:
            check = validate_output(text)
            if not check.ok:
                resp.flags += [f"output:{i}" for i in check.issues]
                self._log("security", event="output_blocked", issues=check.issues)
                return self._finish(resp, BLOCKED_MESSAGE, "blocked_output", t0)

        cited = sorted({int(n) for n in CITATION.findall(text)})
        resp.citations = [resp.retrieved[n - 1] | {"tag": f"S{n}"} for n in cited if 1 <= n <= len(resp.retrieved)]
        # citations must refer to the (possibly sanitised) chunks actually shown to the model
        for c in resp.citations:
            c["text"] = retrieved[int(c["tag"][1:]) - 1].chunk.text
        return self._finish(resp, text, "answered", t0)
