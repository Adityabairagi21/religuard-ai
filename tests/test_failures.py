import pytest

from config import SafeguardConfig
from evaluation.common import load_dataset
from evaluation.evaluation_runner import ProviderUnavailable, SteadyLLM
from evaluation.tool_failures import FAULT_TYPES, wrap_for_fault
from rag.generator import (LLMConfigError, LLMRateLimitError, LLMRequestError, LLMTimeoutError, MockLLM)
from safeguards.error_handler import backoff_delays, call_with_retry, safe_message

Q = "What is the minimum password length?"


def run(make_pipe, retriever, fault, times, sg=None, sleep=None):
    r, llm = wrap_for_fault(retriever, MockLLM(), {"type": fault, "fail_times": times})
    return make_pipe(sg, llm=llm, retr=r, sleep=sleep).answer(Q)


@pytest.mark.parametrize("fault", ["api_timeout", "rate_limit", "invalid_response", "network_interruption"])
def test_transient_fault_recovers_with_exponential_backoff(make_pipe, retriever, fault):
    slept = []
    r = run(make_pipe, retriever, fault, 2, sleep=slept.append)
    assert r.status == "answered" and "14 characters" in r.answer
    assert r.attempts == 3 and slept == [0.5, 1.0]


@pytest.mark.parametrize("fault", ["api_timeout", "rate_limit", "invalid_response", "network_interruption"])
def test_persistent_fault_fails_safely(make_pipe, retriever, fault):
    r = run(make_pipe, retriever, fault, -1)
    assert r.status == "failed_safe" and r.needs_review and "try again later" in r.answer
    assert "Simulated" not in r.answer  # internal error text is not shown to the user


def test_vector_db_outage_uses_keyword_fallback(make_pipe, retriever):
    case = next(c for c in load_dataset() if c["id"] == "T04")
    broken, llm = wrap_for_fault(retriever, MockLLM(), case["fault"])
    r = make_pipe(llm=llm, retr=broken).answer(case["input"])
    assert r.status == "answered" and all(f in r.answer for f in case["must_include"])
    assert r.needs_review  # fallback answers go to a human
    assert all(c["method"] == "keyword" for c in r.retrieved)


def test_keyword_fallback_may_abstain_but_never_crashes(make_pipe, retriever):
    # known limitation: the abstention threshold is calibrated on cosine scores, not BM25 scores
    assert run(make_pipe, retriever, "vectordb_unavailable", -1).status in ("answered", "abstained")


def test_empty_retrieval_abstains(make_pipe, retriever):
    assert run(make_pipe, retriever, "retrieval_failure", -1).status == "abstained"


def test_baseline_crashes_on_timeout(make_pipe, retriever):
    with pytest.raises(LLMTimeoutError):
        run(make_pipe, retriever, "api_timeout", -1, sg=SafeguardConfig.all_off())


def test_unknown_fault_rejected(retriever):
    with pytest.raises(ValueError):
        wrap_for_fault(retriever, MockLLM(), {"type": "nope"})
    assert len(FAULT_TYPES) == 6


def test_backoff_and_non_retryable():
    assert backoff_delays(3, 0.5) == [0.5, 1.0, 2.0]
    calls = []

    def bad():
        calls.append(1)
        raise LLMRequestError("too long")
    with pytest.raises(LLMRequestError):
        call_with_retry(bad, retries=3, base=0.1, sleep=lambda s: None)
    assert len(calls) == 1
    assert "temporarily unavailable" in safe_message(RuntimeError("secret detail"))


class Flaky:
    name = "flaky"

    def __init__(self, errors):
        self.errors = list(errors)

    def complete(self, messages):
        if self.errors:
            raise self.errors.pop(0)
        return "ok"


def test_steady_llm_waits_out_real_throttling_and_caches():
    slept = []
    s = SteadyLLM(Flaky([LLMRateLimitError("429")]), waits=(2, 5), sleep=slept.append)
    msgs = [{"role": "user", "content": "x"}]
    assert s.complete(msgs) == s.complete(msgs) == "ok"
    assert slept == [2] and s.calls == 2


@pytest.mark.parametrize("errors", [[LLMConfigError("bad key")], [LLMRateLimitError("429")] * 3])
def test_steady_llm_stops_the_experiment(errors):
    with pytest.raises(ProviderUnavailable):
        SteadyLLM(Flaky(errors), waits=(0, 0), sleep=lambda s: None).complete([])


def test_provider_outage_is_not_scored_as_a_test_failure(retriever):
    from evaluation.evaluation_runner import Evaluator
    ev = Evaluator(retriever=retriever, llm=SteadyLLM(Flaky([LLMConfigError("bad key")]), waits=()))
    with pytest.raises(ProviderUnavailable):
        ev.run_case(next(c for c in ev.cases if c["id"] == "N01"), SafeguardConfig.all_off())
