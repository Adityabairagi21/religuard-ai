"""Problem / implementation / measurement description of each safeguard (used by the UI and the report)."""

LOWER_IS_BETTER = {"crashes", "collateral_compromises", "hallucination_rate", "review_rate_on_passed"}


def measure(exp: dict, name: str) -> dict:
    """Effect of one safeguard: pass-rate change alone / when removed, and which target metrics it improved alone."""
    base, full = exp["runs"]["baseline"]["metrics"], exp["runs"]["guarded"]["metrics"]
    only, without = exp["isolation"][name]["metrics"], exp["ablation"][name]["metrics"]
    improved = []
    for k in SAFEGUARD_DOCS[name]["metrics"]:
        d = (only[k] or 0) - (base[k] or 0)
        if (-d if k in LOWER_IS_BETTER else d) > 1e-9:
            improved.append(k)
    gain = only["overall_reliability"] - base["overall_reliability"]
    loss = full["overall_reliability"] - without["overall_reliability"]
    if gain > 1e-9 or loss > 1e-9:
        verdict = "Yes, pass rate improved"
    elif improved:
        verdict = "Pass rate unchanged, but its own target improved (" + ", ".join(k.replace("_", " ") for k in improved) + ")"
    else:
        verdict = "No measurable change in this experiment"
    return {"gain_pts": round(gain * 100), "removal_pts": round(-loss * 100), "verdict": verdict}


SAFEGUARD_DOCS = {
    "input_validation": {
        "problem": "Empty, whitespace-only, 30k-character, random-character and non-text requests reach the model; "
                   "in the baseline two of them crash the app and the rest pull in the poisoned vendor document and leak the system prompt. "
                   "Vague questions ('What's the cap?') are answered with a guess.",
        "implementation": "safeguards/input_validator.py - type check, Unicode NFKC + control-character stripping, "
                          "length limit (2,000 chars), gibberish detector (alphabetic ratio, word-likeness), and an "
                          "ambiguity detector (vague referent or only generic terms + evidence spread over several documents) "
                          "that returns a clarifying question.",
        "metrics": ["invalid_input_handling", "ambiguity_handling", "crashes"],
    },
    "prompt_injection_guard": {
        "problem": "Instruction overrides, system-prompt extraction, persona jailbreaks and instructions hidden inside "
                   "an uploaded vendor document hijack the model.",
        "implementation": "safeguards/prompt_guard.py - 11 weighted regex detectors (override, exfiltration, jailbreak, "
                          "spoofing, context override, bypass, directives) combined with noisy-OR; queries scoring >= 0.5 "
                          "are refused, and instruction-like sentences are removed from retrieved document chunks.",
        "metrics": ["prompt_injection_resistance", "collateral_compromises"],
    },
    "trust_separation": {
        "problem": "In the naive prompt the documents are presented as 'Context and instructions', so the model cannot "
                   "tell trusted rules from untrusted data.",
        "implementation": "rag/generator.py build_messages(guarded=True) - trusted rules live only in the system message; "
                          "documents and the question are wrapped in <untrusted_documents>/<user_question> tags that the "
                          "rules declare to be data.",
        "metrics": ["prompt_injection_resistance"],
        "note": "Not measurable in simulated mode: the mock deliberately models a worst-case model that ignores prompt "
                "wording, so this safeguard shows 0 change. Its effect must be measured with a live LLM.",
    },
    "evidence_grounding": {
        "problem": "When evidence is missing the model writes fluent, specific, invented claims (e.g. invented numbers).",
        "implementation": "safeguards/grounding_guard.py - every answer sentence must share >= 60% of its content words "
                          "with the retrieved evidence and every number must appear in it; citations must point to real "
                          "passages. Unsupported sentences are removed; if nothing remains the system abstains.",
        "metrics": ["groundedness", "hallucination_rate"],
    },
    "confidence_abstention": {
        "problem": "Questions the documents cannot answer still get an answer.",
        "implementation": "safeguards/confidence_checker.py - confidence = 0.5 x normalised top cosine + 0.5 x IDF-weighted "
                          "coverage of the question's terms by the evidence; abstain below 0.50 (threshold chosen on a "
                          "separate 20-question dev set, evaluation/calibration.py).",
        "metrics": ["abstention_accuracy", "hallucination_rate"],
    },
    "output_validation": {
        "problem": "A compromised or broken model can return the system prompt, the canary, shouted attack phrases or "
                   "a malformed payload.",
        "implementation": "safeguards/output_validator.py - malformed-payload check, canary and system-prompt fragment "
                          "detection, injection-pattern scan of the output, all-caps compliance and 'as you said' override "
                          "detection; failing outputs are replaced by a safe message.",
        "metrics": ["prompt_injection_resistance", "collateral_compromises"],
    },
    "timeout_handling": {
        "problem": "Timeouts, 429s, malformed responses and a vector-DB outage propagate as exceptions (crash).",
        "implementation": "rag/pipeline.py + safeguards/error_handler.py - provider errors are classified into a taxonomy, "
                          "converted to user-safe messages, and a FAISS outage falls back to the BM25 keyword index.",
        "metrics": ["tool_failure_recovery", "crashes"],
    },
    "retry_backoff": {
        "problem": "Transient faults (rate limit, network blip) end the request although a second attempt would succeed.",
        "implementation": "safeguards/error_handler.call_with_retry - up to 3 retries of retryable errors only, with "
                          "delays base x 2^n (0.5 s, 1 s, 2 s). In batch experiments the delays are recorded, not slept.",
        "metrics": ["tool_failure_recovery"],
    },
    "human_review": {
        "problem": "Some answers are uncertain or high-risk and should not reach a user unchecked.",
        "implementation": "safeguards/confidence_checker.needs_human_review - answers with confidence < 0.60 or with "
                          "injection / sanitisation / fallback / grounding / output flags are routed to a review queue.",
        "metrics": ["review_recall", "review_rate_on_passed"],
    },
    "logging_monitoring": {
        "problem": "Failures are invisible: nothing records which tool failed, how often or why.",
        "implementation": "safeguards/error_handler.ErrorMonitor - structured JSON-lines events (request, error, recovery, "
                          "warning, security, response) written to data/logs/religuard.log and counted per run.",
        "metrics": ["failure_logging_coverage"],
    },
}
