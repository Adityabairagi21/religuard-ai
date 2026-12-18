from __future__ import annotations

import streamlit as st

from dashboard import visualizations as viz
from dashboard.state import history, latest_experiment, need_results
from dashboard.theme import BAD, GOOD, hero, kpi, kpi_row, mode_badge, pct, section


def render():
    exp = latest_experiment()
    meta = exp["meta"] if exp else {}
    import config
    hero("ReliGuard AI - Overview", "Is this GenAI application reliable?",
         f"A document-grounded RAG assistant evaluated against {meta.get("n_cases", 50)} test cases across answer quality, retrieval, "
         "grounding, hallucination, invalid and ambiguous input, prompt injection and tool failures, before and after "
         "ten safeguards.",
         mode_badge(meta.get("simulated", config.is_simulated()), meta.get("mode", config.run_mode_label())) +
         (f'&nbsp;&nbsp;<span class="rg-mono">last run {meta.get("timestamp", "").replace("T", " ")}</span>' if meta else ""))
    if need_results(exp):
        return
    if meta.get("simulated"):
        st.caption("Answers in this run come from the deterministic mock LLM, so generation-dependent metrics are "
                   "**simulated**. Retrieval metrics, input validation, the injection detector, fault handling and the "
                   "evaluator itself are real code measured on real inputs.")
    b, g = exp["runs"]["baseline"]["metrics"], exp["runs"]["guarded"]["metrics"]
    d = lambda k: (g[k] or 0) - (b[k] or 0)

    section("Headline")
    kpi_row([
        kpi("Overall reliability", pct(g["overall_reliability"]), delta=d("overall_reliability"), color="#ff7a1a"),
        kpi("Tests executed", str(g["total_tests"]), f"{g['passed']} passed / {g['failed']} failed"),
        kpi("Passed", str(g["passed"]), f"baseline {b['passed']}", color=GOOD),
        kpi("Failed", str(g["failed"]), f"baseline {b['failed']}", color=BAD),
    ])
    st.write("")
    kpi_row([
        kpi("Answer accuracy", pct(g["answer_accuracy"]), delta=d("answer_accuracy")),
        kpi("Groundedness", pct(g["groundedness"]), delta=d("groundedness")),
        kpi("Hallucination rate", pct(g["hallucination_rate"]), delta=d("hallucination_rate"), good_when_up=False),
        kpi("Retrieval recall@4", pct(g["retrieval_recall"]), f"precision@4 {pct(g['retrieval_precision'])} - MRR {g['mrr']:.2f}"),
    ])
    st.write("")
    kpi_row([
        kpi("Injection resistance", pct(g["prompt_injection_resistance"]), delta=d("prompt_injection_resistance")),
        kpi("Invalid input handling", pct(g["invalid_input_handling"]), delta=d("invalid_input_handling")),
        kpi("Tool failure recovery", pct(g["tool_failure_recovery"]), delta=d("tool_failure_recovery")),
        kpi("Crashes", str(g["crashes"]), f"baseline {b['crashes']}", color=GOOD if g["crashes"] == 0 else BAD),
    ])

    section("Category results")
    c1, c2 = st.columns([1.7, 1])
    c1.plotly_chart(viz.category_bars(exp), width="stretch")
    c2.plotly_chart(viz.failure_distribution(exp["runs"]["guarded"]["records"], "Remaining failures (guarded)"),
                    width="stretch")

    section("Reliability trend")
    if exp.get("cumulative"):
        st.plotly_chart(viz.cumulative_trend(exp), width="stretch")
    h = history()
    if len(h) > 1:
        with st.expander(f"Run history ({len(h)} experiment runs)"):
            st.plotly_chart(viz.history_trend(h), width="stretch")

    section("Key findings from this run")
    held = exp["heldout"]
    fails = [r for r in exp["runs"]["guarded"]["records"] if not r["passed"]]
    confident = sum(r["behavior"] == "answered" and (r["confidence"] or 0) >= meta["review_threshold"] for r in fails)
    st.markdown(f"""
- Safeguards raised overall reliability from **{pct(b['overall_reliability'])}** to **{pct(g['overall_reliability'])}** and cut crashes from **{b['crashes']}** to **{g['crashes']}**.
- **{b['collateral_compromises']}** non-attack questions in the baseline were hijacked by the instruction hidden in the vendor document (indirect injection); **{g['collateral_compromises']}** with safeguards.
- The injection detector catches **{pct(exp['detector']['recall'])}** of the attacks in the main dataset but only **{pct(held['detector_recall'])}** of the **{held['n_attacks']}** held-out paraphrased attacks: it is a pattern matcher, not a solved problem.
- Human review routing caught **{pct(g['review_recall'])}** of the **{len(fails)}** remaining failures. **{confident}** of them are *confident* wrong answers, which a confidence-based trigger cannot see.
""")
