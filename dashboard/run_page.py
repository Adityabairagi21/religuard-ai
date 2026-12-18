from __future__ import annotations

import streamlit as st

import config
from dashboard.state import base_retriever
from dashboard.theme import hero, kpi, kpi_row, mode_badge, pct
from evaluation.evaluation_runner import Evaluator, ProviderUnavailable, run_experiment


def render():
    hero("Run Evaluation", "Execute the experiment",
         "Runs every test case twice (no safeguards / all safeguards). The full experiment also runs every safeguard "
         "alone, every leave-one-out combination, the cumulative stack, the held-out injection set and the threshold "
         "calibration.", mode_badge(config.is_simulated(), config.run_mode_label()))
    if config.is_simulated():
        if config.missing_key():
            st.error(f"LLM_PROVIDER is `{config.LLM_PROVIDER}` but no API key is set, so the mock model is being used.")
        st.warning("Simulated mode: answers come from the deterministic mock LLM. Results will be labelled SIMULATED. "
                   "Set LLM_PROVIDER and an API key in `.env` to measure a real model.")
    else:
        st.info(f"Live mode: a few hundred LLM calls for the full experiment (identical prompts are sent once). This uses your API quota.")
    full = st.toggle("Full experiment (ablation, held-out set, calibration)", value=True)
    if st.button("Run experiment", type="primary", width="stretch"):
        bar = st.progress(0.0, text="Starting...")
        total_runs = 32 if full else 2
        state = {"run": 0}

        def progress(i, n, msg):
            if i == 1:
                state["run"] += 1
            bar.progress(min(1.0, ((state["run"] - 1) * n + i) / (total_runs * n)), text=msg)

        try:
            exp = run_experiment(ablation=full, progress=progress, evaluator=Evaluator(retriever=base_retriever()))
        except ProviderUnavailable as e:
            bar.empty()
            st.error(f"Experiment stopped, nothing was saved. {e}")
            return
        bar.progress(1.0, text=f"Done in {exp['meta']['duration_s']} s")
        b, g = exp["runs"]["baseline"]["metrics"], exp["runs"]["guarded"]["metrics"]
        kpi_row([kpi("Baseline reliability", pct(b["overall_reliability"])),
                 kpi("Guarded reliability", pct(g["overall_reliability"]), delta=g["overall_reliability"] - b["overall_reliability"]),
                 kpi("Crashes", f"{b['crashes']} -> {g['crashes']}"),
                 kpi("Saved", "results/", "JSON, CSV and dataset with results")])
        st.success("Saved to data/results/. Open Overview or Test Results to explore.")
