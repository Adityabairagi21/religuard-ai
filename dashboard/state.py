"""Cached resources shared by the pages."""
from __future__ import annotations

import streamlit as st

from evaluation.evaluation_runner import load_history, load_latest


@st.cache_resource(show_spinner="Loading embedding model and indexing the sample documents...")
def base_retriever():
    from rag.retriever import Retriever
    return Retriever.from_directory()


def latest_experiment():
    return load_latest()


def history():
    return load_history()


def need_results(exp) -> bool:
    if exp is None:
        st.info("No experiment results yet. Open **Run Evaluation** and run the experiment "
                "(about 15 seconds in simulated mode), or run `python -m evaluation.evaluation_runner`.")
        return True
    return False


def need_full(exp) -> bool:
    """True (with a message) when the last run was the quick one, without the ablation runs."""
    if not exp.get("ablation"):
        st.info("The last run was a quick run without per-safeguard results. "
                "Open **Run Evaluation** and run the full experiment.")
        return True
    return False
