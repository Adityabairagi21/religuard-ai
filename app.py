"""ReliGuard AI - Streamlit entry point. Run with: streamlit run app.py"""
from __future__ import annotations

import streamlit as st

import config
from dashboard import dataset_manager, overview, playground, reports_page, results, run_page
from dashboard.theme import inject_css

PAGES = {
    "Overview": overview.render,
    "RAG Playground": playground.render_playground,
    "Dataset Manager": dataset_manager.render,
    "Run Evaluation": run_page.render,
    "Test Results": results.render_results,
    "Hallucination Analysis": results.render_hallucination,
    "Security & Injection Tests": results.render_security,
    "Tool Failure Lab": playground.render_tool_lab,
    "Safeguards": results.render_safeguards,
    "Reports & Documentation": reports_page.render,
}


def main() -> None:
    st.set_page_config(page_title="ReliGuard AI", page_icon=":material/verified_user:", layout="wide")
    inject_css()
    with st.sidebar:
        st.markdown('<div class="rg-eyebrow">ReliGuard AI</div>'
                    '<div class="rg-kpi-sub" style="margin-bottom:14px">Reliability evaluation for GenAI apps</div>',
                    unsafe_allow_html=True)
        page = st.radio("Navigation", list(PAGES), label_visibility="collapsed", key="page")
        cls, text = ("rg-badge-sim", "SIMULATED MODE") if config.is_simulated() else ("rg-badge-live", "LIVE LLM")
        st.markdown(f'<div style="margin-top:16px"><span class="rg-badge {cls}">{text}</span>'
                    f'<div class="rg-kpi-sub">{config.run_mode_label()}</div></div>', unsafe_allow_html=True)
    PAGES[page]()


main()
