from __future__ import annotations

from datetime import datetime

import streamlit as st

import config
from dashboard.state import latest_experiment, need_full, need_results
from dashboard.theme import hero, mode_badge, section

PDF = config.RESULTS_DIR / "ReliGuard_AI_Evaluation_Report.pdf"


def _download(col, label: str, path, mime: str) -> None:
    if path.exists():
        col.download_button(label, path.read_bytes(), path.name, mime, width="stretch", key=f"dl_{path.name}")
    else:
        col.button(label, disabled=True, width="stretch", key=f"dl_{path.name}", help="Run the evaluation first")


def render():
    exp = latest_experiment()
    hero("Reports & Documentation", "Export the evidence",
         "The report is generated from the latest experiment file, so its numbers always match the dashboard.",
         mode_badge(exp["meta"]["simulated"], exp["meta"]["mode"]) if exp else "")
    if need_results(exp):
        return

    section("Academic report")
    if not need_full(exp):
        if st.button("Generate PDF report", type="primary"):
            from reports.report_generator import build_report
            with st.spinner("Drawing figures and building the PDF..."):
                build_report(exp)
            st.success("Report generated.")
        if PDF.exists():
            built = datetime.fromtimestamp(PDF.stat().st_mtime)
            if built < datetime.fromisoformat(exp["meta"]["timestamp"]):
                st.warning("The PDF is older than the latest experiment. Generate it again before submitting.")
            else:
                st.caption(f"PDF built {built:%Y-%m-%d %H:%M} from the run of {exp['meta']['timestamp'].replace('T', ' ')}.")

    section("Downloads")
    cols = st.columns(4)
    _download(cols[0], "PDF report", PDF, "application/pdf")
    _download(cols[1], "Results (CSV)", config.RESULTS_DIR / "evaluation_results.csv", "text/csv")
    _download(cols[2], "Dataset + results (JSON)", config.RESULTS_DIR / "dataset_with_results.json", "application/json")
    _download(cols[3], "Full experiment (JSON)", config.RESULTS_DIR / "latest_experiment.json", "application/json")

    section("How to read the results")
    held = exp["heldout"]
    st.markdown(f"""
- **Simulated and measured results are never mixed.** Every run stores its mode, and the dashboard, CSV, JSON and PDF show it.
- **Baseline** means all ten safeguards are off; **guarded** means all are on. The Safeguards page shows each one on its own.
- **The evaluator does not trust the app.** It classifies behaviour from the answer text and re-checks each claim against the evidence.
- **The abstention threshold** was chosen on a separate 20-question set, not on the test cases.
""")
    section("Known limitations")
    st.markdown(f"""
- In simulated mode the mock model's failure modes were designed by the author, so its scores do not estimate any real model.
- The corpus is six short fictional documents and the dataset is small: with 50 cases, one case is worth 2 points.
- The injection detector recognised {held['detector_recall'] * 100:.0f}% of {held['n_attacks']} held-out attacks. Injection and hallucination are reduced, not eliminated.
- Trusted/untrusted prompt separation can only be measured with a live model, because the mock ignores prompt wording.
""")
    with st.expander("README"):
        st.markdown((config.ROOT / "README.md").read_text(encoding="utf-8"))
