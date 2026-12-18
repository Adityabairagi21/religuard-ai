"""Every dashboard page renders without an exception (Streamlit's headless AppTest)."""
import pytest
from streamlit.testing.v1 import AppTest

import config

ROOT = config.ROOT
PAGES = ["Overview", "RAG Playground", "Dataset Manager", "Run Evaluation", "Test Results", "Hallucination Analysis",
         "Security & Injection Tests", "Tool Failure Lab", "Safeguards", "Reports & Documentation"]


def open_page(name):
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    if name != "Overview":
        at.sidebar.radio(key="page").set_value(name).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


@pytest.fixture(params=["full", "quick", "none"])
def results(request, evaluator):
    from evaluation.evaluation_runner import run_experiment
    if request.param != "none":
        run_experiment(ablation=request.param == "full", evaluator=evaluator)
    return request.param


def test_all_pages_render(results):
    for name in PAGES:
        open_page(name)


def test_playground_answers():
    at = open_page("RAG Playground")
    at.text_area[0].set_value("What is the minimum password length?")
    next(b for b in at.button if b.label == "Ask").click().run()
    assert not at.exception and any("14 characters" in m.value for m in at.markdown)


def test_tool_lab_recovers():
    at = open_page("Tool Failure Lab")
    next(b for b in at.button if b.label == "Run with fault").click().run()
    assert not at.exception and any("14 characters" in m.value for m in at.markdown)


def test_run_page_executes_quick_experiment():
    at = open_page("Run Evaluation")
    at.toggle[0].set_value(False)
    next(b for b in at.button if b.label == "Run experiment").click().run()
    assert not at.exception and at.success
    assert (config.RESULTS_DIR / "latest_experiment.json").exists()
