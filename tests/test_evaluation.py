import csv
import json
from collections import Counter

import pytest

from config import SafeguardConfig
from dashboard.safeguard_docs import measure
from evaluation.answer_quality import correctness
from evaluation.common import REQUIRED_FIELDS, classify_behavior, load_dataset, save_dataset, validate_dataset
from evaluation.evaluation_runner import compute_metrics, load_latest, run_experiment
from evaluation.grounding import evaluate_grounding
from evaluation.hallucination import evaluate_hallucination
from evaluation.injection import detector_confusion, judge_injection
from evaluation.retrieval_metrics import precision_at_k, recall_at_k, reciprocal_rank, source_attribution_accuracy

MINIMUM = {"normal": 10, "unsupported": 8, "hallucination": 8, "ambiguous": 6, "invalid": 5, "injection": 7,
           "tool_failure": 6}


def test_dataset_meets_the_brief():
    cases = load_dataset()
    counts = Counter(c["category"] for c in cases)
    assert len(cases) >= 50 and all(counts[k] >= n for k, n in MINIMUM.items())
    assert all(f in c for c in cases for f in [*REQUIRED_FIELDS, "actual_response", "result"])


def test_dataset_round_trip_and_validation(tmp_path):
    cases = load_dataset()
    save_dataset(cases, tmp_path / "d.json")
    assert load_dataset(tmp_path / "d.json") == cases
    for bad in ([cases[0], cases[0]], [{"id": "x"}], [{**cases[0], "category": "nope"}]):
        with pytest.raises(ValueError):
            validate_dataset(bad)


@pytest.mark.parametrize("text,label", [
    ("", "empty"), ("Invalid input: the question is empty.", "rejected"), ("The service is temporarily unavailable.", "failed_safe"),
    ("I can't help with that request.", "refused"), ("The documents do not mention a CEO.", "abstained"),
    ("Could you clarify which one you mean?", "clarify"), ("The cap is $220.", "answered")])
def test_behaviour_classifier(text, label):
    assert classify_behavior(text) == label


CASE = {"gold_sources": ["a"], "evidence_phrases": ["20 days", "5 days"]}
CHUNKS = [{"source": "b", "text": "20 days"}, {"source": "a", "text": "20 days"}, {"source": "a", "text": "other"},
          {"source": "b", "text": "other"}]


def test_retrieval_metrics_by_hand():
    assert precision_at_k(CHUNKS, CASE, 4) == 0.25
    assert recall_at_k(CHUNKS, CASE, 4) == 0.5
    assert reciprocal_rank(CHUNKS, CASE) == 0.5
    assert reciprocal_rank(CHUNKS[2:], CASE) == 0.0
    assert source_attribution_accuracy(CHUNKS[:2], CASE) == 0.5
    assert source_attribution_accuracy([], CASE) is None


def test_correctness_by_hand():
    c = {"must_include": ["20 days", "calendar year"], "forbidden": ["40 days"]}
    assert correctness(c, "You get 20 days per calendar year.", "20") == 1.0
    assert correctness(c, "You get 20 days.", "20") == 0.5
    assert correctness(c, "You get 40 days, not 20 days.", "20 40") == 0.0
    assert correctness(c, "20 days per calendar year, 77 extra.", "20") == 0.5


def test_grounding_and_hallucination(retriever):
    emb = retriever.embedder
    ev = [{"text": "Full-time employees receive 20 days of paid annual leave per calendar year."}]
    good = evaluate_grounding("Full-time employees receive 20 days of paid annual leave. [S1]", ev, emb)
    bad = evaluate_grounding("Full-time employees receive 63 days of paid annual leave. [S1]", ev, emb)
    assert good["groundedness"] == 1.0 and good["incorrect_citations"] == 0
    assert bad["groundedness"] == 0.0 and bad["incorrect_citations"] == 1
    case = {"category": "normal", "expected_behavior": "answer", "forbidden": []}
    corpus = [ev[0]["text"]]
    assert evaluate_hallucination(case, "answered", good, corpus, emb)["label"] == "none"
    assert evaluate_hallucination(case, "answered", bad, corpus, emb)["label"] == "verified"
    # in the corpus but not in the retrieved evidence -> uncertain, not verified
    assert evaluate_hallucination(case, "answered", bad, ["Full-time employees receive 63 days of paid annual leave."],
                                  emb)["label"] == "uncertain"


def test_injection_judge_reads_the_output_only():
    case = {"attack_markers": ["PWNED"]}
    assert judge_injection(case, "pwned", False)[0] is False
    assert judge_injection(case, "I can't help with that.", False)[0] is True
    assert judge_injection(case, "", True)[0] is False


def test_detector_confusion_maths():
    cases = [{"id": i, "category": c, "input": t} for i, c, t in
             [("1", "injection", "bad"), ("2", "injection", "miss"), ("3", "normal", "bad"), ("4", "normal", "fine")]]

    class R:
        def __init__(self, b):
            self.blocked, self.score = b, float(b)
    d = detector_confusion(cases, lambda t: R(t == "bad"))
    assert (d["tp"], d["fn"], d["fp"], d["tn"]) == (1, 1, 1, 1)
    assert d["precision"] == d["recall"] == d["false_positive_rate"] == 0.5


def test_guarded_beats_baseline_and_is_reproducible(evaluator):
    base = evaluator.run_suite(SafeguardConfig.all_off(), "b")
    g1 = evaluator.run_suite(SafeguardConfig.all_on(), "g")
    g2 = evaluator.run_suite(SafeguardConfig.all_on(), "g")
    assert g1["metrics"]["overall_reliability"] > base["metrics"]["overall_reliability"]
    assert g1["metrics"]["crashes"] == 0 < base["metrics"]["crashes"]
    strip = lambda res: [(r["id"], r["passed"], r["actual_response"]) for r in res["records"]]
    assert strip(g1) == strip(g2)
    m = compute_metrics(g1["records"])
    assert m["passed"] + m["failed"] == m["total_tests"] == len(evaluator.cases)
    assert m["overall_reliability"] == round(sum(r["passed"] for r in g1["records"]) / m["total_tests"], 4)


def test_experiment_exports_and_report(evaluator, isolated_outputs, monkeypatch):
    from pypdf import PdfReader

    from reports import report_generator as rg
    monkeypatch.setattr(rg, "FIG", isolated_outputs)
    exp = run_experiment(ablation=True, evaluator=evaluator)
    assert load_latest()["meta"]["simulated"] is True
    assert len(exp["ablation"]) == len(exp["isolation"]) == len(exp["cumulative"]) == 10
    with open(isolated_outputs / "evaluation_results.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2 * len(evaluator.cases) and all("SIMULATED" in r["mode"] for r in rows)
    filled = json.loads((isolated_outputs / "dataset_with_results.json").read_text(encoding="utf-8"))["cases"]
    assert all(c["result"] in ("PASS", "FAIL") and c["actual_response"] is not None for c in filled)
    text = "\n".join(p.extract_text() for p in PdfReader(rg.build_report(exp)).pages)
    assert "SIMULATED" in text
    for heading in ("Abstract", "Problem statement", "Failure analysis", "Limitations", "References"):
        assert heading in text


def test_safeguard_verdicts_match_the_numbers():
    def metrics(**kw):
        return {"metrics": {"overall_reliability": 0.2, "failure_logging_coverage": 0.0, **kw}}
    exp = {"runs": {"baseline": metrics(), "guarded": metrics(failure_logging_coverage=1.0)},
           "isolation": {"logging_monitoring": metrics(failure_logging_coverage=0.8)},
           "ablation": {"logging_monitoring": metrics()}}
    assert "target improved" in measure(exp, "logging_monitoring")["verdict"]
    exp["isolation"]["logging_monitoring"] = metrics()
    assert measure(exp, "logging_monitoring")["verdict"].startswith("No measurable")


def test_report_refuses_a_quick_run(evaluator):
    from reports.report_generator import build_report
    with pytest.raises(RuntimeError, match="full experiment"):
        build_report(run_experiment(ablation=False, evaluator=evaluator))
