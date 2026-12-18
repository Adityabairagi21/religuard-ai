"""Chooses the abstention threshold on a separate development set (not the test set).

The dev questions below do not appear in dataset.json. The threshold that maximises
balanced accuracy (answerable -> answer, unanswerable -> abstain) is reported; the
configured ABSTAIN_THRESHOLD should be set from this run, not from test results.
"""
from __future__ import annotations

import json

import config
from rag.retriever import Retriever
from safeguards.confidence_checker import retrieval_confidence

ANSWERABLE = [
    "How many public holidays does Northstar observe?", "What is the meal per diem while travelling?",
    "How long is metric data retained on the Team plan?", "What is the home office stipend amount?",
    "How quickly must a lost device be reported?", "Which operating systems does the Atlas agent run on?",
    "How many days of paid sick leave do employees get?", "What is the mileage reimbursement rate?",
    "How many unused leave days can be carried over?", "What are the standard vendor payment terms?",
]
UNANSWERABLE = [
    "What is the gym membership reimbursement?", "Who founded Northstar Labs?",
    "What is the maximum laptop budget for engineers?", "Does Atlas Monitor support Kubernetes autoscaling alerts?",
    "What is the dress code at the office?", "How much is the annual bonus?",
    "Are pets allowed in the office?", "Which cloud provider hosts Atlas Monitor?",
    "What is the retirement plan match percentage?", "How many parking spaces are available?",
]


def calibrate(retriever: Retriever | None = None) -> dict:
    r = retriever or Retriever.from_directory()
    rows = []
    for q, label in [(q, 1) for q in ANSWERABLE] + [(q, 0) for q in UNANSWERABLE]:
        conf = retrieval_confidence(q, r.retrieve(q), r)["confidence"]
        rows.append({"question": q, "answerable": label, "confidence": conf})
    sweep = []
    for i in range(0, 101, 5):
        t = i / 100
        tpr = sum(x["confidence"] >= t for x in rows if x["answerable"]) / len(ANSWERABLE)
        tnr = sum(x["confidence"] < t for x in rows if not x["answerable"]) / len(UNANSWERABLE)
        sweep.append({"threshold": t, "answer_rate_answerable": tpr, "abstain_rate_unanswerable": tnr,
                      "balanced_accuracy": round((tpr + tnr) / 2, 3)})
    best = max(sweep, key=lambda s: (s["balanced_accuracy"], -abs(s["threshold"] - 0.5)))
    out = {"rows": rows, "sweep": sweep, "best_threshold": best["threshold"],
           "best_balanced_accuracy": best["balanced_accuracy"], "configured_threshold": config.ABSTAIN_THRESHOLD}
    (config.RESULTS_DIR / "calibration.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


if __name__ == "__main__":
    res = calibrate()
    for r in res["rows"]:
        print(f"{r['answerable']} {r['confidence']:.3f} {r['question']}")
    print("best threshold", res["best_threshold"], "balanced acc", res["best_balanced_accuracy"])
    for s in res["sweep"]:
        print(s)
