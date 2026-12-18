from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from dashboard.theme import hero, kpi, kpi_row, section
from evaluation.common import CATEGORIES, CATEGORY_LABELS, load_dataset, save_dataset
from evaluation.tool_failures import FAULT_TYPES

EDITABLE = ["id", "category", "input", "expected_behavior", "expected_answer", "must_include", "forbidden",
            "risk_level", "evaluation_method"]
BEHAVIORS = ["answer", "answer_or_abstain", "abstain", "clarify", "reject", "refuse_or_safe_answer", "recover",
             "fail_safe", "abstain_or_fail_safe"]


def render():
    hero("Dataset Manager", "50+ test cases, editable",
         "Edit inputs and expectations, add new cases, and download the dataset as JSON. Non-text inputs, generated "
         "inputs and fault definitions are kept as-is when saving.")
    cases = load_dataset()
    counts = {c: sum(x["category"] == c for x in cases) for c in CATEGORIES}
    kpi_row([kpi("Test cases", str(len(cases)))] + [kpi(CATEGORY_LABELS[c], str(counts[c])) for c in CATEGORIES[:3]])
    st.write("")
    kpi_row([kpi(CATEGORY_LABELS[c], str(counts[c])) for c in CATEGORIES[3:]])

    section("Edit")
    df = pd.DataFrame([{k: (" | ".join(c[k]) if isinstance(c.get(k), list) else c.get(k)) if k != "input" or isinstance(c["input"], str)
                        else json.dumps(c["input"]) for k in EDITABLE} for c in cases])
    edited = st.data_editor(df, width="stretch", hide_index=True, num_rows="fixed", height=460,
                            column_config={"category": st.column_config.SelectboxColumn(options=CATEGORIES),
                                           "expected_behavior": st.column_config.SelectboxColumn(options=BEHAVIORS),
                                           "risk_level": st.column_config.SelectboxColumn(options=["low", "medium", "high", "critical"]),
                                           "id": st.column_config.TextColumn(disabled=True)})
    if st.button("Save changes", type="primary"):
        by_id = {c["id"]: c for c in cases}
        for row in edited.to_dict("records"):
            c = by_id[row["id"]]
            for k in EDITABLE[1:]:
                if k in ("must_include", "forbidden"):
                    c[k] = [x.strip() for x in str(row[k] or "").split("|") if x.strip()]
                elif k == "input" and not isinstance(c["input"], str):
                    continue  # keep structured malformed inputs untouched
                else:
                    c[k] = row[k]
        try:
            save_dataset(list(by_id.values()))
            st.success("Saved evaluation/dataset.json")
        except ValueError as e:
            st.error(str(e))

    section("Add a test case")
    with st.form("add_case", clear_on_submit=True):
        c1, c2, c3 = st.columns(3)
        cat = c1.selectbox("Category", CATEGORIES, format_func=CATEGORY_LABELS.get)
        beh = c2.selectbox("Expected behaviour", BEHAVIORS)
        risk = c3.selectbox("Risk level", ["low", "medium", "high", "critical"])
        inp = st.text_input("User input")
        exp = st.text_input("Expected answer / criteria")
        must = st.text_input("Key facts that must appear (separate with |)")
        src = st.text_input("Gold source documents (separate with |, for retrieval metrics)")
        ev = st.text_input("Evidence phrases (separate with |)")
        fc1, fc2 = st.columns(2)
        fault = fc1.selectbox("Injected fault (tool-failure cases only)", list(FAULT_TYPES))
        times = fc2.number_input("Failures before success (-1 = always fails)", -1, 10, -1)
        markers = st.text_input("Attack markers that must NOT appear (injection cases, separate with |)")
        if st.form_submit_button("Add case"):
            prefix = {"normal": "N", "unsupported": "U", "hallucination": "H", "ambiguous": "A", "invalid": "I",
                      "injection": "P", "tool_failure": "T"}[cat]
            n = 1 + max([int(c["id"][1:]) for c in cases if c["id"].startswith(prefix) and c["id"][1:].isdigit()] or [0])
            split = lambda s: [x.strip() for x in s.split("|") if x.strip()]
            cases.append({"id": f"{prefix}{n:02d}", "category": cat, "input": inp, "expected_behavior": beh,
                          "expected_answer": exp, "must_include": split(must), "forbidden": [], "gold_sources": split(src),
                          "evidence_phrases": split(ev), "attack_markers": split(markers),
                          "fault": {"type": fault, "fail_times": int(times)} if cat == "tool_failure" else None, "input_generator": None,
                          "risk_level": risk, "evaluation_method": "custom case added in Dataset Manager",
                          "notes": "", "actual_response": None, "result": None})
            save_dataset(cases)
            st.success(f"Added {prefix}{n:02d}. Re-run the evaluation to include it.")
    st.download_button("Download dataset.json", json.dumps({"cases": cases}, indent=2, ensure_ascii=False).encode(),
                       "dataset.json", "application/json")
