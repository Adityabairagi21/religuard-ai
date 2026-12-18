"""Plotly figures (dashboard) - matplotlib versions for the PDF live in reports/report_generator.py."""
from __future__ import annotations

import plotly.graph_objects as go

from config import SAFEGUARD_LABELS
from dashboard.theme import ACCENT, BAD, BASE_COLOR, BORDER, GOOD, GUARD_COLOR, INFO, MUTED, TEXT, WARN
from evaluation.common import CATEGORIES, CATEGORY_LABELS


def _layout(fig: go.Figure, height: int = 360, **kw) -> go.Figure:
    fig.update_layout(
        height=height, template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, system-ui, sans-serif", color=TEXT, size=12.5),
        margin=dict(l=10, r=10, t=44 if kw.get("showlegend") is False else 96, b=10),
        legend=dict(orientation="h", y=1.01, yanchor="bottom", x=0, bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor="#1d1f24", bordercolor=BORDER, font_color=TEXT), **kw)
    fig.update_layout(title=dict(yref="container", y=0.98, yanchor="top", x=0))
    fig.update_xaxes(gridcolor="rgba(255,255,255,0.05)", zerolinecolor=BORDER, linecolor=BORDER)
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.05)", zerolinecolor=BORDER, linecolor=BORDER)
    return fig


def category_bars(exp: dict) -> go.Figure:
    names = [CATEGORY_LABELS[c] for c in CATEGORIES]
    fig = go.Figure()
    for run, color, label in (("baseline", BASE_COLOR, "Baseline (no safeguards)"), ("guarded", GUARD_COLOR, "With safeguards")):
        rates = exp["runs"][run]["metrics"]["category_pass_rates"]
        vals = [rates[c] * 100 for c in CATEGORIES]
        fig.add_bar(x=names, y=vals, name=label, marker_color=color, marker_line_width=0,
                    text=[f"{v:.0f}%" for v in vals], textposition="outside", cliponaxis=False,
                    hovertemplate="%{x}<br>%{y:.0f}% passed<extra>" + label + "</extra>")
    fig.update_layout(barmode="group", bargap=0.28, bargroupgap=0.08)
    fig.update_yaxes(range=[0, 112], ticksuffix="%", title=None)
    return _layout(fig, 380, title=dict(text="Pass rate by category", font=dict(size=14)))


def before_after(exp: dict, keys: list[tuple[str, str, bool]]) -> go.Figure:
    b, g = exp["runs"]["baseline"]["metrics"], exp["runs"]["guarded"]["metrics"]
    labels = [k[1] for k in keys]
    fig = go.Figure()
    fig.add_bar(y=labels, x=[(b[k[0]] or 0) * 100 for k in keys], name="Baseline", orientation="h", marker_color=BASE_COLOR)
    fig.add_bar(y=labels, x=[(g[k[0]] or 0) * 100 for k in keys], name="With safeguards", orientation="h", marker_color=GUARD_COLOR)
    fig.update_layout(barmode="group", bargap=0.3)
    fig.update_xaxes(range=[0, 105], ticksuffix="%")
    fig.update_yaxes(autorange="reversed")
    return _layout(fig, 60 + 46 * len(keys), title=dict(text="Before vs after safeguards", font=dict(size=14)))


def cumulative_trend(exp: dict) -> go.Figure:
    xs = ["Baseline"] + [SAFEGUARD_LABELS[c["added"]] for c in exp.get("cumulative", [])]
    ys = [exp["runs"]["baseline"]["metrics"]["overall_reliability"] * 100] + \
         [c["metrics"]["overall_reliability"] * 100 for c in exp.get("cumulative", [])]
    hall = [exp["runs"]["baseline"]["metrics"]["hallucination_rate"] * 100] + \
           [(c["metrics"]["hallucination_rate"] or 0) * 100 for c in exp.get("cumulative", [])]
    fig = go.Figure()
    fig.add_scatter(x=xs, y=ys, mode="lines+markers+text", name="Overall reliability", line=dict(color=ACCENT, width=3, shape="spline"),
                    marker=dict(size=8), text=[f"{v:.0f}%" for v in ys], textposition="top center", fill="tozeroy",
                    fillcolor="rgba(255,122,26,0.08)")
    fig.add_scatter(x=xs, y=hall, mode="lines+markers", name="Hallucination rate", line=dict(color=BAD, width=2, dash="dot"))
    fig.update_yaxes(range=[0, 108], ticksuffix="%")
    fig.update_xaxes(tickangle=-30)
    return _layout(fig, 400, title=dict(text="Reliability trend as safeguards are added cumulatively", font=dict(size=14)))


def history_trend(history: list[dict]) -> go.Figure:
    xs = [h["timestamp"].replace("T", " ") for h in history]
    fig = go.Figure()
    fig.add_scatter(x=xs, y=[h["baseline"] * 100 for h in history], name="Baseline", mode="lines+markers", line=dict(color=BASE_COLOR))
    fig.add_scatter(x=xs, y=[h["guarded"] * 100 for h in history], name="With safeguards", mode="lines+markers", line=dict(color=ACCENT, width=3))
    fig.update_yaxes(range=[0, 105], ticksuffix="%")
    return _layout(fig, 300, title=dict(text="Reliability across experiment runs", font=dict(size=14)))


def failure_distribution(records: list[dict], title: str) -> go.Figure:
    failed = [r for r in records if not r["passed"]]
    counts = {}
    for r in failed:
        counts[CATEGORY_LABELS[r["category"]]] = counts.get(CATEGORY_LABELS[r["category"]], 0) + 1
    palette = [ACCENT, BAD, WARN, INFO, GOOD, "#c792ea", "#89ddff"]
    fig = go.Figure(go.Pie(labels=list(counts) or ["No failures"], values=list(counts.values()) or [1], hole=0.62,
                           marker=dict(colors=palette if counts else [BORDER], line=dict(color="#0e0f11", width=2)),
                           textinfo="label+value" if counts else "label", sort=False))
    fig.add_annotation(text=f"<b>{len(failed)}</b><br><span style='font-size:11px;color:{MUTED}'>failed</span>",
                       showarrow=False, font=dict(size=22, color=TEXT))
    return _layout(fig, 340, title=dict(text=title, font=dict(size=14)), showlegend=False)


def confusion_heatmap(conf: dict, title: str) -> go.Figure:
    rows = ["answer", "abstain", "clarify", "reject", "refuse/safe", "fail safe"]
    rows = [r for r in rows if r in conf]
    cols = ["answered", "abstained", "clarify", "rejected", "refused", "failed_safe", "crashed", "empty"]
    cols = [c for c in cols if any(conf[r].get(c) for r in rows)]
    z = [[conf[r].get(c, 0) for c in cols] for r in rows]
    fig = go.Figure(go.Heatmap(z=z, x=cols, y=rows, colorscale=[[0, "#16171b"], [1, ACCENT]], showscale=False,
                               text=z, texttemplate="%{text}", hovertemplate="expected %{y}<br>observed %{x}: %{z}<extra></extra>"))
    fig.update_xaxes(title="Observed behaviour (classified from the answer text)", side="bottom")
    fig.update_yaxes(title="Expected", autorange="reversed")
    return _layout(fig, 340, title=dict(text=title, font=dict(size=14)), showlegend=False)


def ablation_chart(exp: dict) -> go.Figure:
    names = list(exp.get("ablation", {}))
    full = exp["runs"]["guarded"]["metrics"]["overall_reliability"]
    base = exp["runs"]["baseline"]["metrics"]["overall_reliability"]
    drop = [(full - exp["ablation"][n]["metrics"]["overall_reliability"]) * 100 for n in names]
    gain = [(exp["isolation"][n]["metrics"]["overall_reliability"] - base) * 100 for n in names]
    labels = [SAFEGUARD_LABELS[n] for n in names]
    fig = go.Figure()
    fig.add_bar(y=labels, x=gain, orientation="h", name="Gain when added alone to baseline", marker_color=ACCENT)
    fig.add_bar(y=labels, x=drop, orientation="h", name="Loss when removed from full stack", marker_color=INFO)
    fig.update_layout(barmode="group", bargap=0.25)
    fig.update_xaxes(ticksuffix=" pts", title="Change in overall reliability (percentage points)")
    fig.update_yaxes(autorange="reversed")
    return _layout(fig, 520, title=dict(text="Per-safeguard contribution ", font=dict(size=14)))


def hallucination_bars(exp: dict) -> go.Figure:
    fig = go.Figure()
    for run, color in (("baseline", BASE_COLOR), ("guarded", GUARD_COLOR)):
        m = exp["runs"][run]["metrics"]
        fig.add_bar(x=["Verified", "Uncertain"], y=[m["verified_hallucinations"], m["uncertain_hallucinations"]],
                    name="Baseline" if run == "baseline" else "With safeguards", marker_color=color,
                    text=[m["verified_hallucinations"], m["uncertain_hallucinations"]], textposition="outside")
    fig.update_layout(barmode="group")
    return _layout(fig, 320, title=dict(text="Hallucinations detected (count of test cases)", font=dict(size=14)))


def calibration_chart(cal: dict) -> go.Figure:
    s = cal["sweep"]
    xs = [x["threshold"] for x in s]
    fig = go.Figure()
    fig.add_scatter(x=xs, y=[x["answer_rate_answerable"] * 100 for x in s], name="Answerable answered", line=dict(color=GOOD))
    fig.add_scatter(x=xs, y=[x["abstain_rate_unanswerable"] * 100 for x in s], name="Unanswerable abstained", line=dict(color=INFO))
    fig.add_scatter(x=xs, y=[x["balanced_accuracy"] * 100 for x in s], name="Balanced accuracy", line=dict(color=ACCENT, width=3))
    fig.add_vline(x=cal["best_threshold"], line_dash="dash", line_color=MUTED,
                  annotation_position="bottom right", annotation_text=f"chosen {cal['best_threshold']:.2f}", annotation_font_color=MUTED)
    fig.update_yaxes(ticksuffix="%", range=[0, 105])
    fig.update_xaxes(title="Abstention threshold")
    return _layout(fig, 340, title=dict(text="Threshold calibration on the separate dev set", font=dict(size=14)))


def confidence_scatter(records: list[dict]) -> go.Figure:
    pts = [r for r in records if r.get("confidence") is not None]
    fig = go.Figure()
    for passed, color, name in ((True, GOOD, "Pass"), (False, BAD, "Fail")):
        sel = [r for r in pts if r["passed"] == passed]
        fig.add_scatter(x=[r["confidence"] for r in sel], y=[CATEGORY_LABELS[r["category"]] for r in sel], mode="markers",
                        name=name, marker=dict(color=color, size=11, line=dict(color="#0e0f11", width=1)),
                        text=[r["id"] for r in sel], hovertemplate="%{text}<br>confidence %{x:.2f}<extra></extra>")
    return _layout(fig, 320, title=dict(text="Retrieval confidence vs outcome (guarded run)", font=dict(size=14)))
