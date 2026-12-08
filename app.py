"""Bike-Share Demand Planner - single-screen operator dashboard (test window Dec 4-31, 2012)."""

from __future__ import annotations

import datetime
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

RESULTS = Path("results")
RUNTIME_LIMIT_S = 600.0  # Assignment 10-minute runtime limit

MODELS = ["Blend", "LightGBM", "ChronosBolt", "SeasonalBaseline"]
LABEL = {
    "Blend": "Blend (LightGBM + Chronos-Bolt)",
    "LightGBM": "LightGBM",
    "ChronosBolt": "Chronos-Bolt",
    "SeasonalBaseline": "Seasonal Naive (weekly baseline)",
}
C_ACTUAL, C_FC, C_BAND, C_BASE = "#0F172A", "#0D9488", "rgba(13,148,136,0.16)", "#EA580C"
MCOL = {"SeasonalBaseline": "#EA580C", "LightGBM": "#2563EB", "ChronosBolt": "#7C3AED", "Blend": "#0D9488"}
PEAK_COL = ["#DC2626", "#7C3AED", "#2563EB"]  # peak 1 / 2 / 3

st.set_page_config(page_title="Bike-Share Demand Planner", layout="wide", initial_sidebar_state="collapsed")
st.markdown(
    """
<style>
.block-container{
    padding-top: 11.4rem;
    padding-bottom: 1.0rem;
    max-width: 100%;
}
[data-testid="stMetricValue"]{
    font-size: 1.55rem !important;
    font-weight: 700 !important;
    line-height: 1.2 !important;
    color: #0F172A !important;
}
[data-testid="stMetricLabel"] p{
    font-size: 0.88rem !important;
    font-weight: 600 !important;
    color: #475569 !important;
}
[data-testid="stMetricDelta"]{
    font-size: 0.85rem !important;
}
[data-testid="stMetric"]{
    border-width: 1.5px !important;
    border-color: #CBD5E1 !important;
    border-radius: 10px !important;
    background-color: #FFFFFF !important;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06) !important;
    padding: 0.85rem 1.0rem !important;
}
[class*="st-key-card_"]{
    border-width: 1.5px !important;
    border-color: #CBD5E1 !important;
    border-radius: 12px !important;
    background-color: #FFFFFF !important;
    box-shadow: 0 1px 4px rgba(15, 23, 42, 0.06) !important;
    padding: 0.95rem 1.05rem !important;
}
[class*="st-key-peak_box_"]{
    border-color: #E2E8F0 !important;
    border-radius: 10px !important;
    background-color: #F8FAFC !important;
}
[class*="st-key-nav_tab_"] button{
    min-height: 2.7rem !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
}
[class*="st-key-nav_tab_"] button p{
    font-size: 1.02rem !important;
    font-weight: 700 !important;
}
h1{
    font-size: 1.95rem !important;
    font-weight: 800 !important;
    margin: 0 0 0.1rem 0 !important;
    color: #0F172A !important;
}
h4{
    font-size: 1.18rem !important;
    font-weight: 700 !important;
    margin: 0 0 0.45rem 0 !important;
    color: #0F172A !important;
}
.st-key-sticky_header{
    position: fixed;
    top: 2.85rem;
    left: 1.5rem;
    right: 1.5rem;
    z-index: 999;
    background-color: #F8FAFC;
    padding: 0.45rem 0.4rem 0.65rem 0.4rem;
    border-bottom: 2px solid #CBD5E1;
}
</style>
""",
    unsafe_allow_html=True,
)


# ---------- loaders ----------
@st.cache_data
def load_forecasts() -> pd.DataFrame:
    df = pd.read_csv(RESULTS / "forecasts.csv")
    df["hr"] = pd.to_datetime(df["ts"]).dt.hour
    return df[df["weather_scenario"] == "noisy_forecast"].copy()


@st.cache_data
def load_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS / name)


@st.cache_data
def load_json(name: str) -> Any:
    with open(RESULTS / name, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_text(name: str) -> str:
    p = RESULTS / name
    return p.read_text(encoding="utf-8") if p.exists() else ""


fc_all = load_forecasts()
comp = load_csv("model_comparison.csv")
checks = load_csv("explanation_checks.csv")
explanations = load_json("explanations.json")
recs_list = load_json("recommendations.json")
summary = load_json("summary_metrics.json")
leak_log = load_text("leakage_test.log")
test_days = sorted(fc_all["day"].unique().tolist())


# ---------- helpers ----------
def fmt_hr(hr: int) -> str:
    """Format 0..23 hour as 12-hour AM/PM string (e.g. 8:00 AM, 5:00 PM)."""
    h12 = hr % 12 or 12
    ampm = "AM" if hr < 12 else "PM"
    return f"{h12}:00 {ampm}"


def fmt_hr_short(hr: int) -> str:
    """Compact 12-hour label for chart axis ticks (e.g. 12 AM, 8 AM, 5 PM)."""
    h12 = hr % 12 or 12
    ampm = "AM" if hr < 12 else "PM"
    return f"{h12} {ampm}"


_CONCEPT_PLAIN = {
    "temperature": "temperature",
    "calendar/holiday": "day of week & holiday",
    "humidity/wind": "humidity & wind",
    "recent demand": "recent ridership",
    "time-of-day pattern": "usual hourly rush",
    "same-hour last week": "last week's demand",
    "other factors": "other minor factors",
}


def humanize_text(text: str) -> str:
    """Convert 24h timestamps and technical driver names into plain English."""
    out = re.sub(r"\s*Caution:\s*forecast is less reliable\s*\([^)]*\)\.", "", text).strip()
    out = re.sub(
        r"\b([01]?\d|2[0-3]):00(?::00)?\b",
        lambda m: fmt_hr(int(m.group(1))),
        out,
    )
    for k, v in _CONCEPT_PLAIN.items():
        out = out.replace(k, v)
    return out


def plain_day_summary(exp: dict[str, Any], pred_total: float, typical_total: float | None) -> str:
    """Build an easy-to-read summary for non-technical operators."""
    if typical_total is None:
        return humanize_text(exp["day_summary"])
    diff = pred_total - typical_total
    direction = "more than" if diff >= 0 else "fewer than"
    abs_diff = abs(int(round(diff)))
    headline = (
        f"Overall, we expect about **{pred_total:,.0f} bike rentals** today — "
        f"**{abs_diff:,} {direction} a typical day** ({typical_total:,.0f})."
    )
    drivers = exp.get("day_drivers") or []
    if not drivers:
        return headline
    top_d = sorted(drivers, key=lambda d: abs(float(d.get("delta", 0.0))), reverse=True)[:3]
    parts = []
    for d in top_d:
        name = _CONCEPT_PLAIN.get(str(d.get("concept", "")), str(d.get("concept", "other")))
        val = int(round(float(d.get("delta", 0.0))))
        if val == 0:
            continue
        parts.append(f"{name} ({val:+,})")
    if parts:
        return headline + " Main reasons: " + ", ".join(parts) + "."
    return headline


_REASON_LABELS = {
    "rain/snow weather forecast": "Rain / snow forecast",
    "recent demand unusually below 4-week norm": "Lower recent ridership",
    "recent demand unusually above 4-week norm": "Higher recent ridership",
    "Dec 24-26 holiday closure window": "Holiday period (Dec 24–26)",
    "public holiday": "Public holiday",
}


def format_reliability_factors(raw_reason: str) -> str:
    """Turn semicolon-delimited model flags into a concise, polished operator phrase."""
    clean_r = raw_reason.replace("Unusual day: ", "").strip().rstrip(".")
    clauses = [c.strip() for c in clean_r.split(";") if c.strip()]
    mapped = [_REASON_LABELS.get(c, c.capitalize()) for c in clauses]
    if "Holiday period (Dec 24–26)" in mapped and "Public holiday" in mapped:
        mapped.remove("Public holiday")
    return " · ".join(mapped) if mapped else "Atypical conditions"


def first(d: dict[str, Any], *keys: str) -> Any:
    for k in keys:
        if d.get(k) is not None:
            return d[k]
    return None


def chart(day_df, actual_df, peaks: list[dict], model: str, typical=None) -> go.Figure:
    fig = go.Figure()
    if day_df["lo"].notna().all() and day_df["hi"].notna().all():
        fig.add_trace(go.Scatter(x=day_df["hr"], y=day_df["hi"], mode="lines",
                                 line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=day_df["hr"], y=day_df["lo"], mode="lines", line=dict(width=0),
                                 fill="tonexty", fillcolor=C_BAND, name="80% range"))
    if typical is not None and len(typical) == 24:
        fig.add_trace(go.Scatter(x=list(range(24)), y=typical, mode="lines", name="Typical day",
                                 line=dict(color="#64748B", width=2, dash="dot")))
    if len(actual_df):
        fig.add_trace(go.Scatter(x=actual_df["hr"], y=actual_df["actual"], mode="lines+markers",
                                 name="Actual", line=dict(color=C_ACTUAL, width=3)))
    fig.add_trace(go.Scatter(x=day_df["hr"], y=day_df["pred"], mode="lines+markers",
                             name="Forecast", line=dict(color=MCOL[model], width=3)))
    for i, pk in enumerate(peaks[:3]):
        hr_i = int(pk["hr"])
        r = day_df[day_df["hr"] == hr_i].iloc[0]
        fig.add_trace(go.Scatter(x=[r["hr"]], y=[r["pred"]], mode="markers+text",
                                 name=f"Peak {i + 1} · {fmt_hr(hr_i)}",
                                 text=[f"#{i + 1}"], textposition="top center",
                                 textfont=dict(color="#0F172A", size=12, weight="bold"),
                                 marker=dict(color=PEAK_COL[i], size=15, symbol="diamond",
                                             line=dict(color="#FFFFFF", width=2))))
    tick_vals = list(range(0, 24, 3))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis_title="Time of day",
        yaxis_title="Rentals / hour",
        xaxis=dict(
            tickmode="array",
            tickvals=tick_vals,
            ticktext=[fmt_hr_short(h) for h in tick_vals],
            range=[-0.5, 23.5],
            tickfont=dict(size=13, color="#334155"),
            gridcolor="rgba(148, 163, 184, 0.25)",
        ),
        yaxis=dict(tickfont=dict(size=13, color="#334155"), gridcolor="rgba(148, 163, 184, 0.25)"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(size=13, color="#0F172A")),
        height=355,
        margin=dict(l=48, r=14, t=34, b=40),
        font=dict(size=14, color="#0F172A"),
    )
    return fig


def peak_range_chart(day_df, peaks) -> go.Figure:
    """Always-available 'why' visual: each peak's forecast with its q10-q90 range."""
    fig = go.Figure()
    for i, pk in enumerate(peaks[:3]):
        hr_i = int(pk["hr"])
        r = day_df[day_df["hr"] == hr_i].iloc[0]
        pred = float(r["pred"])
        lo = float(r["lo"]) if pd.notna(r["lo"]) else pred
        hi = float(r["hi"]) if pd.notna(r["hi"]) else pred
        typical = first(pk, "typical", "comparable_typical")
        lbl = fmt_hr(hr_i)
        fig.add_trace(go.Bar(x=[lbl], y=[pred], name=f"Peak {i + 1} forecast",
                             marker_color=PEAK_COL[i], text=[f"{pred:,.0f}"], textposition="inside",
                             textfont=dict(size=13, color="#FFFFFF"),
                             error_y=dict(type="data", symmetric=False, array=[hi - pred],
                                          arrayminus=[pred - lo], color="#334155")))
        if typical is not None:
            fig.add_trace(go.Bar(x=[lbl], y=[typical], name=f"Peak {i + 1} typical",
                                 marker_color=PEAK_COL[i], opacity=0.35, text=[f"{typical:,.0f}"],
                                 textposition="inside", textfont=dict(size=13, color="#0F172A")))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        barmode="group",
        height=215,
        margin=dict(l=12, r=12, t=12, b=30),
        showlegend=False,
        yaxis=dict(title="Rentals / hr", gridcolor="rgba(148, 163, 184, 0.25)"),
        font=dict(size=13, color="#0F172A"),
    )
    return fig


def peak_block(day_df, pk) -> str:
    hr = int(pk["hr"])
    row = day_df[day_df["hr"] == hr].iloc[0]
    pred = int(round(float(row["pred"])))
    parts = [f"**{fmt_hr(hr)} · {pred:,}**"]
    if pd.notna(row["lo"]) and pd.notna(row["hi"]):
        parts[0] += f" (range {int(round(row['lo']))}–{int(round(row['hi']))})"
    typical = first(pk, "typical", "comparable_typical")
    if typical is not None:
        parts.append(f"typical {int(round(typical)):,} ({pred - int(round(typical)):+,})")
    if bool(row.get("observed", False)) and pd.notna(row["actual"]):
        parts.append(f"actual {int(round(row['actual'])):,}")
    return " · ".join(parts) + f"  \n{humanize_text(pk['summary'])}"


def driver_chart(drivers) -> go.Figure:
    labels = [
        _CONCEPT_PLAIN.get(
            str(first(d, "concept", "label", "concept_label", "name") or "other"),
            str(first(d, "concept", "label", "concept_label", "name") or "other"),
        )
        for d in drivers
    ]
    deltas = [float(first(d, "delta", "rentals_delta", "value") or 0.0) for d in drivers]
    order = np.argsort(deltas)
    ordered_x = [deltas[i] for i in order]
    ordered_y = [labels[i] for i in order]
    max_abs = max([abs(v) for v in ordered_x] + [1.0])
    fig = go.Figure(go.Bar(
        x=ordered_x,
        y=ordered_y,
        orientation="h",
        marker_color=["#16A34A" if v >= 0 else "#DC2626" for v in ordered_x],
        text=[f"{v:+,.0f}" for v in ordered_x],
        textposition="outside",
        textfont=dict(size=13, color="#0F172A"),
        cliponaxis=False,
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=max(195, 52 + 38 * len(drivers)),
        margin=dict(l=12, r=50, t=8, b=32),
        xaxis=dict(
            title="Rentals vs typical day",
            range=[-max_abs * 1.30, max_abs * 1.30],
            automargin=True,
            tickfont=dict(size=13, color="#334155"),
            gridcolor="rgba(148, 163, 184, 0.25)",
            zerolinecolor="#94A3B8",
        ),
        yaxis=dict(automargin=True, tickfont=dict(size=13, color="#0F172A")),
        font=dict(size=13, color="#0F172A"),
    )
    return fig


def rebalancing_table(day_df, peaks, unusual: bool) -> pd.DataFrame:
    rows = []
    for pk in peaks[:3]:
        hr_i = int(pk["hr"])
        r = day_df[day_df["hr"] == hr_i].iloc[0]
        pred = float(r["pred"])
        hi = float(r["hi"]) if pd.notna(r["hi"]) else pred * 1.10
        ready = hi * (1.15 if unusual else 1.0)
        rows.append({"Peak hour": fmt_hr(hr_i), "Forecast": int(round(pred)),
                     "Bikes to have ready": int(round(ready)), "Buffer": int(round(ready - pred))})
    return pd.DataFrame(rows)


# ---------- top bar: title + controls + big tab buttons (fixed on scroll) ----------
TAB_OPTIONS = [
    ("Forecast", ":material/show_chart:"),
    ("Model comparison", ":material/bar_chart:"),
    ("Validation & audit", ":material/verified_user:"),
]
if "active_tab" not in st.session_state:
    st.session_state["active_tab"] = "Forecast"


def _set_tab(tab_name: str) -> None:
    st.session_state["active_tab"] = tab_name


with st.container(key="sticky_header"):
    top_title, top_date, top_model = st.columns([2.3, 0.95, 1.35], vertical_alignment="bottom", gap="small")
    with top_title:
        st.title("Bike-Share Demand Planner", anchor=False)
        st.caption("Forecast issued at 11:00 PM the day before · Test window: Dec 4–31, 2012")
    with top_date:
        sel_date = st.date_input(
            "Forecast date",
            value=datetime.date(2012, 12, 11),
            min_value=datetime.date.fromisoformat(test_days[0]),
            max_value=datetime.date.fromisoformat(test_days[-1]),
            key="selected_day_input",
        )
    with top_model:
        sel_model = st.selectbox("Model", MODELS, format_func=LABEL.get, key="selected_model")

    day = sel_date.strftime("%Y-%m-%d")
    day_df = fc_all[(fc_all["day"] == day) & (fc_all["model"] == sel_model)].sort_values("hr")
    actual_df = day_df[day_df["observed"].astype(bool)]
    exp = explanations[day][sel_model]
    peaks = exp["top_peak_hours"][:3]
    peak_hrs = {int(p["hr"]) for p in peaks}
    is_unusual = bool(day_df["is_unusual"].iloc[0])
    reason = str(day_df["reliability_reason"].iloc[0]).replace("Unusual day: ", "")

    hdr_rel, hdr_tabs = st.columns([1.25, 1.75], vertical_alignment="center", gap="medium")
    with hdr_rel:
        if is_unusual:
            factors = format_reliability_factors(reason)
            st.markdown(f":orange-badge[:material/warning: **Low confidence**] &nbsp; {factors}")
        else:
            st.markdown(":green-badge[:material/check_circle: **Normal confidence**] &nbsp; Typical weather & recent demand")
    with hdr_tabs:
        nav_cols = st.columns(3, gap="small")
        for col_btn, (t_name, t_icon) in zip(nav_cols, TAB_OPTIONS):
            is_active = st.session_state["active_tab"] == t_name
            with col_btn:
                st.button(
                    t_name,
                    key=f"nav_tab_{t_name.lower().replace(' ', '_').replace('&', 'and')}",
                    icon=t_icon,
                    type="primary" if is_active else "secondary",
                    width="stretch",
                    on_click=_set_tab,
                    args=(t_name,),
                )

active_tab = st.session_state["active_tab"]

noisy = comp[comp["weather_scenario"] == "noisy_forecast"]
all_noisy = noisy[noisy["day_group"] == "All"]
m_row = all_noisy[all_noisy["model"] == sel_model].iloc[0]
b_row = all_noisy[all_noisy["model"] == "SeasonalBaseline"].iloc[0]
day_mae = float(np.mean(np.abs(actual_df["pred"] - actual_df["actual"])))
gain = float(b_row["mae"] - m_row["mae"])
gain_pct = gain / float(b_row["mae"]) * 100
pred_total = float(day_df["pred"].sum())
top = day_df.loc[day_df["pred"].idxmax()]
typical_total = first(exp, "day_typical_total", "typical_day_total", "comparable_day_total")
typical_24h = first(exp, "typical_hourly_24h") or (
    [float(h["typical"]) for h in exp["hourly"]]
    if exp.get("hourly") and all("typical" in h for h in exp["hourly"])
    else None
)

# =============== TAB 1: FORECAST ===============
if active_tab == "Forecast":
    k = st.columns(6)
    k[0].metric("Forecast total", f"{pred_total:,.0f}",
                f"{pred_total - typical_total:+,.0f} vs typical" if typical_total else None,
                delta_color="off", delta_arrow="off", border=True, height="stretch")
    k[1].metric("Busiest hour", fmt_hr(int(top["hr"])), f"{top['pred']:,.0f} rentals/hr",
                delta_color="off", delta_arrow="off", border=True, height="stretch")
    k[2].metric("This day: avg error", f"{day_mae:.1f}", "bikes off per hour (MAE)",
                delta_color="off", delta_arrow="off", border=True, height="stretch",
                help="MAE: on average the forecast is this many bikes away from the real count, per hour, for the selected day only.")
    k[3].metric("Model avg error (MAE)", f"{m_row['mae']:.1f}", "28 test days, ~670 hours",
                delta_color="off", delta_arrow="off", border=True, height="stretch",
                help="Average bikes-per-hour miss over all test hours, Dec 4-31. Lower is better; it cannot be negative.")
    k[4].metric("Big-miss error (RMSE)", f"{m_row['rmse']:.1f}", "penalises large misses",
                delta_color="off", delta_arrow="off", border=True, height="stretch",
                help="Like MAE, but squares each miss first, so a few big misses raise it more.")
    if sel_model == "SeasonalBaseline":
        k[5].metric("Benchmark", "Weekly baseline", "reference model",
                    delta_color="off", delta_arrow="off", border=True, height="stretch")
    else:
        word = "lower" if gain >= 0 else "higher"
        k[5].metric("Error vs baseline", f"{abs(gain_pct):.0f}% {word}",
                    f"{abs(gain):.1f} bikes/hr {'better' if gain >= 0 else 'worse'}",
                    delta_color="off", delta_arrow="off", border=True, height="stretch",
                    help="Compared with repeating last week's same hour (Seasonal Naive).")

    row1_left, row1_right = st.columns([1.7, 1.0], gap="medium")
    with row1_left:
        with st.container(border=True, height="stretch", key="card_hourly_chart"):
            st.plotly_chart(
                chart(day_df, actual_df, peaks, sel_model, typical_24h),
                width="stretch",
                alt=f"24-hour forecast vs actual demand on {day} for {sel_model}",
            )

    with row1_right:
        with st.container(border=True, height="stretch", key="card_whatif"):
            st.markdown("#### What-if")
            factor = st.segmented_control("Change", ["Rain", "Temp +8°C", "Holiday"],
                                          default="Rain", required=True, label_visibility="collapsed")
            chk = checks[checks["day"] == day].iloc[0]
            spec = {
                "Rain": ("rain_flip_delta", "rain_direction_ok", "Rain should lower demand."),
                "Temp +8°C": ("temp_plus8c_delta", "temp_direction_ok", "Warmer weather should raise demand."),
                "Holiday": ("holiday_flip_delta", "holiday_direction_ok", "A holiday moves demand away from commute peaks."),
            }
            delta_col, ok_col, claim = spec[factor]
            lgb_delta = float(chk[delta_col])
            delta = lgb_delta if sel_model == "LightGBM" else (float(exp["w_lgb"]) * lgb_delta if sel_model == "Blend" else 0.0)
            after = max(0.0, pred_total + delta)
            wi_max = max(pred_total, after, 1.0) * 1.18
            fig_wi = go.Figure(go.Bar(
                x=["Before", "After"], y=[pred_total, after],
                marker_color=["#64748B", "#16A34A" if delta >= 0 else "#DC2626"],
                text=[f"{pred_total:,.0f}", f"{after:,.0f}"],
                textposition="inside",
                textfont=dict(size=15, color="#FFFFFF"),
            ))
            fig_wi.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=190,
                margin=dict(l=12, r=12, t=10, b=24),
                yaxis=dict(title="Daily rentals", range=[0, wi_max], tickfont=dict(size=13, color="#334155"),
                           gridcolor="rgba(148, 163, 184, 0.25)"),
                xaxis=dict(tickfont=dict(size=14, color="#0F172A")),
                font=dict(size=13, color="#0F172A"),
            )
            st.plotly_chart(fig_wi, width="stretch", alt=f"What-if {factor} daily rental impact for {sel_model}")
            w1, w2 = st.columns(2, gap="small")
            w1.metric("Change", f"{delta:+,.0f}" if delta else "none", border=True, height="stretch")
            w2.metric("Explanation agrees", ("Yes ✓" if bool(chk[ok_col]) else "No ✗") if delta else "n/a", border=True, height="stretch")
            st.caption(claim + ("" if delta else " This model uses past demand only."))

    row2_left, row2_right = st.columns([1.7, 1.0], gap="medium")
    with row2_left:
        with st.container(border=True, height="stretch", key="card_why"):
            st.markdown("#### Why this forecast")
            if typical_total is not None:
                st.caption(f"Predicted {pred_total:,.0f} · typical comparable day {typical_total:,.0f} · gap {pred_total - typical_total:+,.0f}")
            exp_left, exp_right = st.columns([1.0, 1.2], gap="medium")
            with exp_left:
                drivers = first(exp, "day_drivers")
                if drivers:
                    st.plotly_chart(
                        driver_chart(drivers),
                        width="stretch",
                        alt=f"Forecast drivers vs typical day on {day} for {sel_model}",
                    )
                else:
                    st.plotly_chart(
                        peak_range_chart(day_df, peaks),
                        width="stretch",
                        alt=f"Peak-hour forecast and q10-q90 range on {day}",
                    )
                    st.caption("Bars: peak-hour forecast. Whiskers: 80% range.")
                st.info(plain_day_summary(exp, pred_total, typical_total), icon=":material/insights:")
            with exp_right:
                st.markdown("**Peak hours**")
                for i, pk in enumerate(peaks):
                    with st.container(border=True, key=f"peak_box_{i}"):
                        st.markdown(f":violet-badge[Peak {i + 1}]  " + peak_block(day_df, pk))

    with row2_right:
        with st.container(border=True, height="stretch", key="card_rebal"):
            h1, h2 = st.columns([2.2, 1.1], vertical_alignment="center")
            h1.markdown("#### Rebalancing plan")
            plan = rebalancing_table(day_df, peaks, is_unusual)
            h2.download_button("Download CSV", plan.to_csv(index=False).encode("utf-8"),
                               icon=":material/download:",
                               file_name=f"rebalancing_plan_{day}_{sel_model}.csv", mime="text/csv",
                               width="stretch")
            st.dataframe(
                plan,
                hide_index=True,
                width="stretch",
                alt=f"Peak-hour bike rebalancing targets and buffers for {day} ({sel_model})",
            )
            st.caption("Bikes to have ready = upper 80% forecast" + (" + 15% buffer (low-reliability day)." if is_unusual else "."))
            rec_match = [r for r in recs_list if r["day"] == day and r.get("model") == sel_model]
            if rec_match:
                rec_obj = rec_match[0]
                stage_lbl = humanize_text(str(rec_obj.get("stage_before", "07:00")))
                total_buf = int(plan["Buffer"].sum())
                rb1, rb2 = st.columns(2, gap="small")
                rb1.metric("Stage bikes by", stage_lbl, border=True, height="stretch")
                rb2.metric("Peak buffer total", f"+{total_buf:,} bikes", border=True, height="stretch")
                st.info(
                    humanize_text(rec_obj["recommendation"]),
                    title="Action plan",
                    icon=":material/local_shipping:",
                )

# =============== TAB 2: MODEL COMPARISON ===============
elif active_tab == "Model comparison":
    st.caption("Same observed test hours for every model: Dec 4–31, 2012 (about 670 hours). Selected model is outlined.")
    order = ["SeasonalBaseline", "LightGBM", "ChronosBolt", "Blend"]
    rows = []
    for m in order:
        g = noisy[noisy["model"] == m].set_index("day_group")
        cov_val = g.loc["All", "coverage_80"]
        rows.append({"key": m, "Model": LABEL[m], "MAE": g.loc["All", "mae"], "RMSE": g.loc["All", "rmse"],
                     "80% cov": f"{cov_val*100:.1f}%" if pd.notna(cov_val) else "n/a",
                     "MAE normal": g.loc["Normal", "mae"], "MAE unusual": g.loc["Unusual", "mae"],
                     "RMSE normal": g.loc["Normal", "rmse"], "RMSE unusual": g.loc["Unusual", "rmse"],
                     "Time (s)": g.loc["All", "runtime_sec"]})
    cdf = pd.DataFrame(rows)
    best_row = cdf.loc[cdf["MAE"].idxmin()]
    best_name = best_row["Model"]
    lgb_mae = float(cdf.loc[cdf["key"] == "LightGBM", "MAE"].iloc[0])
    obs_fc = fc_all[fc_all["observed"].astype(bool)].copy()
    obs_fc["ae"] = (obs_fc["pred"] - obs_fc["actual"]).abs()
    piv = obs_fc.groupby(["day", "model"])["ae"].mean().unstack()
    wins = int((piv["Blend"] < piv["LightGBM"]).sum())
    st.success(
        f"**Best model: {best_name}** — Lowest overall error (**{best_row['MAE']:.1f} MAE**, "
        f"**{best_row['RMSE']:.1f} RMSE**, vs {lgb_mae:.1f} MAE for LightGBM), highest 80% range coverage "
        f"(**{best_row['80% cov']}**), wins on **{wins} of {len(piv)}** test days, and stays fast "
        f"(**{best_row['Time (s)']:.1f}s** total) by combining LightGBM's weather awareness with Chronos-Bolt's demand trend.",
        title="Best overall model",
        icon=":material/stars:",
    )
    names = [LABEL[m].split(" (")[0] for m in order]
    outline = [3 if m == sel_model else 0 for m in order]
    cols = [MCOL[m] for m in order]

    def bar(metric: str, title: str, unit: str = "") -> go.Figure:
        f = go.Figure(go.Bar(x=names, y=cdf[metric], marker_color=cols,
                             marker_line_width=outline, marker_line_color="#0F172A",
                             text=[f"{v:.1f}{unit}" for v in cdf[metric]], textposition="outside",
                             textfont=dict(size=13, color="#0F172A")))
        f.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            title=dict(text=title, font=dict(size=15, color="#0F172A")),
            height=320,
            margin=dict(l=14, r=14, t=48, b=34),
            showlegend=False,
            font=dict(size=14, color="#0F172A"),
            yaxis=dict(range=[0, float(cdf[metric].max()) * 1.22], tickfont=dict(size=13, color="#334155"),
                       gridcolor="rgba(148, 163, 184, 0.25)"),
            xaxis=dict(tickfont=dict(size=13, color="#0F172A")),
        )
        return f

    g1, g2, g3 = st.columns(3, gap="medium")
    with g1:
        with st.container(border=True, height="stretch", key="card_cmp_mae"):
            st.plotly_chart(bar("MAE", "MAE (avg bikes off per hour)"), width="stretch", alt="Model MAE comparison bar chart")
    with g2:
        with st.container(border=True, height="stretch", key="card_cmp_rmse"):
            st.plotly_chart(bar("RMSE", "RMSE (penalises big misses)"), width="stretch", alt="Model RMSE comparison bar chart")
    with g3:
        with st.container(border=True, height="stretch", key="card_cmp_time"):
            st.plotly_chart(bar("Time (s)", "Runtime (seconds)", "s"), width="stretch", alt="Model runtime comparison bar chart")

    r1, r2 = st.columns([1.15, 1.05], gap="medium")
    with r1:
        with st.container(border=True, height="stretch", key="card_cmp_reg"):
            f_reg = go.Figure()
            f_reg.add_trace(go.Bar(name="Normal days", x=names, y=cdf["MAE normal"], marker_color="#16A34A",
                                   text=[f"{v:.1f}" for v in cdf["MAE normal"]], textposition="outside",
                                   textfont=dict(size=13, color="#0F172A")))
            f_reg.add_trace(go.Bar(name="Unusual days", x=names, y=cdf["MAE unusual"], marker_color="#DC2626",
                                   text=[f"{v:.1f}" for v in cdf["MAE unusual"]], textposition="outside",
                                   textfont=dict(size=13, color="#0F172A")))
            f_reg.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                title=dict(text="MAE: normal vs unusual days", font=dict(size=15, color="#0F172A")),
                barmode="group",
                height=330,
                margin=dict(l=14, r=14, t=52, b=34),
                font=dict(size=14, color="#0F172A"),
                legend=dict(orientation="h", y=1.12, x=0, font=dict(size=13, color="#0F172A")),
                yaxis=dict(range=[0, float(cdf["MAE unusual"].max()) * 1.25], tickfont=dict(size=13, color="#334155"),
                           gridcolor="rgba(148, 163, 184, 0.25)"),
                xaxis=dict(tickfont=dict(size=13, color="#0F172A")),
            )
            st.plotly_chart(f_reg, width="stretch", alt="MAE breakdown for normal vs unusual days")
    with r2:
        with st.container(border=True, height="stretch", key="card_cmp_table"):
            st.markdown("#### Full numbers")
            show = cdf.drop(columns=["key"]).round(1)
            st.dataframe(
                show,
                hide_index=True,
                width="stretch",
                alt="Comparison of model MAE, RMSE, 80% coverage, normal vs unusual accuracy, and runtime",
            )

# =============== TAB 3: VALIDATION & AUDIT ===============
else:
    passed = re.search(r"(\d+)\s+passed", leak_log)
    failed = re.search(r"(\d+)\s+failed", leak_log)
    leak_ok = bool(passed) and not (failed and int(failed.group(1)) > 0)
    rain_pct = 100.0 * float(checks["rain_direction_ok"].mean())
    temp_pct = 100.0 * float(checks["temp_direction_ok"].mean())
    hol_pct = 100.0 * float(checks["holiday_direction_ok"].mean())
    dir_pct = float(np.mean([rain_pct, temp_pct, hol_pct]))
    add_err = max(float(summary["raw_shap_max_err_casual"]), float(summary["raw_shap_max_err_registered"]))
    blend_rt = float(all_noisy[all_noisy["model"] == "Blend"]["runtime_sec"].iloc[0])
    leaks = int(checks["regex_violations"].sum())

    v = st.columns(4)
    v[0].metric("Leakage test", "PASS" if leak_ok else "FAIL", "future rows corrupted, features unchanged",
                delta_color="off", delta_arrow="off", border=True, height="stretch")
    v[1].metric("Explanation faithfulness", f"{dir_pct:.0f}% agree", f"additivity error {add_err:.0e}",
                delta_color="off", delta_arrow="off", border=True, height="stretch")
    v[2].metric("Runtime", f"{blend_rt:.0f}s", f"limit {RUNTIME_LIMIT_S:.0f}s",
                delta_color="off", delta_arrow="off", border=True, height="stretch")
    v[3].metric("Plain-language check", "PASS" if leaks == 0 else "FAIL", f"{leaks} raw column names",
                delta_color="off", delta_arrow="off", border=True, height="stretch")

    a, b = st.columns([1.2, 1], gap="medium")
    with a:
        with st.container(border=True, height="stretch", key="card_val_chart"):
            f_faith = go.Figure(go.Bar(
                x=["Rain", "Temperature +8°C", "Holiday flip"], y=[rain_pct, temp_pct, hol_pct],
                marker_color=["#2563EB", "#D97706", "#7C3AED"],
                text=[f"{x:.0f}%" for x in (rain_pct, temp_pct, hol_pct)], textposition="outside",
                textfont=dict(size=14, color="#0F172A")))
            f_faith.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                title=dict(text="What-if direction agreement (explanation vs model, 28 days)", font=dict(size=15, color="#0F172A")),
                height=330,
                margin=dict(l=14, r=14, t=48, b=34),
                yaxis=dict(range=[0, 118], title="% of days", tickfont=dict(size=13, color="#334155"),
                           gridcolor="rgba(148, 163, 184, 0.25)"),
                xaxis=dict(tickfont=dict(size=13, color="#0F172A")),
                font=dict(size=14, color="#0F172A"),
            )
            st.plotly_chart(f_faith, width="stretch", alt="Counterfactual direction agreement across 28 days")
    with b:
        with st.container(border=True, height="stretch", key="card_val_limits"):
            st.markdown("#### Limitations")
            st.markdown(
                "- Explanations describe what the model uses, not true causes.\n"
                "- Some hours are missing from the source data.\n"
                "- Results come from one 28-day test window.\n"
                "- No real weather forecast feed; day-ahead weather is simulated."
            )
            with st.expander("Raw leakage log"):
                st.code(leak_log, language="text")