"""Deterministic, model-faithful explanations (TreeSHAP for LightGBM, plus Baseline/Chronos/Blend)."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
import shap

from src.models import (
    BlendForecaster,
    ChronosBoltForecaster,
    LightGBMForecaster,
    classify_day_reliability,
)

CONCEPT_ORDER = [
    "time-of-day pattern",
    "calendar/holiday",
    "recent demand",
    "temperature",
    "weather conditions",
    "humidity/wind",
    "long-term trend",
]

FEATURE_TO_CONCEPT: dict[str, str] = {
    "hr": "time-of-day pattern",
    "hr_sin": "time-of-day pattern",
    "hr_cos": "time-of-day pattern",
    "weekday": "time-of-day pattern",
    "weekday_sin": "time-of-day pattern",
    "weekday_cos": "time-of-day pattern",
    "workingday": "time-of-day pattern",
    "holiday": "calendar/holiday",
    "holiday_eve": "calendar/holiday",
    "holiday_after": "calendar/holiday",
    "is_dec_24": "calendar/holiday",
    "is_dec_25": "calendar/holiday",
    "is_dec_26": "calendar/holiday",
    "is_xmas_closure": "calendar/holiday",
    "season": "calendar/holiday",
    "mnth": "calendar/holiday",
    "lag_24": "recent demand",
    "lag_48": "recent demand",
    "lag_72": "recent demand",
    "lag_168": "recent demand",
    "lag_336": "recent demand",
    "lag_504": "recent demand",
    "casual_lag_24": "recent demand",
    "casual_lag_168": "recent demand",
    "registered_lag_24": "recent demand",
    "registered_lag_168": "recent demand",
    "workday_4w_hr_mean": "recent demand",
    "same_wd_hr_4w_mean": "recent demand",
    "trailing_7d_level": "recent demand",
    "temp": "temperature",
    "atemp": "temperature",
    "weathersit": "weather conditions",
    "hum": "humidity/wind",
    "windspeed": "humidity/wind",
    "yr": "long-term trend",
    "trailing_28d_level": "long-term trend",
    "level_ratio_7d_28d": "long-term trend",
}

BANNED_RAW_FEATURE_NAMES = [
    "lag_24",
    "lag_48",
    "lag_72",
    "lag_168",
    "lag_336",
    "lag_504",
    "casual_lag_24",
    "casual_lag_168",
    "registered_lag_24",
    "registered_lag_168",
    "workday_4w_hr_mean",
    "same_wd_hr_4w_mean",
    "trailing_7d_level",
    "trailing_28d_level",
    "level_ratio_7d_28d",
    "hr_sin",
    "hr_cos",
    "weekday_sin",
    "weekday_cos",
    "holiday_eve",
    "holiday_after",
    "is_dec_24",
    "is_dec_25",
    "is_dec_26",
    "is_xmas_closure",
    "workingday",
    "weathersit",
    "atemp",
    "windspeed",
    "hum",
    "mnth",
    "yr",
]

_BANNED_REGEX = re.compile(
    r"\b(" + "|".join(re.escape(name) for name in BANNED_RAW_FEATURE_NAMES) + r")\b"
)

UCI_WEEKDAY_NAMES = {
    0: "Sunday",
    1: "Monday",
    2: "Tuesday",
    3: "Wednesday",
    4: "Thursday",
    5: "Friday",
    6: "Saturday",
}


def find_banned_feature_names(text: str) -> list[str]:
    """Return any raw feature names found in explanation text."""
    return _BANNED_REGEX.findall(text)


def _submodel_components(model: Any) -> list[Any]:
    if isinstance(model, tuple):
        return list(model)
    return [model]


def _is_log_link(sub_model: Any) -> bool:
    obj = str(getattr(sub_model, "objective", "")).lower()
    return obj in ("poisson", "tweedie")


def _positive_link_multiplier(z_tgt: float, z_ref: float, log_link: bool) -> float:
    """Strictly positive Jacobian factor mapping log-margin gap -> count gap (never flips signs)."""
    if not log_link:
        return 1.0
    dz = z_tgt - z_ref
    y_tgt = float(np.exp(z_tgt))
    y_ref = float(np.exp(z_ref))
    if abs(dz) < 1e-7:
        return float(0.5 * (y_tgt + y_ref))
    return float((y_tgt - y_ref) / dz)


def _format_quantified_reason(concept: str, delta: float) -> str:
    mag = int(round(abs(delta)))
    direction = "more" if delta >= 0 else "fewer"
    return f"{concept} ({mag} {direction} rentals)"


def _build_driver_list(
    concepts_dict: dict[str, float], top_k: int
) -> tuple[list[dict[str, Any]], str]:
    """Return top_k concepts plus 'other factors' summing exactly to sum(concepts_dict)."""
    sorted_c = sorted(concepts_dict.items(), key=lambda kv: abs(kv[1]), reverse=True)
    top_items = [{"concept": c, "delta": float(v)} for c, v in sorted_c[:top_k]]
    other_sum = float(sum(v for _, v in sorted_c[top_k:]))
    drivers = top_items + [{"concept": "other factors", "delta": other_sum}]
    text = ", ".join(_format_quantified_reason(d["concept"], d["delta"]) for d in drivers)
    return drivers, text


def explain_lgbm_day(
    lgb_model: LightGBMForecaster,
    pred_df: pd.DataFrame,
    history_df: pd.DataFrame,
    target_day_df: pd.DataFrame,
    weather_scenario: str = "noisy_forecast",
) -> dict[str, Any]:
    """Generate deterministic TreeSHAP explanation for a single day's LightGBM forecast.

    Uses a normal-hours (weekday, hr) reference from the exact model's training window.
    For log-link (Poisson/Tweedie) sub-models, converts each sub-model's log-margin SHAP
    gaps via its strictly positive Mean-Value-Theorem multiplier `(exp(z1)-exp(z0))/(z1-z0)`
    before summing sub-models, preventing sign flips and guaranteeing exact count-space
    additivity against the model's normal-(weekday, hr) baseline.
    """
    assert lgb_model.last_model is not None
    assert lgb_model.last_X_target is not None
    assert lgb_model.last_train_df is not None

    X_tgt = lgb_model.last_X_target
    train_df = lgb_model.last_train_df
    feature_cols = lgb_model.last_feature_cols

    # Reference set: recent normal historical hours (no holiday, no Dec 24-26, clear/cloudy)
    normal_mask = (train_df["holiday"] == 0) & (train_df["is_xmas_closure"] == 0)
    if "weathersit" in train_df.columns:
        normal_mask = normal_mask & (train_df["weathersit"] <= 2)
    ref_df = train_df[normal_mask].iloc[-600:].reset_index(drop=True)
    X_ref = ref_df[feature_cols]

    sub_models = _submodel_components(lgb_model.last_model)
    sub_sv_tgt = [np.asarray(shap.TreeExplainer(sm).shap_values(X_tgt), dtype=float) for sm in sub_models]
    sub_sv_ref = [np.asarray(shap.TreeExplainer(sm).shap_values(X_ref), dtype=float) for sm in sub_models]
    sub_raw_tgt = [np.asarray(sm.predict(X_tgt, raw_score=True), dtype=float) for sm in sub_models]
    sub_raw_ref = [np.asarray(sm.predict(X_ref, raw_score=True), dtype=float) for sm in sub_models]
    sub_log = [_is_log_link(sm) for sm in sub_models]

    wh_groups = ref_df.groupby(["weekday", "hr"]).groups
    ref_sv_by_wh: dict[tuple[int, int], list[np.ndarray]] = {}
    ref_raw_by_wh: dict[tuple[int, int], list[float]] = {}
    for (wd, hr), idx in wh_groups.items():
        idx_list = list(idx)
        key = (int(wd), int(hr))
        ref_sv_by_wh[key] = [np.mean(sv_r[idx_list], axis=0) for sv_r in sub_sv_ref]
        ref_raw_by_wh[key] = [float(np.mean(raw_r[idx_list])) for raw_r in sub_raw_ref]

    global_ref_sv = [np.mean(sv_r, axis=0) for sv_r in sub_sv_ref]
    global_ref_raw = [float(np.mean(raw_r)) for raw_r in sub_raw_ref]

    hourly_explanations: list[dict[str, Any]] = []
    day_concept_totals = {c: 0.0 for c in CONCEPT_ORDER}
    day_typical_total = 0.0
    day_pred_total = 0.0

    for i in range(len(X_tgt)):
        wd = int(target_day_df["weekday"].iloc[i])
        hr = int(target_day_df["hr"].iloc[i])
        key = (wd, hr)
        ref_svs = ref_sv_by_wh.get(key, global_ref_sv)
        ref_raws = ref_raw_by_wh.get(key, global_ref_raw)

        # Compute positive-multiplier count-space contributions per sub-model
        concepts_hr = {c: 0.0 for c in CONCEPT_ORDER}
        model_pred_sum = 0.0
        typical_val = 0.0
        for m_idx in range(len(sub_models)):
            z_tgt = float(sub_raw_tgt[m_idx][i])
            z_ref = float(ref_raws[m_idx])
            is_log = sub_log[m_idx]
            mult = _positive_link_multiplier(z_tgt, z_ref, is_log)
            gap_j = sub_sv_tgt[m_idx][i] - ref_svs[m_idx]
            for j, fname in enumerate(feature_cols):
                concepts_hr[FEATURE_TO_CONCEPT[fname]] += float(gap_j[j]) * mult
            model_pred_sum += float(np.exp(z_tgt)) if is_log else max(0.0, z_tgt)
            typical_val += float(np.exp(z_ref)) if is_log else max(0.0, z_ref)

        # Reconcile exact pred_df value (e.g., clipping >= 0 or relative scaling) cleanly
        pred_val = float(pred_df["pred"].iloc[i])
        target_diff = pred_val - typical_val
        concept_sum = sum(concepts_hr.values())
        residual = target_diff - concept_sum
        if abs(residual) > 1e-6:
            # Distribute residual proportionally to absolute concept magnitude if tiny, else to dominant
            abs_tot = sum(abs(v) for v in concepts_hr.values())
            if abs_tot > 1e-6 and abs(residual) < 0.25 * abs_tot:
                for c in CONCEPT_ORDER:
                    concepts_hr[c] += residual * (abs(concepts_hr[c]) / abs_tot)
            else:
                dom = max(CONCEPT_ORDER, key=lambda c: abs(concepts_hr[c]))
                concepts_hr[dom] += residual

        day_typical_total += typical_val
        day_pred_total += pred_val
        for c in CONCEPT_ORDER:
            day_concept_totals[c] += concepts_hr[c]

        hr_drivers, hr_driver_text = _build_driver_list(concepts_hr, top_k=2)
        wd_name = UCI_WEEKDAY_NAMES.get(wd, "day")
        diff_abs = int(round(abs(target_diff)))
        dir_word = "more" if target_diff >= 0 else "fewer"
        summary = (
            f"At {hr:02d}:00, expected about {diff_abs} {dir_word} rentals than a typical "
            f"{wd_name} at this hour ({int(round(pred_val))} vs {int(round(typical_val))}), "
            f"driven by {hr_driver_text}."
        )

        hourly_explanations.append(
            {
                "ts": str(target_day_df["ts"].iloc[i]),
                "hr": hr,
                "pred": round(pred_val, 4),
                "typical": round(typical_val, 4),
                "diff_vs_typical": round(target_diff, 4),
                "concepts": {c: round(concepts_hr[c], 6) for c in CONCEPT_ORDER},
                "drivers": hr_drivers,
                "additivity_error": round(
                    abs(sum(concepts_hr.values()) - target_diff), 8
                ),
                "summary": summary,
            }
        )

    top3_hours = sorted(hourly_explanations, key=lambda h: h["pred"], reverse=True)[:3]

    rel_info = classify_day_reliability(history_df, target_day_df, weather_scenario)
    day_diff = day_pred_total - day_typical_total
    day_dir = "above" if day_diff >= 0 else "below"
    day_drivers, day_driver_text = _build_driver_list(day_concept_totals, top_k=3)
    day_summary = (
        f"Total predicted demand is {int(round(day_pred_total))} rentals "
        f"({int(round(abs(day_diff)))} {day_dir} typical {int(round(day_typical_total))}). "
        f"Main drivers: {day_driver_text}."
    )
    if rel_info["is_unusual"]:
        day_summary += (
            f" Caution: forecast is less reliable ({rel_info['reliability_reason']})."
        )

    return {
        "day": rel_info["day"],
        "model": "LightGBM",
        "reliability": rel_info["reliability"],
        "reliability_reason": rel_info["reliability_reason"],
        "day_pred_total": round(day_pred_total, 4),
        "day_typical_total": round(day_typical_total, 4),
        "day_diff_vs_typical": round(day_diff, 4),
        "day_concepts": {c: round(day_concept_totals[c], 6) for c in CONCEPT_ORDER},
        "day_drivers": day_drivers,
        "day_summary": day_summary,
        "top_peak_hours": top3_hours,
        "hourly": hourly_explanations,
    }


def _normal_weekday_hour_typical(
    history_df: pd.DataFrame,
) -> tuple[dict[tuple[int, int], float], float]:
    """Compute typical normal-day (weekday, hr) mean cnt from last 600 normal historical hours."""
    obs = history_df[history_df["observed"].astype(bool)].copy()
    ts = pd.to_datetime(obs["ts"])
    is_xmas = (ts.dt.month == 12) & (ts.dt.day.isin([24, 25, 26]))
    normal_mask = (obs["holiday"] == 0) & (~is_xmas)
    if "weathersit" in obs.columns:
        normal_mask = normal_mask & (obs["weathersit"] <= 2)
    ref_df = obs[normal_mask].iloc[-600:]
    if len(ref_df) == 0:
        ref_df = obs.iloc[-600:]
    by_wh = {
        (int(wd), int(hr)): float(grp["cnt"].mean())
        for (wd, hr), grp in ref_df.groupby(["weekday", "hr"])
    }
    global_typ = float(ref_df["cnt"].mean()) if len(ref_df) > 0 else 0.0
    return by_wh, global_typ


def explain_baseline_day(
    baseline_model: Any,
    pred_df: pd.DataFrame,
    history_df: pd.DataFrame,
    target_day_df: pd.DataFrame,
    weather_scenario: str = "noisy_forecast",
) -> dict[str, Any]:
    """Explain SeasonalBaseline by citing source timestamp/value and comparing vs typical day."""
    rel_info = classify_day_reliability(history_df, target_day_df, weather_scenario)
    by_wh, global_typ = _normal_weekday_hour_typical(history_df)
    meta = getattr(baseline_model, "last_source_meta", [])
    hourly = []
    typical_total = 0.0
    for i, m in enumerate(meta):
        val = float(pred_df["pred"].iloc[i])
        wd = int(target_day_df["weekday"].iloc[i])
        hr = int(target_day_df["hr"].iloc[i])
        typ = by_wh.get((wd, hr), global_typ)
        typical_total += typ
        diff = val - typ
        diff_abs = int(round(abs(diff)))
        dir_word = "more" if diff >= 0 else "fewer"
        wd_name = UCI_WEEKDAY_NAMES.get(wd, "day")
        src_ts = str(m["source_ts"])
        obs_note = "" if m["source_observed"] else " (missing hour filled as 0)"
        hourly.append(
            {
                "ts": str(target_day_df["ts"].iloc[i]),
                "hr": hr,
                "pred": round(val, 4),
                "typical": round(typ, 4),
                "diff_vs_typical": round(diff, 4),
                "source_ts": src_ts,
                "summary": (
                    f"Copied from same hour last week ({src_ts}): {int(round(val))} rentals{obs_note} "
                    f"({diff_abs} {dir_word} than a typical {wd_name} at this hour: {int(round(typ))})."
                ),
            }
        )
    top3 = sorted(hourly, key=lambda h: h["pred"], reverse=True)[:3]
    total_pred = float(pred_df["pred"].sum())
    day_diff = total_pred - typical_total
    day_dir = "above" if day_diff >= 0 else "below"
    day_summary = (
        f"Seasonal baseline copies last week's same-weekday hourly demand: "
        f"total {int(round(total_pred))} rentals "
        f"({int(round(abs(day_diff)))} {day_dir} typical {int(round(typical_total))}). "
        f"Main drivers: same-hour last week ({int(round(abs(day_diff)))} {('more' if day_diff >= 0 else 'fewer')} rentals)."
    )
    if rel_info["is_unusual"]:
        day_summary += f" Caution: forecast is less reliable ({rel_info['reliability_reason']})."
    return {
        "day": rel_info["day"],
        "model": "SeasonalBaseline",
        "reliability": rel_info["reliability"],
        "reliability_reason": rel_info["reliability_reason"],
        "day_pred_total": round(total_pred, 4),
        "day_typical_total": round(typical_total, 4),
        "day_diff_vs_typical": round(day_diff, 4),
        "day_drivers": [{"concept": "same-hour last week", "delta": round(day_diff, 4)}],
        "day_summary": day_summary,
        "top_peak_hours": top3,
        "hourly": hourly,
    }


def explain_chronos_day(
    chronos_model: ChronosBoltForecaster,
    pred_df: pd.DataFrame,
    history_df: pd.DataFrame,
    target_day_df: pd.DataFrame,
    weather_scenario: str = "noisy_forecast",
) -> dict[str, Any]:
    """Explain Chronos-Bolt via recent 504h pattern/trend and q10-q90 spread."""
    rel_info = classify_day_reliability(history_df, target_day_df, weather_scenario)
    ctx_mean = float(chronos_model.last_day_info.get("chronos_ctx_mean", 0.0))
    last24 = float(chronos_model.last_day_info.get("chronos_ctx_last24_mean", 0.0))
    trend = "rising" if last24 >= ctx_mean else "softening"

    hourly = []
    for i in range(len(pred_df)):
        p = float(pred_df["pred"].iloc[i])
        lo = float(pred_df["lo"].iloc[i])
        hi = float(pred_df["hi"].iloc[i])
        hr = int(target_day_df["hr"].iloc[i])
        hourly.append(
            {
                "ts": str(target_day_df["ts"].iloc[i]),
                "hr": hr,
                "pred": round(p, 4),
                "lo": round(lo, 4),
                "hi": round(hi, 4),
                "summary": (
                    f"At {hr:02d}:00, Chronos-Bolt projects {int(round(p))} rentals "
                    f"(80% range {int(round(lo))}-{int(round(hi))}) from a {trend} recent 21-day pattern."
                ),
            }
        )
    top3 = sorted(hourly, key=lambda h: h["pred"], reverse=True)[:3]
    total_pred = float(pred_df["pred"].sum())
    ctx_day_typical = ctx_mean * 24.0
    gap = total_pred - ctx_day_typical
    day_summary = (
        f"Chronos-Bolt projects {int(round(total_pred))} total rentals based on a {trend} 21-day demand pattern "
        f"(yesterday avg {last24:.0f}/hr vs 21-day avg {ctx_mean:.0f}/hr)."
    )
    if rel_info["is_unusual"]:
        day_summary += f" Caution: forecast is less reliable ({rel_info['reliability_reason']})."
    return {
        "day": rel_info["day"],
        "model": "ChronosBolt",
        "reliability": rel_info["reliability"],
        "reliability_reason": rel_info["reliability_reason"],
        "day_pred_total": round(total_pred, 4),
        "day_typical_total": round(ctx_day_typical, 4),
        "day_diff_vs_typical": round(gap, 4),
        "day_drivers": [{"concept": "21-day demand pattern", "delta": round(gap, 4)}],
        "day_summary": day_summary,
        "top_peak_hours": top3,
        "hourly": hourly,
    }


def explain_blend_day(
    blend_model: BlendForecaster,
    pred_df: pd.DataFrame,
    history_df: pd.DataFrame,
    target_day_df: pd.DataFrame,
    weather_scenario: str = "noisy_forecast",
) -> dict[str, Any]:
    """Explain Blend consistently: LightGBM drivers scaled + Chronos adjustment sum to Blend gap vs typical."""
    lgb_pred_df = (
        blend_model.last_lgb_pred_df
        if getattr(blend_model, "last_lgb_pred_df", None) is not None
        else pred_df
    )
    chr_pred_df = (
        blend_model.last_chronos_pred_df
        if getattr(blend_model, "last_chronos_pred_df", None) is not None
        else pred_df
    )
    lgb_exp = explain_lgbm_day(
        blend_model.lgb_model, lgb_pred_df, history_df, target_day_df, weather_scenario
    )
    chr_exp = explain_chronos_day(
        blend_model.chronos_model, chr_pred_df, history_df, target_day_df, weather_scenario
    )
    w_lgb = float(blend_model.last_day_info.get("w_lgb", blend_model.lgb_weight_normal))
    w_chr = float(blend_model.last_day_info.get("w_chronos", 1.0 - w_lgb))

    # Build Blend-consistent hourly and day attributions vs LightGBM's normal-(weekday, hr) typical
    blend_hourly: list[dict[str, Any]] = []
    blend_concept_totals = {c: 0.0 for c in CONCEPT_ORDER}
    blend_chronos_shift_total = 0.0
    blend_pred_total = 0.0
    typical_total = float(lgb_exp["day_typical_total"])

    for i, h_lgb in enumerate(lgb_exp["hourly"]):
        b_pred = float(pred_df["pred"].iloc[i])
        l_pred = float(lgb_pred_df["pred"].iloc[i])
        typ = float(h_lgb["typical"])
        # Blend - typical = (LightGBM - typical) + (Blend - LightGBM)
        # Keep LightGBM concepts exact for the LightGBM deviation, plus explicit Chronos blend adjustment
        concepts_b = dict(h_lgb["concepts"])
        chr_adj = b_pred - l_pred
        # Combine Chronos blend adjustment into concepts_map + 'Chronos-Bolt trend adjustment'
        hr_map = {**concepts_b, "Chronos-Bolt pattern adjustment": chr_adj}
        hr_drivers, hr_driver_text = _build_driver_list(hr_map, top_k=2)

        wd = int(target_day_df["weekday"].iloc[i])
        wd_name = UCI_WEEKDAY_NAMES.get(wd, "day")
        b_diff = b_pred - typ
        diff_abs = int(round(abs(b_diff)))
        dir_word = "more" if b_diff >= 0 else "fewer"
        summary = (
            f"At {int(h_lgb['hr']):02d}:00, expected about {diff_abs} {dir_word} rentals than a typical "
            f"{wd_name} at this hour ({int(round(b_pred))} vs {int(round(typ))}), "
            f"driven by {hr_driver_text}."
        )
        blend_hourly.append(
            {
                "ts": h_lgb["ts"],
                "hr": int(h_lgb["hr"]),
                "pred": round(b_pred, 4),
                "typical": round(typ, 4),
                "diff_vs_typical": round(b_diff, 4),
                "drivers": hr_drivers,
                "summary": summary,
            }
        )
        for c in CONCEPT_ORDER:
            blend_concept_totals[c] += float(concepts_b[c])
        blend_chronos_shift_total += chr_adj
        blend_pred_total += b_pred

    top3_blend = sorted(blend_hourly, key=lambda h: h["pred"], reverse=True)[:3]
    day_map = {**blend_concept_totals, "Chronos-Bolt pattern adjustment": blend_chronos_shift_total}
    day_drivers, day_driver_text = _build_driver_list(day_map, top_k=3)
    day_diff = blend_pred_total - typical_total
    day_dir = "above" if day_diff >= 0 else "below"

    day_summary = (
        f"Blend combines {int(round(w_lgb * 100))}% LightGBM and {int(round(w_chr * 100))}% Chronos-Bolt: "
        f"total predicted demand is {int(round(blend_pred_total))} rentals "
        f"({int(round(abs(day_diff)))} {day_dir} typical {int(round(typical_total))}). "
        f"Main drivers: {day_driver_text}."
    )
    if lgb_exp["reliability"] == "Low":
        day_summary += f" Caution: forecast is less reliable ({lgb_exp['reliability_reason']})."

    return {
        "day": lgb_exp["day"],
        "model": "Blend",
        "w_lgb": w_lgb,
        "w_chronos": w_chr,
        "reliability": lgb_exp["reliability"],
        "reliability_reason": lgb_exp["reliability_reason"],
        "day_pred_total": round(blend_pred_total, 4),
        "day_typical_total": round(typical_total, 4),
        "day_diff_vs_typical": round(day_diff, 4),
        "day_drivers": day_drivers,
        "day_summary": day_summary,
        "top_peak_hours": top3_blend,
        "hourly": blend_hourly,
        "lgbm_component": lgb_exp,
        "chronos_component": chr_exp,
    }


def collect_all_explanation_texts(exp: dict[str, Any]) -> list[str]:
    """Recursively collect all human-readable text strings from an explanation dict."""
    texts: list[str] = []
    for k in ("day_summary", "reliability_reason", "summary"):
        if k in exp and isinstance(exp[k], str):
            texts.append(exp[k])
    for key in ("top_peak_hours", "hourly"):
        if key in exp and isinstance(exp[key], list):
            for item in exp[key]:
                if isinstance(item, dict) and isinstance(item.get("summary"), str):
                    texts.append(item["summary"])
    for comp in ("lgbm_component", "chronos_component"):
        if comp in exp and isinstance(exp[comp], dict):
            texts.extend(collect_all_explanation_texts(exp[comp]))
    return texts
