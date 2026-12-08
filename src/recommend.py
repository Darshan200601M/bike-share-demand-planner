"""Operational bike pre-positioning recommendations from forecasts and intervals."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def generate_recommendation(
    day_forecast_df: pd.DataFrame,
    reliability_info: dict[str, Any],
    explanation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate a plain-language bike pre-positioning recommendation for a target day."""
    df = day_forecast_df.sort_values("ts").reset_index(drop=True)
    day_str = str(df["day"].iloc[0])
    reliability = reliability_info.get("reliability", "High")
    reason = reliability_info.get("reliability_reason", "")

    preds = df["pred"].to_numpy(dtype=float)
    hi = df["hi"].to_numpy(dtype=float) if "hi" in df.columns else preds
    hi = np.where(np.isnan(hi), preds, hi)

    hours = pd.to_datetime(df["ts"]).dt.hour.to_numpy(dtype=int)
    top_idx = np.argsort(preds)[-3:][::-1]
    peak_hours = [f"{int(hours[i]):02d}:00" for i in top_idx]
    busiest_hr = peak_hours[0]
    peak_val = int(round(float(preds[top_idx[0]])))

    daytime_peaks = [int(hours[i]) for i in top_idx if int(hours[i]) >= 6]
    stage_by_hr = max(5, (min(daytime_peaks) - 1) if daytime_peaks else 7)

    if reliability == "Low":
        upper_spread = float(max(0.0, hi[top_idx[0]] - float(preds[top_idx[0]])))
        buffer_bikes = int(round(0.5 * upper_spread))
        target_peak_stock = peak_val + buffer_bikes
        buffer_clause = (
            f"includes a +{buffer_bikes} bike/hr buffer (50% of upper interval spread) "
            f"because this is an unusual day"
        )
    else:
        buffer_bikes = 0
        target_peak_stock = peak_val
        buffer_clause = "typical day — no extra buffer needed"

    total_pred = int(round(float(np.sum(preds))))
    action_text = (
        f"Plan for {total_pred:,} total rentals on {day_str}, with the busiest hour at "
        f"{busiest_hr} (~{peak_val} rentals/hr; top hours {', '.join(peak_hours)}). "
        f"Pre-position bikes before {stage_by_hr:02d}:00 for a safe peak capacity of "
        f"~{target_peak_stock} bikes/hr ({buffer_clause})."
    )

    return {
        "day": day_str,
        "reliability": reliability,
        "reliability_reason": reason,
        "expected_total_rentals": total_pred,
        "busiest_hour": busiest_hr,
        "busiest_hour_rentals": peak_val,
        "peak_hours": peak_hours,
        "stage_before": f"{stage_by_hr:02d}:00",
        "target_peak_capacity": target_peak_stock,
        "buffer_bikes": buffer_bikes,
        "recommendation": action_text,
        "explanation_summary": explanation.get("day_summary", "") if explanation else "",
    }
