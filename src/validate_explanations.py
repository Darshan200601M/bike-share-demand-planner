"""Validation of explanations: additivity, counterfactual factor flips, and regex guard."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.baseline import prepare_target_day_inputs
from src.data import WEATHER_SCALES
from src.explain import (
    collect_all_explanation_texts,
    explain_lgbm_day,
    find_banned_feature_names,
)
from src.models import LightGBMForecaster


def validate_explanations(
    grid_fcst: pd.DataFrame,
    test_days: list[str],
    best_lgb_cfg: dict[str, Any],
    atemp_params: dict[str, float],
    out_csv: str | Path = "results/explanation_checks.csv",
) -> dict[str, Any]:
    """Run additivity, counterfactual sensitivity, and regex-guard checks over all 28 test days."""
    rows: list[dict[str, Any]] = []

    for day_str in test_days:
        d_mid = pd.Timestamp(day_str)
        hist = grid_fcst[grid_fcst["ts"] < d_mid].copy()
        day_slice = grid_fcst[grid_fcst["dteday"] == day_str].copy()
        tgt = prepare_target_day_inputs(day_slice, "noisy_forecast", day_slice)

        model = LightGBMForecaster(
            objective=best_lgb_cfg["objective"],
            variant=best_lgb_cfg["variant"],
            half_life_days=best_lgb_cfg["half_life_days"],
            num_leaves=best_lgb_cfg["num_leaves"],
            max_depth=best_lgb_cfg["max_depth"],
            n_estimators=200,
            lag_set=best_lgb_cfg["lag_set"],
            history_days=best_lgb_cfg["history_days"],
            fit_quantiles=False,
            random_state=42,
        )
        model.fit(hist)
        pred_base = model.predict_day(hist, tgt, "noisy_forecast")
        exp = explain_lgbm_day(model, pred_base, hist, tgt, "noisy_forecast")

        # (a) Additivity check
        max_add_err = max(h["additivity_error"] for h in exp["hourly"])

        # (c) Regex-guard check
        texts = collect_all_explanation_texts(exp)
        violations = sum(len(find_banned_feature_names(t)) for t in texts)

        # (b) Counterfactual flips on the exact fitted model
        base_total = float(pred_base["pred"].sum())

        # Flip 1: Clear -> Rain (weathersit = 3)
        tgt_rain = tgt.copy()
        tgt_rain["weathersit"] = 3
        rain_total = float(model.predict_day(hist, tgt_rain, "noisy_forecast")["pred"].sum())
        rain_delta = rain_total - base_total
        # Expected: rain lowers demand (or <= 0 if already rainy)
        rain_dir_ok = rain_delta <= 0.0

        # Flip 2: Temperature +8C (recompute atemp)
        tgt_warm = tgt.copy()
        t_warm_c = np.clip(tgt_warm["temp"] * WEATHER_SCALES["temp"] + 8.0, -5.0, 41.0)
        h_pct = tgt_warm["hum"] * WEATHER_SCALES["hum"]
        w_kmh = tgt_warm["windspeed"] * WEATHER_SCALES["windspeed"]
        at_warm_c = np.clip(
            atemp_params["intercept"]
            + atemp_params["coef_temp_c"] * t_warm_c
            + atemp_params["coef_hum_pct"] * h_pct
            + atemp_params["coef_wind_kmh"] * w_kmh,
            -5.0,
            50.0,
        )
        tgt_warm["temp"] = t_warm_c / WEATHER_SCALES["temp"]
        tgt_warm["atemp"] = at_warm_c / WEATHER_SCALES["atemp"]
        warm_total = float(model.predict_day(hist, tgt_warm, "noisy_forecast")["pred"].sum())
        warm_delta = warm_total - base_total
        warm_dir_ok = warm_delta >= 0.0

        # Flip 3: Holiday flag (remove if holiday, else add holiday=1)
        tgt_hol = tgt.copy()
        was_holiday = int(tgt_hol["holiday"].max()) == 1
        tgt_hol["holiday"] = 0 if was_holiday else 1
        hol_total = float(model.predict_day(hist, tgt_hol, "noisy_forecast")["pred"].sum())
        hol_delta = hol_total - base_total
        hol_dir_ok = (hol_delta >= 0.0) if was_holiday else (hol_delta <= 0.0)

        rows.append(
            {
                "day": day_str,
                "reliability": exp["reliability"],
                "base_total_pred": round(base_total, 2),
                "max_additivity_error": max_add_err,
                "regex_violations": violations,
                "rain_flip_delta": round(rain_delta, 2),
                "rain_direction_ok": rain_dir_ok,
                "temp_plus8c_delta": round(warm_delta, 2),
                "temp_direction_ok": warm_dir_ok,
                "holiday_flip_delta": round(hol_delta, 2),
                "holiday_direction_ok": hol_dir_ok,
            }
        )

    df = pd.DataFrame(rows)
    os.makedirs(Path(out_csv).parent, exist_ok=True)
    df.to_csv(out_csv, index=False)

    return {
        "checks_df": df,
        "max_additivity_error": float(df["max_additivity_error"].max()),
        "total_regex_violations": int(df["regex_violations"].sum()),
        "pct_rain_direction_ok": round(100.0 * float(df["rain_direction_ok"].mean()), 1),
        "pct_temp_direction_ok": round(100.0 * float(df["temp_direction_ok"].mean()), 1),
        "pct_holiday_direction_ok": round(100.0 * float(df["holiday_direction_ok"].mean()), 1),
    }
