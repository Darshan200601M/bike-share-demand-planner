"""Next-day operational planner backend ("Plan tomorrow" mode)."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.baseline import SeasonalLastWeekModel, prepare_target_day_inputs
from src.data import EXPECTED_COLUMNS, WEATHER_SCALES
from src.explain import (
    explain_baseline_day,
    explain_blend_day,
    explain_chronos_day,
    explain_lgbm_day,
)
from src.models import (
    BlendForecaster,
    ChronosBoltForecaster,
    LightGBMForecaster,
    classify_day_reliability,
)
from src.recommend import generate_recommendation

DEFAULT_BUNDLE_PATH = Path("results/final_planner_bundle.pkl")

# Known US holidays in early Jan / Dec (default calendar rule for tomorrow mode)
KNOWN_HOLIDAY_MMDD = {"01-01", "12-25"}


def default_holiday_for_date(date_str: str) -> bool:
    """Return calendar-rule holiday default (e.g. Jan 1 New Year's Day, Dec 25 Christmas)."""
    ts = pd.Timestamp(date_str)
    return ts.strftime("%m-%d") in KNOWN_HOLIDAY_MMDD


def save_planner_bundle(
    grid_fcst: pd.DataFrame,
    atemp_params: dict[str, float],
    best_cfg: dict[str, Any],
    blend_w_normal: float,
    blend_w_unusual: float,
    conformal_rel_pad: float = 0.0,
    out_path: str | Path = DEFAULT_BUNDLE_PATH,
) -> Path:
    """Train final LightGBM on ALL history through 2012-12-31 23:00 and save bundle."""
    # Train on all data up to the end of grid_fcst (2012-12-31 23:00)
    last_ts = grid_fcst["ts"].max()
    next_day_str = (last_ts + pd.Timedelta(hours=1)).strftime("%Y-%m-%d")
    dummy_next = build_tomorrow_target_frame(
        grid_fcst,
        temp_min_c=2.0,
        temp_max_c=10.0,
        hum_pct=60.0,
        wind_kmh=12.0,
        weathersit=1,
        holiday=default_holiday_for_date(next_day_str),
        atemp_params=atemp_params,
    )

    lgb_model = LightGBMForecaster(
        objective=best_cfg["objective"],
        variant=best_cfg["variant"],
        half_life_days=best_cfg["half_life_days"],
        num_leaves=best_cfg["num_leaves"],
        max_depth=best_cfg["max_depth"],
        n_estimators=350,
        lag_set=best_cfg["lag_set"],
        history_days=best_cfg["history_days"],
        fit_quantiles=True,
        conformal_rel_pad=conformal_rel_pad,
        random_state=42,
    )
    lgb_model.fit(grid_fcst)
    # Trigger single fit on all data <= 2012-12-31 23:00 and cache last_train_df
    lgb_model.predict_day(grid_fcst, dummy_next, weather_scenario="noisy_forecast")

    # Keep only the last 60 days of history_tail (sufficient for lag_504 and 28-day rollings)
    cutoff = last_ts - pd.Timedelta(days=60)
    history_tail = grid_fcst[grid_fcst["ts"] > cutoff].copy().reset_index(drop=True)

    bundle = {
        "lgb_model": lgb_model,
        "atemp_params": atemp_params,
        "best_cfg": best_cfg,
        "blend_w_normal": float(blend_w_normal),
        "blend_w_unusual": float(blend_w_unusual),
        "history_tail": history_tail,
    }
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "wb") as f:
        pickle.dump(bundle, f)
    return out_p


def load_planner_bundle(path: str | Path = DEFAULT_BUNDLE_PATH) -> dict[str, Any]:
    with open(path, "rb") as f:
        return pickle.load(f)


def validate_and_append_uploaded_rows(
    base_history_df: pd.DataFrame,
    uploaded_df: pd.DataFrame,
) -> tuple[pd.DataFrame, str | None]:
    """Validate uploaded CSV rows (hour.csv format) and append chronologically if valid."""
    req_no_instant = [c for c in EXPECTED_COLUMNS if c != "instant"]
    missing_cols = [c for c in req_no_instant if c not in uploaded_df.columns]
    if missing_cols:
        return base_history_df, f"Missing required columns: {', '.join(missing_cols)}"

    if len(uploaded_df) == 0:
        return base_history_df, "Uploaded CSV contains 0 rows."

    up = uploaded_df.copy()
    if "instant" in up.columns:
        up = up.drop(columns=["instant"])

    try:
        up["ts"] = pd.to_datetime(up["dteday"]) + pd.to_timedelta(up["hr"], unit="h")
    except Exception as exc:
        return base_history_df, f"Invalid dteday/hr values: {exc}"

    up = up.sort_values("ts").reset_index(drop=True)
    if not up["ts"].is_unique:
        return base_history_df, "Uploaded CSV contains duplicate timestamps."

    if len(up) % 24 != 0:
        return base_history_df, "Uploaded CSV must contain complete 24-hour days."

    base_end = pd.to_datetime(base_history_df["ts"].max())
    expected_start = base_end + pd.Timedelta(hours=1)
    if up["ts"].iloc[0] != expected_start:
        return (
            base_history_df,
            f"Continuity error: uploaded data must start at {expected_start:%Y-%m-%d %H:%M} "
            f"(got {up['ts'].iloc[0]:%Y-%m-%d %H:%M}).",
        )

    if len(up) > 1 and not (up["ts"].diff().dropna() == pd.Timedelta(hours=1)).all():
        return base_history_df, "Uploaded CSV has gaps in hourly timestamps."

    up["observed"] = True
    combined = pd.concat([base_history_df, up], ignore_index=True, sort=False)
    combined = combined.sort_values("ts").reset_index(drop=True)
    return combined, None


def diurnal_temperature_curve(temp_min_c: float, temp_max_c: float) -> np.ndarray:
    """Build a smooth 24h diurnal curve: minimum near dawn (05:00), maximum mid-afternoon (15:00)."""
    t_lo = float(min(temp_min_c, temp_max_c))
    t_hi = float(max(temp_min_c, temp_max_c))
    temps = np.empty(24, dtype=float)
    for hr in range(24):
        if 5 <= hr <= 15:
            frac = 0.5 * (1.0 - np.cos(np.pi * (hr - 5) / 10.0))
        else:
            hrs_since_peak = (hr - 15) % 24  # 1..14, reaching 14 at hr=5
            frac = 0.5 * (1.0 + np.cos(np.pi * hrs_since_peak / 14.0))
        temps[hr] = t_lo + (t_hi - t_lo) * frac
    return temps


def build_tomorrow_target_frame(
    history_df: pd.DataFrame,
    temp_min_c: float,
    temp_max_c: float,
    hum_pct: float,
    wind_kmh: float,
    weathersit: int,
    holiday: bool,
    atemp_params: dict[str, float],
    target_date: str | None = None,
) -> pd.DataFrame:
    """Construct the 24-hour target DataFrame for `target_date` (or day after history_df ends)."""
    if target_date is None:
        last_ts = pd.to_datetime(history_df["ts"].max())
        target_start = last_ts + pd.Timedelta(hours=1)
        assert target_start.hour == 0, f"History must end at 23:00, got {last_ts}"
    else:
        target_start = pd.Timestamp(target_date)

    target_ts = pd.date_range(target_start, periods=24, freq="h")
    dteday = target_start.strftime("%Y-%m-%d")
    wd = int((target_start.day_of_week + 1) % 7)
    hol_int = 1 if holiday else 0
    work_int = 0 if (wd in (0, 6) or hol_int == 1) else 1

    m = target_start.month
    season = 1 if m in (1, 2, 3) else (2 if m in (4, 5, 6) else (3 if m in (7, 8, 9) else 4))

    temp_curve_c = np.clip(diurnal_temperature_curve(temp_min_c, temp_max_c), -5.0, 41.0)
    atemp_curve_c = np.clip(
        atemp_params["intercept"]
        + atemp_params["coef_temp_c"] * temp_curve_c
        + atemp_params["coef_hum_pct"] * hum_pct
        + atemp_params["coef_wind_kmh"] * wind_kmh,
        -5.0,
        50.0,
    )

    df = pd.DataFrame(
        {
            "ts": target_ts,
            "dteday": dteday,
            "season": season,
            "yr": int(target_start.year - 2011),
            "mnth": int(m),
            "hr": target_ts.hour.astype(int),
            "holiday": hol_int,
            "weekday": wd,
            "workingday": work_int,
            "temp": temp_curve_c / WEATHER_SCALES["temp"],
            "atemp": atemp_curve_c / WEATHER_SCALES["atemp"],
            "hum": float(np.clip(hum_pct, 0.0, 100.0)) / WEATHER_SCALES["hum"],
            "windspeed": float(np.clip(wind_kmh, 0.0, 67.0)) / WEATHER_SCALES["windspeed"],
            "weathersit": int(weathersit),
        }
    )
    # Strip any demand columns (never available for tomorrow)
    return prepare_target_day_inputs(df, weather_scenario="perfect_weather")


def forecast_tomorrow(
    bundle: dict[str, Any],
    temp_min_c: float,
    temp_max_c: float,
    hum_pct: float,
    wind_kmh: float,
    weathersit: int,
    holiday: bool,
    model_name: str = "Blend",
    history_override: pd.DataFrame | None = None,
    target_date: str | None = None,
) -> dict[str, Any]:
    """Run live next-day (or multi-day iterative) forecast, explanation, and recommendation."""
    history_df = history_override if history_override is not None else bundle["history_tail"]
    atemp_params = bundle["atemp_params"]
    lgb_model: LightGBMForecaster = bundle["lgb_model"]
    lgb_model._needs_refit = False

    last_actual_ts = pd.to_datetime(history_df["ts"].max())
    default_target_ts = (last_actual_ts + pd.Timedelta(hours=1)).normalize()
    if target_date is None:
        target_ts = default_target_ts
        target_date = target_ts.strftime("%Y-%m-%d")
    else:
        target_ts = pd.Timestamp(target_date).normalize()

    # Strictly exclude any rows at or after target_date 00:00
    cur_hist = history_df[history_df["ts"] < target_ts].copy().reset_index(drop=True)
    cur_last_ts = pd.to_datetime(cur_hist["ts"].max())
    first_missing_day = (cur_last_ts + pd.Timedelta(hours=1)).normalize()
    days_ahead = max(1, int((target_ts - first_missing_day).days) + 1)
    is_multiday = target_ts > first_missing_day

    # Iteratively roll forward intermediate days, feeding forecasts back only where actuals do not exist
    step_days = pd.date_range(first_missing_day, target_ts, freq="D")
    final_result: dict[str, Any] | None = None
    for d_step in step_days:
        d_str = d_step.strftime("%Y-%m-%d")
        d_hol = holiday if d_step == target_ts else default_holiday_for_date(d_str)
        res_step = _forecast_single_day(
            cur_hist=cur_hist,
            lgb_model=lgb_model,
            atemp_params=atemp_params,
            bundle=bundle,
            temp_min_c=temp_min_c,
            temp_max_c=temp_max_c,
            hum_pct=hum_pct,
            wind_kmh=wind_kmh,
            weathersit=weathersit,
            holiday=d_hol,
            model_name=model_name,
            target_date=d_str,
        )
        if d_step < target_ts:
            # Append predicted day as synthetic history for subsequent lags/Chronos context
            synth = res_step["target_day_df"].copy()
            preds = res_step["pred_df"]["pred"].to_numpy(dtype=float)
            synth["cnt"] = preds
            synth["casual"] = 0.20 * preds
            synth["registered"] = 0.80 * preds
            synth["observed"] = True
            cur_hist = pd.concat([cur_hist, synth], ignore_index=True, sort=False)
            cur_hist = cur_hist.sort_values("ts").reset_index(drop=True)
        else:
            final_result = res_step

    assert final_result is not None
    final_result["is_multiday"] = is_multiday
    final_result["days_ahead"] = days_ahead
    final_result["history_used"] = cur_hist
    return final_result


def _forecast_single_day(
    cur_hist: pd.DataFrame,
    lgb_model: LightGBMForecaster,
    atemp_params: dict[str, float],
    bundle: dict[str, Any],
    temp_min_c: float,
    temp_max_c: float,
    hum_pct: float,
    wind_kmh: float,
    weathersit: int,
    holiday: bool,
    model_name: str,
    target_date: str,
) -> dict[str, Any]:
    """Run single-day forecast on `cur_hist` strictly before `target_date`."""
    hist_strict = cur_hist[cur_hist["ts"] < pd.Timestamp(target_date)].copy()
    target_day_df = build_tomorrow_target_frame(
        hist_strict,
        temp_min_c=temp_min_c,
        temp_max_c=temp_max_c,
        hum_pct=hum_pct,
        wind_kmh=wind_kmh,
        weathersit=weathersit,
        holiday=holiday,
        atemp_params=atemp_params,
        target_date=target_date,
    )
    origin_ts = (pd.Timestamp(target_date) - pd.Timedelta(hours=1)).strftime("%Y-%m-%d %H:%M")
    rel_info = classify_day_reliability(hist_strict, target_day_df, "noisy_forecast")

    if model_name == "SeasonalBaseline":
        base_m = SeasonalLastWeekModel().fit(hist_strict)
        pred_df = base_m.predict_day(hist_strict, target_day_df, "noisy_forecast")
        exp = explain_baseline_day(base_m, pred_df, hist_strict, target_day_df, "noisy_forecast")
    elif model_name == "LightGBM":
        pred_df = lgb_model.predict_day(hist_strict, target_day_df, "noisy_forecast")
        exp = explain_lgbm_day(lgb_model, pred_df, hist_strict, target_day_df, "noisy_forecast")
    elif model_name == "ChronosBolt":
        chr_m = ChronosBoltForecaster().fit(hist_strict)
        pred_df = chr_m.predict_day(hist_strict, target_day_df, "noisy_forecast")
        exp = explain_chronos_day(chr_m, pred_df, hist_strict, target_day_df, "noisy_forecast")
    elif model_name == "Blend":
        p_lgb = lgb_model.predict_day(hist_strict, target_day_df, "noisy_forecast")
        chr_m = ChronosBoltForecaster().fit(hist_strict)
        p_chr = chr_m.predict_day(hist_strict, target_day_df, "noisy_forecast")
        w_lgb = bundle["blend_w_unusual"] if rel_info["is_unusual"] else bundle["blend_w_normal"]
        w_chr = 1.0 - w_lgb
        pred_df = p_lgb.copy()
        pred_df["pred"] = w_lgb * p_lgb["pred"].to_numpy() + w_chr * p_chr["pred"].to_numpy()
        pred_df["lo"] = w_lgb * p_lgb["lo"].to_numpy() + w_chr * p_chr["lo"].to_numpy()
        pred_df["hi"] = w_lgb * p_lgb["hi"].to_numpy() + w_chr * p_chr["hi"].to_numpy()

        proxy_bl = BlendForecaster(
            lgb_weight_normal=bundle["blend_w_normal"],
            lgb_weight_unusual=bundle["blend_w_unusual"],
        )
        proxy_bl.lgb_model = lgb_model
        proxy_bl.chronos_model = chr_m
        proxy_bl.last_lgb_pred_df = p_lgb
        proxy_bl.last_chronos_pred_df = p_chr
        proxy_bl.last_day_info = {**rel_info, "w_lgb": w_lgb, "w_chronos": w_chr}
        exp = explain_blend_day(proxy_bl, pred_df, hist_strict, target_day_df, "noisy_forecast")
    else:
        raise ValueError(f"Unknown model: {model_name}")

    pred_df["hr"] = pd.to_datetime(pred_df["ts"]).dt.hour
    rec = generate_recommendation(pred_df, rel_info, exp)
    return {
        "target_date": target_date,
        "origin_ts": origin_ts,
        "label": "Forecast, no ground truth",
        "model": model_name,
        "pred_df": pred_df,
        "target_day_df": target_day_df,
        "reliability_info": rel_info,
        "explanation": exp,
        "recommendation": rec,
    }
