"""Origin-safe feature engineering (forecast origin D-1 23:00, no lag < 24h)."""

from __future__ import annotations

import numpy as np
import pandas as pd

CORE_LAGS = [24, 48, 168, 336]
EXTENDED_LAGS = [24, 48, 72, 168, 336, 504]

# Minimum lag in hours for every demand-derived feature (used by leakage tests)
DEMAND_FEATURE_MIN_LAG_HOURS: dict[str, int] = {
    "lag_24": 24,
    "lag_48": 48,
    "lag_72": 72,
    "lag_168": 168,
    "lag_336": 336,
    "lag_504": 504,
    "casual_lag_24": 24,
    "casual_lag_168": 168,
    "registered_lag_24": 24,
    "registered_lag_168": 168,
    "workday_4w_hr_mean": 24,
    "same_wd_hr_4w_mean": 168,
    "trailing_7d_level": 24,
    "trailing_28d_level": 24,
    "level_ratio_7d_28d": 24,
}

WEATHER_FEATURES = ["temp", "atemp", "hum", "windspeed", "weathersit"]


def _add_calendar_and_closure_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add cyclical time, holiday eve/after, and advance-known Dec 24-26 closure flags."""
    out = df.copy()
    ts = pd.to_datetime(out["ts"])
    hr = out["hr"].astype(float)
    wd = out["weekday"].astype(float)

    out["hr_sin"] = np.sin(2.0 * np.pi * hr / 24.0)
    out["hr_cos"] = np.cos(2.0 * np.pi * hr / 24.0)
    out["weekday_sin"] = np.sin(2.0 * np.pi * wd / 7.0)
    out["weekday_cos"] = np.cos(2.0 * np.pi * wd / 7.0)

    # Day-level holiday calendar (US holidays known in advance)
    day_hol = out.groupby("dteday")["holiday"].max().sort_index()
    hol_eve_map = day_hol.shift(-1).fillna(0).astype(int).to_dict()
    hol_after_map = day_hol.shift(1).fillna(0).astype(int).to_dict()
    out["holiday_eve"] = out["dteday"].map(hol_eve_map).fillna(0).astype(int)
    out["holiday_after"] = out["dteday"].map(hol_after_map).fillna(0).astype(int)

    dom = ts.dt.day
    mnth = out["mnth"]
    out["is_dec_24"] = ((mnth == 12) & (dom == 24)).astype(int)
    out["is_dec_25"] = ((mnth == 12) & (dom == 25)).astype(int)
    out["is_dec_26"] = ((mnth == 12) & (dom == 26)).astype(int)
    out["is_xmas_closure"] = (
        (out["is_dec_24"] == 1) | (out["is_dec_25"] == 1) | (out["is_dec_26"] == 1)
    ).astype(int)
    return out


def build_feature_frame(
    history_df: pd.DataFrame,
    target_day_df: pd.DataFrame,
    weather_scenario: str = "noisy_forecast",
    lag_set: list[int] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Build leakage-safe feature matrices for training (history_df) and prediction (target_day_df).

    All demand-derived features use only observed values strictly >= 24h before each row
    (and for target_day_df, strictly <= D-1 23:00). Unobserved lag targets produce NaN.
    Returns (train_features_df, target_features_df, feature_col_names).
    """
    lags = list(lag_set) if lag_set is not None else list(CORE_LAGS)
    for lag in lags:
        assert lag >= 24, f"Leakage violation: lag {lag} < 24h"

    hist = history_df.copy()
    hist["_is_target"] = False

    tgt = target_day_df.copy()
    tgt["_is_target"] = True
    # Ensure target demand columns are NaN so they can never leak into any calculation
    for col in ("cnt", "casual", "registered"):
        tgt[col] = np.nan
    tgt["observed"] = False

    combined = pd.concat([hist, tgt], ignore_index=True, sort=False)
    combined = combined.sort_values("ts").reset_index(drop=True)

    # Mask unobserved demand to NaN so lags hitting missing hours yield NaN (Change 1)
    cnt_obs = combined["cnt"].where(combined["observed"].astype(bool), np.nan)
    cas_obs = combined["casual"].where(combined["observed"].astype(bool), np.nan)
    reg_obs = combined["registered"].where(combined["observed"].astype(bool), np.nan)
    combined["_cnt_obs"] = cnt_obs

    demand_cols: list[str] = []
    for lag in lags:
        col_name = f"lag_{lag}"
        combined[col_name] = cnt_obs.shift(lag)
        demand_cols.append(col_name)

    # Casual / registered historical lags (>= 24h)
    combined["casual_lag_24"] = cas_obs.shift(24)
    combined["casual_lag_168"] = cas_obs.shift(168)
    combined["registered_lag_24"] = reg_obs.shift(24)
    combined["registered_lag_168"] = reg_obs.shift(168)
    demand_cols.extend(
        ["casual_lag_24", "casual_lag_168", "registered_lag_24", "registered_lag_168"]
    )

    # Workday-matched 4-week same-hour mean (shift>=1 within (hr, workingday) => lag >= 24h)
    s_wd = combined.groupby(["hr", "workingday"])["_cnt_obs"].shift(1)
    combined["_s_wd"] = s_wd
    combined["workday_4w_hr_mean"] = (
        combined.groupby(["hr", "workingday"])["_s_wd"]
        .rolling(20, min_periods=1)
        .mean()
        .reset_index(level=[0, 1], drop=True)
    )
    demand_cols.append("workday_4w_hr_mean")

    # Trailing same-weekday-same-hour 4-week mean (shift>=1 within (weekday, hr) => lag >= 168h)
    s_wh = combined.groupby(["weekday", "hr"])["_cnt_obs"].shift(1)
    combined["_s_wh"] = s_wh
    combined["same_wd_hr_4w_mean"] = (
        combined.groupby(["weekday", "hr"])["_s_wh"]
        .rolling(4, min_periods=1)
        .mean()
        .reset_index(level=[0, 1], drop=True)
    )
    combined = combined.drop(columns=["_s_wd", "_s_wh"])
    demand_cols.append("same_wd_hr_4w_mean")

    # Day-level trailing 7-day and 28-day levels ending at D-1 23:00 (strictly before D 00:00)
    daily_means = (
        combined.groupby("dteday", sort=True)["_cnt_obs"].mean().sort_index()
    )
    t7_map = daily_means.shift(1).rolling(7, min_periods=1).mean().to_dict()
    t28_map = daily_means.shift(1).rolling(28, min_periods=1).mean().to_dict()
    combined["trailing_7d_level"] = combined["dteday"].map(t7_map)
    combined["trailing_28d_level"] = combined["dteday"].map(t28_map)
    combined["level_ratio_7d_28d"] = combined["trailing_7d_level"] / (
        combined["trailing_28d_level"] + 1.0
    )
    demand_cols.extend(["trailing_7d_level", "trailing_28d_level", "level_ratio_7d_28d"])

    combined = _add_calendar_and_closure_features(combined)

    calendar_cols = [
        "yr",
        "mnth",
        "hr",
        "weekday",
        "workingday",
        "season",
        "holiday",
        "holiday_eve",
        "holiday_after",
        "hr_sin",
        "hr_cos",
        "weekday_sin",
        "weekday_cos",
        "is_dec_24",
        "is_dec_25",
        "is_dec_26",
        "is_xmas_closure",
    ]

    feature_cols = demand_cols + calendar_cols
    if weather_scenario != "no_weather":
        feature_cols = feature_cols + WEATHER_FEATURES

    # Verify all demand features are registered with min_lag >= 24
    for col in demand_cols:
        assert col in DEMAND_FEATURE_MIN_LAG_HOURS, f"Unregistered demand feature: {col}"
        assert DEMAND_FEATURE_MIN_LAG_HOURS[col] >= 24, f"Lag < 24h for {col}"

    train_df = combined[~combined["_is_target"]].drop(columns=["_is_target", "_cnt_obs"]).copy()
    target_out = combined[combined["_is_target"]].drop(columns=["_is_target", "_cnt_obs"]).copy()

    # Exclude unobserved rows from training (Change 1)
    train_df = train_df[train_df["observed"].astype(bool)].reset_index(drop=True)
    target_out = target_out.reset_index(drop=True)
    return train_df, target_out, feature_cols
