"""Data loading, continuous 17,544-hour grid reconstruction, and day-ahead weather simulation."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

logger = logging.getLogger(__name__)

EXPECTED_RAW_ROWS = 17379
EXPECTED_COLUMNS = [
    "instant",
    "dteday",
    "season",
    "yr",
    "mnth",
    "hr",
    "holiday",
    "weekday",
    "workingday",
    "weathersit",
    "temp",
    "atemp",
    "hum",
    "windspeed",
    "casual",
    "registered",
    "cnt",
]

FULL_START = pd.Timestamp("2011-01-01 00:00:00")
FULL_END = pd.Timestamp("2012-12-31 23:00:00")
EXPECTED_GRID_HOURS = 17544

CV_START = pd.Timestamp("2012-10-01 00:00:00")
TEST_START = pd.Timestamp("2012-12-04 00:00:00")
TEST_END = pd.Timestamp("2012-12-31 23:00:00")

# UCI Bike Sharing normalization scales
WEATHER_SCALES = {
    "temp": 41.0,
    "atemp": 50.0,
    "hum": 100.0,
    "windspeed": 67.0,
}


def load_raw_data(path: str | Path = "data/hour.csv") -> pd.DataFrame:
    """Load raw UCI hour.csv, validate schema/length, build `ts`, and drop `instant`."""
    df = pd.read_csv(path)
    assert len(df) == EXPECTED_RAW_ROWS, f"Expected {EXPECTED_RAW_ROWS} rows, got {len(df)}"
    assert list(df.columns) == EXPECTED_COLUMNS, f"Unexpected columns: {list(df.columns)}"

    df = df.copy()
    df["ts"] = pd.to_datetime(df["dteday"]) + pd.to_timedelta(df["hr"], unit="h")
    df = df.drop(columns=["instant"]).sort_values("ts").reset_index(drop=True)
    return df


def _summarize_missing_hours(grid: pd.DataFrame) -> dict[str, Any]:
    """Summarize missing hour counts and contiguous outage windows."""
    missing = grid[~grid["observed"]].copy()
    n_missing = int(len(missing))

    outages: list[dict[str, Any]] = []
    if n_missing > 0:
        is_gap = missing["ts"].diff() != pd.Timedelta(hours=1)
        group_ids = is_gap.cumsum()
        for _, grp in missing.groupby(group_ids):
            outages.append(
                {
                    "start": grp["ts"].iloc[0].isoformat(),
                    "end": grp["ts"].iloc[-1].isoformat(),
                    "hours": int(len(grp)),
                }
            )

    oct_late = missing[
        (missing["ts"] >= "2012-10-28") & (missing["ts"] <= "2012-11-01")
    ]
    return {
        "total_missing_hours": n_missing,
        "outage_windows": outages,
        "late_oct_2012_missing_hours": int(len(oct_late)),
    }


def build_full_grid(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Rebuild the continuous 17,544-hour clock (2011-01-01 00:00 to 2012-12-31 23:00).

    Missing hours receive `observed=False` and `cnt=0, casual=0, registered=0`.
    Calendar attributes are derived deterministically from `ts`.
    """
    full_idx = pd.date_range(FULL_START, FULL_END, freq="h", name="ts")
    assert len(full_idx) == EXPECTED_GRID_HOURS, f"Expected {EXPECTED_GRID_HOURS} grid hours"

    indexed = raw_df.set_index("ts")
    assert indexed.index.is_unique, "Duplicate timestamps found in raw data"

    grid = indexed.reindex(full_idx).reset_index()
    grid["observed"] = grid["cnt"].notna()

    # Fill demand columns with 0 for unobserved hours on the full grid
    for col in ("cnt", "casual", "registered"):
        grid[col] = grid[col].fillna(0).astype(float)

    # Fill deterministic calendar columns from ts for missing hours
    grid["dteday"] = grid["ts"].dt.strftime("%Y-%m-%d")
    grid["yr"] = (grid["ts"].dt.year - 2011).astype(int)
    grid["mnth"] = grid["ts"].dt.month.astype(int)
    grid["hr"] = grid["ts"].dt.hour.astype(int)
    # UCI weekday: 0=Sunday, 1=Monday, ..., 6=Saturday
    grid["weekday"] = ((grid["ts"].dt.day_of_week + 1) % 7).astype(int)

    # Propagate day-level holiday/season/workingday from observed hours of the same day
    day_holiday = grid.groupby("dteday")["holiday"].transform("max").fillna(0).astype(int)
    grid["holiday"] = day_holiday
    grid["workingday"] = np.where(
        (grid["weekday"].isin([0, 6])) | (grid["holiday"] == 1), 0, 1
    ).astype(int)
    grid["season"] = grid["season"].ffill().bfill().astype(int)

    # Assert grid & test window properties
    assert len(grid) == EXPECTED_GRID_HOURS, f"Grid length {len(grid)} != {EXPECTED_GRID_HOURS}"
    assert (grid["ts"].diff().dropna() == pd.Timedelta(hours=1)).all(), "Grid has timestamp gaps"

    test_mask = (grid["ts"] >= TEST_START) & (grid["ts"] <= TEST_END)
    test_total = int(test_mask.sum())
    test_obs = int((test_mask & grid["observed"]).sum())
    assert test_total == 28 * 24, f"Expected 672 test hours, got {test_total}"
    assert 660 <= test_obs <= 672, f"Expected ~670 observed test hours, got {test_obs}"

    missing_summary = _summarize_missing_hours(grid)
    missing_summary["test_total_hours"] = test_total
    missing_summary["test_observed_hours"] = test_obs
    logger.info("Missing hours summary: %s", missing_summary)

    return grid, missing_summary


def fit_atemp_formula(grid: pd.DataFrame) -> tuple[dict[str, float], float]:
    """Fit denormalized atemp ~ temp + hum + windspeed on pre-test observed data."""
    pre_test = grid[(grid["ts"] < TEST_START) & grid["observed"]].dropna(
        subset=["temp", "atemp", "hum", "windspeed"]
    )
    X = pd.DataFrame(
        {
            "temp_c": pre_test["temp"] * WEATHER_SCALES["temp"],
            "hum_pct": pre_test["hum"] * WEATHER_SCALES["hum"],
            "wind_kmh": pre_test["windspeed"] * WEATHER_SCALES["windspeed"],
        }
    )
    y = pre_test["atemp"] * WEATHER_SCALES["atemp"]

    reg = LinearRegression().fit(X, y)
    r2 = float(r2_score(y, reg.predict(X)))
    params = {
        "intercept": float(reg.intercept_),
        "coef_temp_c": float(reg.coef_[0]),
        "coef_hum_pct": float(reg.coef_[1]),
        "coef_wind_kmh": float(reg.coef_[2]),
        "r2": r2,
    }
    return params, r2


def simulate_day_ahead_weather(
    grid: pd.DataFrame,
    seed: int = 42,
    atemp_params: dict[str, float] | None = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Generate simulated day-ahead weather forecasts (origin D-1 23:00, h=1..24).

    Denormalizes actual weather, adds horizon-dependent AR(1) autocorrelated noise,
    recomputes atemp from the fitted formula, and renormalizes to [0, 1].
    """
    df = grid.copy()
    if atemp_params is None:
        atemp_params, _ = fit_atemp_formula(df)

    # Fill any unobserved raw weather cells via forward/backward fill purely for simulator baseline
    w_cols = ["temp", "atemp", "hum", "windspeed", "weathersit"]
    w_base = df[w_cols].ffill().bfill()

    temp_c = w_base["temp"].to_numpy() * WEATHER_SCALES["temp"]
    hum_pct = w_base["hum"].to_numpy() * WEATHER_SCALES["hum"]
    wind_kmh = w_base["windspeed"].to_numpy() * WEATHER_SCALES["windspeed"]
    wsit = w_base["weathersit"].to_numpy().astype(int)

    rng = np.random.default_rng(seed)
    n = len(df)
    n_days = n // 24
    assert n % 24 == 0, "Grid must be an exact multiple of 24 hours"

    phi = 0.85  # hourly AR(1) autocorrelation within each 24h forecast
    temp_fcst_c = np.empty(n, dtype=float)
    hum_fcst_pct = np.empty(n, dtype=float)
    wind_fcst_kmh = np.empty(n, dtype=float)
    wsit_fcst = np.empty(n, dtype=int)

    for d in range(n_days):
        s = d * 24
        e_temp = 0.0
        e_hum = 0.0
        e_wind = 0.0
        for h in range(24):
            idx = s + h
            scale = np.sqrt((h + 1) / 24.0)
            # Innovation stds calibrated so 24h error is realistic (~2.2C, ~9% hum, ~5 km/h)
            e_temp = phi * e_temp + rng.normal(0.0, 1.1 * scale)
            e_hum = phi * e_hum + rng.normal(0.0, 4.5 * scale)
            e_wind = phi * e_wind + rng.normal(0.0, 2.5 * scale)

            temp_fcst_c[idx] = np.clip(temp_c[idx] + e_temp, -5.0, 41.0)
            hum_fcst_pct[idx] = np.clip(hum_pct[idx] + e_hum, 0.0, 100.0)
            wind_fcst_kmh[idx] = np.clip(wind_kmh[idx] + e_wind, 0.0, 67.0)

            # Stochastic weather situation perturbation (higher chance of 1-step error at longer h)
            cur_w = wsit[idx]
            p_err = 0.05 + 0.12 * ((h + 1) / 24.0)
            if rng.random() < p_err:
                if cur_w == 1:
                    wsit_fcst[idx] = 2
                elif cur_w == 2:
                    wsit_fcst[idx] = int(rng.choice([1, 3], p=[0.65, 0.35]))
                elif cur_w == 3:
                    wsit_fcst[idx] = int(rng.choice([2, 3, 4], p=[0.45, 0.45, 0.10]))
                else:
                    wsit_fcst[idx] = 3
            else:
                wsit_fcst[idx] = cur_w

    atemp_fcst_c = (
        atemp_params["intercept"]
        + atemp_params["coef_temp_c"] * temp_fcst_c
        + atemp_params["coef_hum_pct"] * hum_fcst_pct
        + atemp_params["coef_wind_kmh"] * wind_fcst_kmh
    )
    atemp_fcst_c = np.clip(atemp_fcst_c, -5.0, 50.0)

    df["temp_fcst"] = temp_fcst_c / WEATHER_SCALES["temp"]
    df["atemp_fcst"] = atemp_fcst_c / WEATHER_SCALES["atemp"]
    df["hum_fcst"] = hum_fcst_pct / WEATHER_SCALES["hum"]
    df["windspeed_fcst"] = wind_fcst_kmh / WEATHER_SCALES["windspeed"]
    df["weathersit_fcst"] = wsit_fcst
    return df, atemp_params


def get_splits(grid: pd.DataFrame) -> dict[str, Any]:
    """Return chronological train, CV (Oct-Nov 2012), and test (last 28 days) masks and day lists."""
    train_mask = grid["ts"] < CV_START
    cv_mask = (grid["ts"] >= CV_START) & (grid["ts"] < TEST_START)
    test_mask = (grid["ts"] >= TEST_START) & (grid["ts"] <= TEST_END)

    cv_days = sorted(grid.loc[cv_mask, "dteday"].unique().tolist())
    test_days = sorted(grid.loc[test_mask, "dteday"].unique().tolist())
    assert len(test_days) == 28, f"Expected 28 test days, got {len(test_days)}"

    return {
        "train_mask": train_mask,
        "cv_mask": cv_mask,
        "test_mask": test_mask,
        "cv_days": cv_days,
        "test_days": test_days,
    }
