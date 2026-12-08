"""Seasonal baseline model and leakage-safe rolling forecast harness."""

from __future__ import annotations

import time
from typing import Any, Callable

import numpy as np
import pandas as pd

RAW_ACTUAL_COLS = [
    "cnt",
    "casual",
    "registered",
    "temp",
    "atemp",
    "hum",
    "windspeed",
    "weathersit",
]

FORECAST_WEATHER_COLS = [
    "temp_fcst",
    "atemp_fcst",
    "hum_fcst",
    "windspeed_fcst",
    "weathersit_fcst",
]


class SeasonalLastWeekModel:
    """Same-hour-last-week baseline computed on the continuous 17,544-hour grid."""

    name = "SeasonalBaseline"

    def __init__(self) -> None:
        self._lookup: pd.DataFrame | None = None
        self.last_source_meta: list[dict[str, Any]] = []

    def fit(self, history_df: pd.DataFrame) -> "SeasonalLastWeekModel":
        self._lookup = history_df.set_index("ts")[["cnt", "observed"]].copy()
        return self

    def predict_day(
        self,
        history_df: pd.DataFrame,
        target_day_df: pd.DataFrame,
        weather_scenario: str = "noisy_forecast",
    ) -> pd.DataFrame:
        if self._lookup is None:
            self.fit(history_df)

        assert self._lookup is not None
        preds = []
        meta = []
        for ts in target_day_df["ts"]:
            src_ts = ts - pd.Timedelta(days=7)
            if src_ts in self._lookup.index:
                row = self._lookup.loc[src_ts]
                val = float(row["cnt"])
                obs = bool(row["observed"])
            else:
                val = 0.0
                obs = False
            preds.append(val)
            meta.append(
                {
                    "ts": ts,
                    "source_ts": src_ts,
                    "source_cnt": val,
                    "source_observed": obs,
                }
            )

        self.last_source_meta = meta
        return pd.DataFrame(
            {
                "ts": target_day_df["ts"].values,
                "day": target_day_df["dteday"].values,
                "pred": np.asarray(preds, dtype=float),
                "lo": np.nan,
                "hi": np.nan,
            }
        )


def prepare_target_day_inputs(
    day_slice: pd.DataFrame,
    weather_scenario: str,
    forecast_day_slice: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build target-day input DataFrame strictly respecting weather_scenario.

    Raw target-day demand (cnt, casual, registered) is NEVER included.
    Raw target-day weather is ONLY included when weather_scenario == 'perfect_weather'.
    """
    allowed_weather = weather_scenario == "perfect_weather"
    drop_cols = [c for c in RAW_ACTUAL_COLS if c in day_slice.columns]
    target = day_slice.drop(columns=drop_cols).copy()

    # Remove any *_fcst columns first, then re-attach only if noisy_forecast
    for fc in FORECAST_WEATHER_COLS:
        if fc in target.columns:
            target = target.drop(columns=[fc])

    if weather_scenario == "noisy_forecast":
        src = forecast_day_slice if forecast_day_slice is not None else day_slice
        for fc in FORECAST_WEATHER_COLS:
            assert fc in src.columns, f"Missing simulated forecast column {fc}"
            target[fc] = src[fc].values
        target["temp"] = target["temp_fcst"]
        target["atemp"] = target["atemp_fcst"]
        target["hum"] = target["hum_fcst"]
        target["windspeed"] = target["windspeed_fcst"]
        target["weathersit"] = target["weathersit_fcst"]
    elif allowed_weather:
        for wc in ["temp", "atemp", "hum", "windspeed", "weathersit"]:
            target[wc] = day_slice[wc].values
    elif weather_scenario == "no_weather":
        pass
    else:
        raise ValueError(f"Unknown weather_scenario: {weather_scenario}")

    return target


def rolling_forecast(
    model_factory: Callable[[], Any],
    grid: pd.DataFrame,
    test_days: list[str],
    weather_scenario: str = "noisy_forecast",
    refit_every: int = 1,
    forecast_table: pd.DataFrame | None = None,
    on_day_predicted: Callable[[str, Any, pd.DataFrame, pd.DataFrame, pd.DataFrame], None] | None = None,
) -> dict[str, Any]:
    """Run rolling-origin daily forecasts over `test_days`.

    For each target day D, the model receives ONLY:
      - history strictly before D 00:00 (i.e. <= D-1 23:00)
      - target-day calendar/closure inputs + scenario-allowed weather
    """
    t0 = time.perf_counter()
    model = model_factory()
    all_preds: list[pd.DataFrame] = []
    day_details: list[dict[str, Any]] = []

    for i, day_str in enumerate(test_days):
        d_midnight = pd.Timestamp(day_str)
        history = grid[grid["ts"] < d_midnight].copy()
        day_mask = grid["dteday"] == day_str
        day_slice = grid[day_mask].copy()
        assert len(day_slice) == 24, f"Expected 24 hours for {day_str}, got {len(day_slice)}"

        fcst_slice = None
        if forecast_table is not None:
            fcst_slice = forecast_table[forecast_table["dteday"] == day_str]

        target_day_df = prepare_target_day_inputs(
            day_slice, weather_scenario=weather_scenario, forecast_day_slice=fcst_slice
        )

        if i % refit_every == 0:
            model.fit(history)

        pred_df = model.predict_day(
            history, target_day_df, weather_scenario=weather_scenario
        )
        if on_day_predicted is not None:
            on_day_predicted(day_str, model, history, target_day_df, pred_df)
        pred_df["actual"] = day_slice["cnt"].values
        pred_df["observed"] = day_slice["observed"].values
        all_preds.append(pred_df)

        if hasattr(model, "last_day_info"):
            day_details.append(model.last_day_info)

    runtime_sec = time.perf_counter() - t0
    forecasts = pd.concat(all_preds, ignore_index=True)
    return {
        "model_name": getattr(model, "name", model.__class__.__name__),
        "weather_scenario": weather_scenario,
        "forecasts": forecasts,
        "runtime_sec": float(runtime_sec),
        "day_details": day_details,
    }
