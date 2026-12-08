"""Tests for Plan tomorrow mode: no future leakage, rain counterfactual, diurnal curve, CSV upload."""

import numpy as np
import pandas as pd

from src.data import WEATHER_SCALES
from src.planner import (
    DEFAULT_BUNDLE_PATH,
    build_tomorrow_target_frame,
    diurnal_temperature_curve,
    forecast_tomorrow,
    load_planner_bundle,
    validate_and_append_uploaded_rows,
)


def test_plan_tomorrow_diurnal_temperature_curve_peak_and_trough():
    curve = diurnal_temperature_curve(temp_min_c=2.0, temp_max_c=14.0)
    assert len(curve) == 24
    assert int(np.argmax(curve)) == 15  # mid-afternoon peak
    assert int(np.argmin(curve)) == 5   # near-dawn minimum
    assert np.isclose(curve.min(), 2.0)
    assert np.isclose(curve.max(), 14.0)

    bundle = load_planner_bundle(DEFAULT_BUNDLE_PATH)
    tgt = build_tomorrow_target_frame(
        bundle["history_tail"],
        temp_min_c=2.0,
        temp_max_c=14.0,
        hum_pct=60.0,
        wind_kmh=10.0,
        weathersit=1,
        holiday=True,
        atemp_params=bundle["atemp_params"],
    )
    t_c = tgt["temp"].to_numpy() * WEATHER_SCALES["temp"]
    assert 13 <= int(tgt.loc[int(np.argmax(t_c)), "hr"]) <= 16
    assert 4 <= int(tgt.loc[int(np.argmin(t_c)), "hr"]) <= 6


def test_plan_tomorrow_uses_no_target_day_demand_or_future_data():
    bundle = load_planner_bundle(DEFAULT_BUNDLE_PATH)
    hist = bundle["history_tail"]
    target_date = (pd.to_datetime(hist["ts"].max()) + pd.Timedelta(hours=1)).strftime("%Y-%m-%d")

    tgt = build_tomorrow_target_frame(
        hist,
        temp_min_c=2.0,
        temp_max_c=10.0,
        hum_pct=60.0,
        wind_kmh=10.0,
        weathersit=1,
        holiday=True,
        atemp_params=bundle["atemp_params"],
    )
    assert tgt["dteday"].unique().tolist() == [target_date]
    for forbidden in ("cnt", "casual", "registered"):
        assert forbidden not in tgt.columns

    # Appending poisoned rows at/after target_date must not alter forecast_tomorrow
    poisoned_future = tgt.copy()
    poisoned_future["cnt"] = 999999.0
    poisoned_future["casual"] = 999999.0
    poisoned_future["registered"] = 999999.0
    poisoned_future["observed"] = True
    hist_with_future = pd.concat([hist, poisoned_future], ignore_index=True, sort=False)

    r_clean = forecast_tomorrow(
        bundle, 2.0, 10.0, 60.0, 10.0, 1, True, model_name="LightGBM", target_date=target_date
    )
    r_poison = forecast_tomorrow(
        bundle,
        2.0,
        10.0,
        60.0,
        10.0,
        1,
        True,
        model_name="LightGBM",
        history_override=hist_with_future,
        target_date=target_date,
    )
    assert np.array_equal(
        r_clean["pred_df"]["pred"].to_numpy(),
        r_poison["pred_df"]["pred"].to_numpy(),
    )


def test_plan_tomorrow_rain_input_reduces_forecast_and_peaks_ranked():
    bundle = load_planner_bundle(DEFAULT_BUNDLE_PATH)
    r_clear = forecast_tomorrow(
        bundle, 4.0, 12.0, 55.0, 10.0, weathersit=1, holiday=False, model_name="Blend"
    )
    r_rain = forecast_tomorrow(
        bundle, 4.0, 12.0, 55.0, 10.0, weathersit=3, holiday=False, model_name="Blend"
    )

    clear_total = float(r_clear["pred_df"]["pred"].sum())
    rain_total = float(r_rain["pred_df"]["pred"].sum())
    assert rain_total < clear_total
    assert r_rain["label"] == "Forecast, no ground truth"

    # Peak hours must be ranked descending by expected rentals
    peaks = [p["pred"] for p in r_clear["explanation"]["top_peak_hours"]]
    assert peaks == sorted(peaks, reverse=True)


def test_uploaded_csv_validation_rejects_bad_schema_and_gaps():
    bundle = load_planner_bundle(DEFAULT_BUNDLE_PATH)
    hist = bundle["history_tail"]

    bad_cols = pd.DataFrame({"dteday": ["2013-01-01"], "hr": [0]})
    _, err_cols = validate_and_append_uploaded_rows(hist, bad_cols)
    assert err_cols is not None and "Missing required columns" in err_cols

    valid_cols_row = hist.iloc[-24:].copy()
    valid_cols_row["dteday"] = "2013-01-02"
    _, err_gap = validate_and_append_uploaded_rows(hist, valid_cols_row)
    assert err_gap is not None and "Continuity error" in err_gap


def test_plan_tomorrow_multiday_uses_forecasts_only_where_actuals_missing_and_no_future_data():
    from src.features import CORE_LAGS, build_feature_frame

    bundle = load_planner_bundle(DEFAULT_BUNDLE_PATH)
    hist = bundle["history_tail"]
    day1 = "2013-01-01"
    day2 = "2013-01-02"

    # Poison future rows at/after day2
    tgt2 = build_tomorrow_target_frame(
        hist, 2.0, 10.0, 60.0, 10.0, 1, False, bundle["atemp_params"], target_date=day2
    )
    poison_d2 = tgt2.copy()
    poison_d2["cnt"] = 999999.0
    poison_d2["casual"] = 999999.0
    poison_d2["registered"] = 999999.0
    poison_d2["observed"] = True
    hist_poison = pd.concat([hist, poison_d2], ignore_index=True, sort=False)

    r1 = forecast_tomorrow(bundle, 2.0, 10.0, 60.0, 10.0, 1, True, model_name="LightGBM", target_date=day1)
    r2_clean = forecast_tomorrow(bundle, 2.0, 10.0, 60.0, 10.0, 1, False, model_name="LightGBM", target_date=day2)
    r2_poison = forecast_tomorrow(
        bundle, 2.0, 10.0, 60.0, 10.0, 1, False, model_name="LightGBM", history_override=hist_poison, target_date=day2
    )

    assert r2_clean["is_multiday"] is True
    assert r2_clean["days_ahead"] == 2
    assert np.array_equal(r2_clean["pred_df"]["pred"].to_numpy(), r2_poison["pred_df"]["pred"].to_numpy())

    # Day 2 lag_24 must equal Day 1's forecast, while lag_168 must equal 2012-12-26's actual
    _, tgt2_feats, _ = build_feature_frame(r2_clean["history_used"], tgt2, "noisy_forecast", lag_set=CORE_LAGS)
    assert np.allclose(tgt2_feats["lag_24"].to_numpy(), r1["pred_df"]["pred"].to_numpy())
    actual_dec26 = hist[hist["dteday"] == "2012-12-26"].sort_values("hr")["cnt"].to_numpy()
    assert np.allclose(tgt2_feats["lag_168"].to_numpy(), actual_dec26)
