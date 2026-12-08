"""Leakage verification tests: future-poisoning bit-identity and lag >= 24h checks."""

import numpy as np
import pandas as pd
import pytest

from src.baseline import RAW_ACTUAL_COLS, SeasonalLastWeekModel, rolling_forecast
from src.data import (
    TEST_START,
    build_full_grid,
    get_splits,
    load_raw_data,
    simulate_day_ahead_weather,
)
from src.explain import (
    collect_all_explanation_texts,
    explain_baseline_day,
    explain_lgbm_day,
    find_banned_feature_names,
)
from src.features import DEMAND_FEATURE_MIN_LAG_HOURS, build_feature_frame
from src.models import LightGBMForecaster


@pytest.fixture(scope="module")
def prepared_data():
    raw = load_raw_data("data/hour.csv")
    grid, _ = build_full_grid(raw)
    grid_fcst, _ = simulate_day_ahead_weather(grid, seed=42)
    splits = get_splits(grid_fcst)
    return grid_fcst, splits


def _poison_grid_from_day(grid: pd.DataFrame, start_day: str) -> pd.DataFrame:
    """Overwrite all raw actuals at/after `start_day 00:00` with 999999."""
    poisoned = grid.copy()
    mask = poisoned["ts"] >= pd.Timestamp(start_day)
    for col in RAW_ACTUAL_COLS:
        poisoned.loc[mask, col] = 999999
    return poisoned


@pytest.mark.parametrize("scenario", ["no_weather", "noisy_forecast"])
def test_poison_future_bit_identical_baseline_and_lgbm(prepared_data, scenario):
    grid_fcst, splits = prepared_data
    sample_days = splits["test_days"][:3]

    for day_str in sample_days:
        poisoned = _poison_grid_from_day(grid_fcst, day_str)

        # Baseline
        b_clean = rolling_forecast(
            SeasonalLastWeekModel,
            grid_fcst,
            [day_str],
            weather_scenario=scenario,
            forecast_table=grid_fcst,
        )
        b_poison = rolling_forecast(
            SeasonalLastWeekModel,
            poisoned,
            [day_str],
            weather_scenario=scenario,
            forecast_table=grid_fcst,
        )
        assert np.array_equal(
            b_clean["forecasts"]["pred"].to_numpy(),
            b_poison["forecasts"]["pred"].to_numpy(),
        ), f"Baseline leaked future data on {day_str} in {scenario}!"

        # LightGBM
        lgb_factory = lambda: LightGBMForecaster(
            n_estimators=50, fit_quantiles=False, random_state=42
        )
        m_clean = rolling_forecast(
            lgb_factory,
            grid_fcst,
            [day_str],
            weather_scenario=scenario,
            forecast_table=grid_fcst,
        )
        m_poison = rolling_forecast(
            lgb_factory,
            poisoned,
            [day_str],
            weather_scenario=scenario,
            forecast_table=grid_fcst,
        )
        assert np.array_equal(
            m_clean["forecasts"]["pred"].to_numpy(),
            m_poison["forecasts"]["pred"].to_numpy(),
        ), f"LightGBM leaked future data on {day_str} in {scenario}!"


def test_perfect_weather_is_sensitive_to_poisoned_weather(prepared_data):
    """In perfect_weather mode, poisoning actuals >= D changes predictions (skip bit-identity)."""
    grid_fcst, splits = prepared_data
    sample_days = splits["test_days"][:1]
    poisoned = _poison_grid_from_day(grid_fcst, sample_days[0])

    lgb_factory = lambda: LightGBMForecaster(
        n_estimators=50, fit_quantiles=False, random_state=42
    )
    m_clean = rolling_forecast(
        lgb_factory, grid_fcst, sample_days, weather_scenario="perfect_weather"
    )
    m_poison = rolling_forecast(
        lgb_factory, poisoned, sample_days, weather_scenario="perfect_weather"
    )
    assert not np.array_equal(
        m_clean["forecasts"]["pred"].to_numpy(),
        m_poison["forecasts"]["pred"].to_numpy(),
    )


def test_no_lag_below_24h():
    for feat, min_lag in DEMAND_FEATURE_MIN_LAG_HOURS.items():
        assert min_lag >= 24, f"Feature {feat} has lag {min_lag} < 24h"


def test_build_feature_frame_rejects_short_lag(prepared_data):
    grid_fcst, splits = prepared_data
    d0 = pd.Timestamp(splits["test_days"][0])
    hist = grid_fcst[grid_fcst["ts"] < d0].copy()
    tgt = grid_fcst[grid_fcst["dteday"] == splits["test_days"][0]].copy()
    with pytest.raises(AssertionError, match="lag 12 < 24h"):
        build_feature_frame(hist, tgt, lag_set=[12, 24])


def test_unobserved_lag_produces_nan_not_zero(prepared_data):
    grid_fcst, _ = prepared_data
    # 2012-10-30 12:00 was missing (Hurricane Sandy outage); 24h later is 2012-10-31 12:00
    d0 = pd.Timestamp("2012-10-31")
    hist = grid_fcst[grid_fcst["ts"] < d0].copy()
    tgt = grid_fcst[grid_fcst["dteday"] == "2012-10-31"].copy()
    _, tgt_feats, _ = build_feature_frame(hist, tgt, weather_scenario="noisy_forecast")
    row_12 = tgt_feats[tgt_feats["hr"] == 12].iloc[0]
    assert pd.isna(row_12["lag_24"]), "Lag hitting an unobserved hour must be NaN, not 0"


def test_cv_strictly_before_test(prepared_data):
    grid_fcst, splits = prepared_data
    assert pd.Timestamp(splits["cv_days"][-1]) < TEST_START


def test_explanation_regex_guard_no_raw_feature_names(prepared_data):
    """Ensure explanation templates never emit banned raw feature names."""
    from src.baseline import prepare_target_day_inputs

    grid_fcst, splits = prepared_data
    day_str = splits["test_days"][0]
    hist = grid_fcst[grid_fcst["ts"] < pd.Timestamp(day_str)].copy()
    day_slice = grid_fcst[grid_fcst["dteday"] == day_str].copy()
    tgt = prepare_target_day_inputs(day_slice, "noisy_forecast", day_slice)

    lgb_m = LightGBMForecaster(n_estimators=50, fit_quantiles=False, random_state=42)
    lgb_m.fit(hist)
    pred_lgb = lgb_m.predict_day(hist, tgt, "noisy_forecast")
    exp_lgb = explain_lgbm_day(lgb_m, pred_lgb, hist, tgt, "noisy_forecast")

    base_m = SeasonalLastWeekModel().fit(hist)
    pred_base = base_m.predict_day(hist, tgt, "noisy_forecast")
    exp_base = explain_baseline_day(base_m, pred_base, hist, tgt, "noisy_forecast")

    for exp in (exp_lgb, exp_base):
        for txt in collect_all_explanation_texts(exp):
            hits = find_banned_feature_names(txt)
            assert len(hits) == 0, f"Banned raw feature name(s) {hits} in: {txt}"


def test_refit_training_data_strictly_before_refit_date(prepared_data):
    """For each refit date D, assert LightGBM training data ends strictly before D 00:00."""
    from src.baseline import prepare_target_day_inputs

    grid_fcst, splits = prepared_data
    model = LightGBMForecaster(n_estimators=30, fit_quantiles=False, random_state=42)
    for i, day_str in enumerate(splits["test_days"][:5]):
        d_mid = pd.Timestamp(day_str)
        hist = grid_fcst[grid_fcst["ts"] < d_mid].copy()
        day_slice = grid_fcst[grid_fcst["dteday"] == day_str].copy()
        tgt = prepare_target_day_inputs(day_slice, "noisy_forecast", day_slice)
        if i % 2 == 0:
            model.fit(hist)
        model.predict_day(hist, tgt, "noisy_forecast")
        assert model.last_train_df is not None
        assert pd.to_datetime(model.last_train_df["ts"]).max() < d_mid


def test_chronos_context_strictly_before_target_day(prepared_data):
    """Call real ChronosBoltForecaster.predict_day and assert 504h context ends at D-1 23:00."""
    from src.baseline import prepare_target_day_inputs
    from src.models import ChronosBoltForecaster, get_chronos_pipeline

    grid_fcst, splits = prepared_data
    day_str = splits["test_days"][0]
    d_mid = pd.Timestamp(day_str)
    hist = grid_fcst[grid_fcst["ts"] < d_mid].copy()
    day_slice = grid_fcst[grid_fcst["dteday"] == day_str].copy()
    tgt = prepare_target_day_inputs(day_slice, "noisy_forecast", day_slice)

    # Poison target day in a separate check and spy on real predict_quantiles input
    pipe = get_chronos_pipeline("amazon/chronos-bolt-small")
    orig_pq = pipe.predict_quantiles
    captured = {}

    def spy_predict_quantiles(ctx_tensor, *args, **kwargs):
        captured["ctx"] = ctx_tensor.detach().cpu().numpy().copy()
        return orig_pq(ctx_tensor, *args, **kwargs)

    pipe.predict_quantiles = spy_predict_quantiles
    try:
        model = ChronosBoltForecaster(context_hours=504).fit(hist)
        pred_df = model.predict_day(hist, tgt, "noisy_forecast")
    finally:
        pipe.predict_quantiles = orig_pq

    assert len(pred_df) == 24
    assert captured["ctx"].shape == (1, 504)
    expected_ctx = hist.sort_values("ts").iloc[-504:]["cnt"].to_numpy(dtype=np.float32)
    assert np.array_equal(captured["ctx"][0], expected_ctx)
    assert hist["ts"].max() == d_mid - pd.Timedelta(hours=1)
