"""Tests for src/data.py: schema, continuous datetime grid, splits, and weather simulator."""

import pandas as pd

from src.data import (
    EXPECTED_COLUMNS,
    EXPECTED_GRID_HOURS,
    EXPECTED_RAW_ROWS,
    build_full_grid,
    fit_atemp_formula,
    get_splits,
    load_raw_data,
    simulate_day_ahead_weather,
)


def test_raw_data_schema_and_row_count():
    raw = load_raw_data("data/hour.csv")
    assert len(raw) == EXPECTED_RAW_ROWS
    expected_after_drop = [c for c in EXPECTED_COLUMNS if c != "instant"] + ["ts"]
    assert list(raw.columns) == expected_after_drop
    assert pd.api.types.is_datetime64_any_dtype(raw["ts"])


def test_full_grid_continuity_and_missing_hours():
    raw = load_raw_data("data/hour.csv")
    grid, summary = build_full_grid(raw)

    assert len(grid) == EXPECTED_GRID_HOURS
    assert (grid["ts"].diff().dropna() == pd.Timedelta(hours=1)).all()
    assert int(grid["observed"].sum()) == EXPECTED_RAW_ROWS
    assert summary["total_missing_hours"] == EXPECTED_GRID_HOURS - EXPECTED_RAW_ROWS
    assert summary["late_oct_2012_missing_hours"] > 0
    assert (grid.loc[~grid["observed"], "cnt"] == 0).all()


def test_chronological_splits_and_weather_simulator():
    raw = load_raw_data("data/hour.csv")
    grid, _ = build_full_grid(raw)
    splits = get_splits(grid)

    train_ts = grid.loc[splits["train_mask"], "ts"]
    cv_ts = grid.loc[splits["cv_mask"], "ts"]
    test_ts = grid.loc[splits["test_mask"], "ts"]

    assert train_ts.max() < cv_ts.min()
    assert cv_ts.max() < test_ts.min()
    assert len(splits["test_days"]) == 28
    assert len(splits["cv_days"]) == 64  # Oct (31) + Nov (30) + Dec 1-3 (3)

    atemp_params, r2 = fit_atemp_formula(grid)
    assert r2 > 0.90

    sim1, _ = simulate_day_ahead_weather(grid, seed=42, atemp_params=atemp_params)
    sim2, _ = simulate_day_ahead_weather(grid, seed=42, atemp_params=atemp_params)
    assert sim1["temp_fcst"].equals(sim2["temp_fcst"])
    assert sim1["weathersit_fcst"].isin([1, 2, 3, 4]).all()
