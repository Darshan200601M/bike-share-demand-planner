"""Tests verifying explanation totals match forecasts.csv and displayed text sums match gaps."""

import json
import re

import numpy as np
import pandas as pd

from src.planner import DEFAULT_BUNDLE_PATH, forecast_tomorrow, load_planner_bundle


def _parse_driver_deltas_from_text(text: str) -> list[int]:
    """Extract signed integer rental deltas from '(N more/fewer rentals)' clauses."""
    matches = re.findall(r"\((\d+)\s+(more|fewer)\s+rentals\)", text)
    return [int(mag) if dir_w == "more" else -int(mag) for mag, dir_w in matches]


def _check_displayed_day_summary(exp: dict, expected_total: float, model_name: str) -> None:
    text = exp["day_summary"]
    m_tot = re.search(r"total\s+(\d+)\s+rentals|Total predicted demand is\s+(\d+)\s+rentals", text)
    if m_tot:
        shown_total = int(m_tot.group(1) or m_tot.group(2))
        assert abs(shown_total - round(expected_total)) <= 1, (
            f"{model_name}: displayed total {shown_total} != {round(expected_total)} in {text}"
        )

    m_gap = re.search(r"\((\d+)\s+(above|below)\s+typical\s+(\d+)\)", text)
    if m_gap:
        gap_mag = int(m_gap.group(1))
        gap_sign = 1 if m_gap.group(2) == "above" else -1
        shown_gap = gap_sign * gap_mag
        shown_typ = int(m_gap.group(3))
        assert abs((round(expected_total) - shown_typ) - shown_gap) <= 2, (
            f"{model_name}: total - typical != gap in {text}"
        )
        driver_deltas = _parse_driver_deltas_from_text(text)
        assert len(driver_deltas) >= 1
        assert abs(sum(driver_deltas) - shown_gap) <= 4, (
            f"{model_name}: displayed drivers {driver_deltas} sum != gap {shown_gap} in {text}"
        )


def test_all_days_all_models_explanation_totals_and_driver_sums():
    fc = pd.read_csv("results/forecasts.csv")
    noisy = fc[fc["weather_scenario"] == "noisy_forecast"]
    with open("results/explanations.json", "r", encoding="utf-8") as f:
        exps = json.load(f)

    test_days = sorted(noisy["day"].unique().tolist())
    assert len(test_days) == 28

    for day_str in test_days:
        for model_name in ("Blend", "SeasonalBaseline", "LightGBM", "ChronosBolt"):
            fc_sub = noisy[(noisy["day"] == day_str) & (noisy["model"] == model_name)]
            fc_sum = float(fc_sub["pred"].sum())
            exp = exps[day_str][model_name]

            assert np.isclose(exp["day_pred_total"], fc_sum, atol=1e-2), (
                f"{day_str} {model_name}: exp total {exp['day_pred_total']} != forecasts.csv {fc_sum}"
            )

            day_driver_sum = sum(float(d["delta"]) for d in exp["day_drivers"])
            assert np.isclose(day_driver_sum, exp["day_diff_vs_typical"], atol=1e-2), (
                f"{day_str} {model_name}: day drivers sum {day_driver_sum} != gap {exp['day_diff_vs_typical']}"
            )

            peaks = exp["top_peak_hours"]
            peak_preds = [float(p["pred"]) for p in peaks]
            assert peak_preds == sorted(peak_preds, reverse=True)
            for pk in peaks:
                if "drivers" in pk:
                    pk_sum = sum(float(d["delta"]) for d in pk["drivers"])
                    assert np.isclose(pk_sum, pk["diff_vs_typical"], atol=1e-2)

            if model_name in ("LightGBM", "Blend", "ChronosBolt"):
                obs_rows = fc_sub[fc_sub["observed"].astype(bool) & (fc_sub["pred"] > 0)]
                assert (obs_rows["hi"] > obs_rows["pred"]).all()

            # Check displayed text for Test review mode
            _check_displayed_day_summary(exp, fc_sum, f"{day_str} {model_name}")


def test_displayed_text_plan_tomorrow_all_models():
    bundle = load_planner_bundle(DEFAULT_BUNDLE_PATH)
    for model_name in ("Blend", "SeasonalBaseline", "LightGBM", "ChronosBolt"):
        res = forecast_tomorrow(
            bundle,
            temp_min_c=2.0,
            temp_max_c=10.0,
            hum_pct=65.0,
            wind_kmh=12.0,
            weathersit=1,
            holiday=True,
            model_name=model_name,
        )
        pred_sum = float(res["pred_df"]["pred"].sum())
        exp = res["explanation"]
        assert np.isclose(exp["day_pred_total"], pred_sum, atol=1e-2)
        _check_displayed_day_summary(exp, pred_sum, f"PlanTomorrow {model_name}")


def test_explanation_and_validation_model_provenance_and_totals():
    """Verify explanations.json matches forecasts.csv (<=0.5) and checks explanation_checks.csv model fit."""
    from pathlib import Path

    from src.baseline import prepare_target_day_inputs
    from src.data import build_full_grid, load_raw_data, simulate_day_ahead_weather
    from src.features import CORE_LAGS, EXTENDED_LAGS
    from src.models import LightGBMForecaster

    fc = pd.read_csv("results/forecasts.csv")
    noisy = fc[fc["weather_scenario"] == "noisy_forecast"]
    with open("results/explanations.json", "r", encoding="utf-8") as f:
        exps = json.load(f)

    # 1. All 28 days x 4 models: explanations.json total == forecasts.csv pred sum (tol 0.5)
    test_days = sorted(noisy["day"].unique().tolist())
    assert len(test_days) == 28
    for day_str in test_days:
        for model_name in ("Blend", "SeasonalBaseline", "LightGBM", "ChronosBolt"):
            fc_sum = float(noisy[(noisy["day"] == day_str) & (noisy["model"] == model_name)]["pred"].sum())
            exp_total = float(exps[day_str][model_name]["day_pred_total"])
            assert abs(exp_total - fc_sum) <= 0.5, (
                f"{day_str} {model_name}: {exp_total} vs {fc_sum}"
            )

    # 2. Confirm evaluate.py uses the exact same n_estimators=350 model fit for both forecasts and explanations
    eval_src = Path("src/evaluate.py").read_text(encoding="utf-8")
    assert '"n_estimators": 350' in eval_src
    assert "on_day_predicted=_lgb_cb" in eval_src
    assert 'exp_lgb = explain_lgbm_day(model, pred_df, hist, tgt, "noisy_forecast")' in eval_src
    assert 'explanations_by_day[day_str]["LightGBM"] = exp_lgb' in eval_src

    # 3. Confirm validate_explanations.py uses best_lgb_cfg with n_estimators=200 and matches explanation_checks.csv
    val_src = Path("src/validate_explanations.py").read_text(encoding="utf-8")
    assert "n_estimators=200" in val_src
    ec = pd.read_csv("results/explanation_checks.csv")
    assert len(ec) == 28

    t = pd.read_csv("results/tuning.csv")
    best = t[t["stage"] == "after_tuning"].iloc[0]
    lags = EXTENDED_LAGS if best["lag_set"] == "extended" else CORE_LAGS
    hl = None if pd.isna(best["half_life_days"]) else float(best["half_life_days"])
    hd = None if pd.isna(best["history_days"]) else int(best["history_days"])

    raw = load_raw_data()
    grid, _ = build_full_grid(raw)
    g, _ = simulate_day_ahead_weather(grid, 42)

    check_day = "2012-12-24"
    hist = g[g["ts"] < pd.Timestamp(check_day)].copy()
    ds = g[g["dteday"] == check_day].copy()
    tgt = prepare_target_day_inputs(ds, "noisy_forecast", ds)
    m_val = LightGBMForecaster(
        objective=best["objective"],
        variant=best["variant"],
        half_life_days=hl,
        num_leaves=int(best["num_leaves"]),
        max_depth=int(best["max_depth"]),
        n_estimators=200,
        lag_set=lags,
        history_days=hd,
        fit_quantiles=False,
        random_state=42,
    ).fit(hist)
    p_val = m_val.predict_day(hist, tgt, "noisy_forecast")
    val_sum = float(p_val["pred"].sum())
    ec_row = ec[ec["day"] == check_day].iloc[0]
    assert abs(val_sum - float(ec_row["base_total_pred"])) <= 0.5, (
        f"validation {check_day}: {val_sum} vs explanation_checks.csv {ec_row['base_total_pred']}"
    )
