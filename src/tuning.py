"""Rolling-origin CV tuning on Oct-Nov 2012 (noisy_forecast only, never test data)."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.baseline import rolling_forecast
from src.data import TEST_START
from src.features import CORE_LAGS, EXTENDED_LAGS
from src.models import (
    ChronosBoltForecaster,
    LightGBMForecaster,
    classify_day_reliability,
)


def _score_observed(forecasts: pd.DataFrame) -> tuple[float, float]:
    obs = forecasts[forecasts["observed"].astype(bool)]
    err = obs["pred"].to_numpy(dtype=float) - obs["actual"].to_numpy(dtype=float)
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    return mae, rmse


def _eval_cv_config(
    grid_fcst: pd.DataFrame,
    cv_days: list[str],
    cfg: dict[str, Any],
    stage: str,
) -> dict[str, Any]:
    factory = lambda: LightGBMForecaster(
        objective=cfg["objective"],
        variant=cfg["variant"],
        half_life_days=cfg["half_life_days"],
        num_leaves=cfg["num_leaves"],
        max_depth=cfg["max_depth"],
        n_estimators=120,
        lag_set=cfg["lag_set"],
        history_days=cfg["history_days"],
        fit_quantiles=False,
        random_state=42,
    )
    res = rolling_forecast(
        factory,
        grid_fcst,
        cv_days,
        weather_scenario="noisy_forecast",
        refit_every=14,
        forecast_table=grid_fcst,
    )
    mae, rmse = _score_observed(res["forecasts"])
    return {
        "stage": stage,
        "variant": cfg["variant"],
        "objective": cfg["objective"],
        "half_life_days": str(cfg["half_life_days"]),
        "num_leaves": cfg["num_leaves"],
        "max_depth": cfg["max_depth"],
        "lag_set": "extended" if len(cfg["lag_set"]) > 4 else "core",
        "history_days": str(cfg["history_days"]),
        "cv_mae": round(mae, 4),
        "cv_rmse": round(rmse, 4),
        "runtime_sec": round(res["runtime_sec"], 2),
        "_cfg": cfg,
    }


def run_cv_tuning(
    grid_fcst: pd.DataFrame,
    cv_days: list[str],
    out_csv: str | Path = "results/tuning.csv",
) -> dict[str, Any]:
    """Tune LightGBM hyperparameters and Blend weights on Oct-Nov 2012 (noisy_forecast).

    Uses refit_every=7 and n_estimators=180 for fast CPU tuning.
    """
    # Restrict strictly to Oct-Nov 2012 (< 2012-12-01, strictly before test 2012-12-04)
    oct_nov_days = [d for d in cv_days if d < "2012-12-01"]
    assert all(pd.Timestamp(d) < TEST_START for d in oct_nov_days)

    t0 = time.perf_counter()
    records: list[dict[str, Any]] = []

    base_cfg: dict[str, Any] = {
        "variant": "total",
        "objective": "regression",
        "half_life_days": None,
        "num_leaves": 31,
        "max_depth": -1,
        "lag_set": list(CORE_LAGS),
        "history_days": None,
    }
    base_res = _eval_cv_config(grid_fcst, oct_nov_days, base_cfg, stage="before_tuning")
    records.append(base_res)

    # 1. Tune loss function & variant
    best_cfg = dict(base_cfg)
    best_mae = base_res["cv_mae"]
    for variant in ("total", "split", "relative"):
        for objective in ("poisson", "tweedie", "regression"):
            if variant == "total" and objective == "regression":
                continue
            cand = dict(best_cfg, variant=variant, objective=objective)
            r = _eval_cv_config(grid_fcst, oct_nov_days, cand, stage="loss_and_variant")
            records.append(r)
            if r["cv_mae"] < best_mae:
                best_mae = r["cv_mae"]
                best_cfg = dict(cand)

    # 2. Tune recency half-life
    for hl in (45.0, 90.0, 180.0):
        cand = dict(best_cfg, half_life_days=hl)
        r = _eval_cv_config(grid_fcst, oct_nov_days, cand, stage="recency_half_life")
        records.append(r)
        if r["cv_mae"] < best_mae:
            best_mae = r["cv_mae"]
            best_cfg = dict(cand)

    # 3. Tune tree complexity (num_leaves / max_depth)
    for leaves, depth in ((15, 6), (31, 8), (63, -1)):
        cand = dict(best_cfg, num_leaves=leaves, max_depth=depth)
        r = _eval_cv_config(grid_fcst, oct_nov_days, cand, stage="tree_complexity")
        records.append(r)
        if r["cv_mae"] < best_mae:
            best_mae = r["cv_mae"]
            best_cfg = dict(cand)

    # 4. Tune lag set and history length
    for lag_set in (list(CORE_LAGS), list(EXTENDED_LAGS)):
        for hist_days in (None, 365):
            if lag_set == best_cfg["lag_set"] and hist_days == best_cfg["history_days"]:
                continue
            cand = dict(best_cfg, lag_set=lag_set, history_days=hist_days)
            r = _eval_cv_config(grid_fcst, oct_nov_days, cand, stage="lags_and_history")
            records.append(r)
            if r["cv_mae"] < best_mae:
                best_mae = r["cv_mae"]
                best_cfg = dict(cand)

    # Mark final after_tuning row
    final_res = _eval_cv_config(grid_fcst, oct_nov_days, best_cfg, stage="after_tuning")
    records.append(final_res)

    # Fit Blend weights on pre-test CV (Oct-Nov 2012)
    lgb_cv = rolling_forecast(
        lambda: LightGBMForecaster(
            objective=best_cfg["objective"],
            variant=best_cfg["variant"],
            half_life_days=best_cfg["half_life_days"],
            num_leaves=best_cfg["num_leaves"],
            max_depth=best_cfg["max_depth"],
            n_estimators=120,
            lag_set=best_cfg["lag_set"],
            history_days=best_cfg["history_days"],
            fit_quantiles=False,
            random_state=42,
        ),
        grid_fcst,
        oct_nov_days,
        weather_scenario="noisy_forecast",
        refit_every=14,
        forecast_table=grid_fcst,
    )["forecasts"]

    chr_cv = rolling_forecast(
        ChronosBoltForecaster,
        grid_fcst,
        oct_nov_days,
        weather_scenario="noisy_forecast",
        refit_every=1,
        forecast_table=grid_fcst,
    )["forecasts"]

    # Classify CV days into Normal vs Unusual for weight fitting
    unusual_days = set()
    for d in oct_nov_days:
        d_mid = pd.Timestamp(d)
        h = grid_fcst[grid_fcst["ts"] < d_mid]
        t = grid_fcst[grid_fcst["dteday"] == d].copy()
        t["temp"] = t["temp_fcst"]
        t["weathersit"] = t["weathersit_fcst"]
        if classify_day_reliability(h, t, "noisy_forecast")["is_unusual"]:
            unusual_days.add(d)

    obs_mask = lgb_cv["observed"].to_numpy(dtype=bool)
    norm_mask = obs_mask & (~lgb_cv["day"].isin(unusual_days).to_numpy())
    y_norm = lgb_cv.loc[norm_mask, "actual"].to_numpy(dtype=float)
    p_lgb_n = lgb_cv.loc[norm_mask, "pred"].to_numpy(dtype=float)
    p_chr_n = chr_cv.loc[norm_mask, "pred"].to_numpy(dtype=float)

    best_w_norm = 0.80
    best_blend_mae = float("inf")
    for w in np.linspace(0.50, 0.95, 10):
        mae_w = float(np.mean(np.abs(w * p_lgb_n + (1.0 - w) * p_chr_n - y_norm)))
        if mae_w < best_blend_mae:
            best_blend_mae = mae_w
            best_w_norm = float(round(w, 2))

    # Lower Chronos weight on unusual days (at least half the normal Chronos weight)
    w_unusual = float(round(min(0.95, 1.0 - 0.5 * (1.0 - best_w_norm)), 2))

    # Calibrate 80% LightGBM prediction intervals strictly on Oct-Nov CV (no test data)
    lgb_q_cv = rolling_forecast(
        lambda: LightGBMForecaster(
            objective=best_cfg["objective"],
            variant=best_cfg["variant"],
            half_life_days=best_cfg["half_life_days"],
            num_leaves=best_cfg["num_leaves"],
            max_depth=best_cfg["max_depth"],
            n_estimators=200,
            lag_set=best_cfg["lag_set"],
            history_days=best_cfg["history_days"],
            fit_quantiles=True,
            conformal_rel_pad=0.0,
            random_state=42,
        ),
        grid_fcst,
        oct_nov_days,
        weather_scenario="noisy_forecast",
        refit_every=14,
        forecast_table=grid_fcst,
    )["forecasts"]

    q_obs = lgb_q_cv[lgb_q_cv["observed"].astype(bool)]
    y_cv = q_obs["actual"].to_numpy(dtype=float)
    p_cv = q_obs["pred"].to_numpy(dtype=float)
    lo_cv = q_obs["lo"].to_numpy(dtype=float)
    hi_cv = q_obs["hi"].to_numpy(dtype=float)
    cv_uncal_cov = float(np.mean((y_cv >= lo_cv) & (y_cv <= hi_cv)))

    scale_cv = np.maximum(p_cv, 20.0)
    scores_cv = np.maximum(lo_cv - y_cv, y_cv - hi_cv) / scale_cv
    q_level = min(0.99, 0.80 * (1.0 + 1.0 / len(scores_cv)))
    conformal_rel_pad = float(round(max(0.03, float(np.quantile(scores_cv, q_level))), 4))
    lo_cal = np.clip(lo_cv - conformal_rel_pad * scale_cv, 0.0, None)
    hi_cal = hi_cv + conformal_rel_pad * scale_cv
    cv_cal_cov = float(np.mean((y_cv >= lo_cal) & (y_cv <= hi_cal)))

    df_out = pd.DataFrame([{k: v for k, v in r.items() if k != "_cfg"} for r in records])
    os.makedirs(Path(out_csv).parent, exist_ok=True)
    df_out.to_csv(out_csv, index=False)

    return {
        "tuning_table": df_out,
        "best_lgb_config": best_cfg,
        "before_cv_mae": base_res["cv_mae"],
        "after_cv_mae": final_res["cv_mae"],
        "blend_w_lgb_normal": best_w_norm,
        "blend_w_lgb_unusual": w_unusual,
        "conformal_rel_pad": conformal_rel_pad,
        "cv_uncalibrated_cov_80": round(cv_uncal_cov, 4),
        "cv_calibrated_cov_80": round(cv_cal_cov, 4),
        "total_tuning_runtime_sec": round(time.perf_counter() - t0, 2),
    }
