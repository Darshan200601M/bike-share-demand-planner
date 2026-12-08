"""Test-period evaluation across all models and weather scenarios (observed hours only)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.baseline import SeasonalLastWeekModel, rolling_forecast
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

SCENARIO_LABELS = {
    "no_weather": "no_weather",
    "noisy_forecast": "noisy_forecast (model selection)",
    "perfect_weather": "perfect_weather (not realistic)",
}


def _compute_metrics(df: pd.DataFrame) -> dict[str, Any]:
    obs = df[df["observed"].astype(bool)]
    if len(obs) == 0:
        return {"n_hours": 0, "mae": np.nan, "rmse": np.nan, "coverage_80": np.nan}
    y = obs["actual"].to_numpy(dtype=float)
    p = obs["pred"].to_numpy(dtype=float)
    err = p - y
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))

    lo = obs["lo"].to_numpy(dtype=float)
    hi = obs["hi"].to_numpy(dtype=float)
    valid_iv = (~np.isnan(lo)) & (~np.isnan(hi))
    if valid_iv.any():
        cov = float(np.mean((y[valid_iv] >= lo[valid_iv]) & (y[valid_iv] <= hi[valid_iv])))
    else:
        cov = np.nan
    return {
        "n_hours": int(len(obs)),
        "mae": round(mae, 3),
        "rmse": round(rmse, 3),
        "coverage_80": round(cov, 4) if not np.isnan(cov) else np.nan,
    }


def evaluate_all_models(
    grid_fcst: pd.DataFrame,
    test_days: list[str],
    best_lgb_cfg: dict[str, Any],
    blend_w_normal: float = 0.75,
    blend_w_unusual: float = 0.90,
    conformal_rel_pad: float = 0.0,
    out_comparison_csv: str | Path = "results/model_comparison.csv",
    out_forecasts_csv: str | Path = "results/forecasts.csv",
) -> dict[str, Any]:
    """Run 28-day rolling test evaluation across all models and 3 weather scenarios."""
    day_rel_by_scenario: dict[str, dict[str, dict[str, Any]]] = {}
    for scen in ("no_weather", "noisy_forecast", "perfect_weather"):
        day_rel_by_scenario[scen] = {}
        for d in test_days:
            d_mid = pd.Timestamp(d)
            h = grid_fcst[grid_fcst["ts"] < d_mid]
            t = grid_fcst[grid_fcst["dteday"] == d].copy()
            if scen == "noisy_forecast":
                t["temp"] = t["temp_fcst"]
                t["atemp"] = t["atemp_fcst"]
                t["hum"] = t["hum_fcst"]
                t["windspeed"] = t["windspeed_fcst"]
                t["weathersit"] = t["weathersit_fcst"]
            day_rel_by_scenario[scen][d] = classify_day_reliability(h, t, scen)

    lgb_kwargs = {
        "objective": best_lgb_cfg["objective"],
        "variant": best_lgb_cfg["variant"],
        "half_life_days": best_lgb_cfg["half_life_days"],
        "num_leaves": best_lgb_cfg["num_leaves"],
        "max_depth": best_lgb_cfg["max_depth"],
        "n_estimators": 350,
        "lag_set": best_lgb_cfg["lag_set"],
        "history_days": best_lgb_cfg["history_days"],
        "fit_quantiles": True,
        "conformal_rel_pad": conformal_rel_pad,
        "random_state": 42,
    }

    comparison_rows: list[dict[str, Any]] = []
    all_forecasts: list[pd.DataFrame] = []
    explanations_by_day: dict[str, dict[str, Any]] = {d: {} for d in test_days}
    uncal_lgb_bounds: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    noisy_chr_cache: dict[str, tuple[Any, pd.DataFrame]] = {}
    noisy_lgb_cache: dict[str, tuple[Any, pd.DataFrame, pd.DataFrame, pd.DataFrame]] = {}

    def _base_cb(day_str: str, model: Any, hist: pd.DataFrame, tgt: pd.DataFrame, pred_df: pd.DataFrame) -> None:
        explanations_by_day[day_str]["SeasonalBaseline"] = explain_baseline_day(
            model, pred_df, hist, tgt, "noisy_forecast"
        )

    def _chr_cb(day_str: str, model: Any, hist: pd.DataFrame, tgt: pd.DataFrame, pred_df: pd.DataFrame) -> None:
        explanations_by_day[day_str]["ChronosBolt"] = explain_chronos_day(
            model, pred_df, hist, tgt, "noisy_forecast"
        )
        noisy_chr_cache[day_str] = (dict(model.last_day_info), pred_df.copy())

    import time

    univariate_cache: dict[str, dict[str, Any]] = {
        "SeasonalBaseline": rolling_forecast(
            SeasonalLastWeekModel,
            grid_fcst,
            test_days,
            weather_scenario="noisy_forecast",
            refit_every=1,
            forecast_table=grid_fcst,
            on_day_predicted=_base_cb,
        ),
        "ChronosBolt": rolling_forecast(
            ChronosBoltForecaster,
            grid_fcst,
            test_days,
            weather_scenario="noisy_forecast",
            refit_every=1,
            forecast_table=grid_fcst,
            on_day_predicted=_chr_cb,
        ),
    }

    uncal_coverage_stats: dict[str, float] = {}

    for scen in ("no_weather", "noisy_forecast", "perfect_weather"):
        rel_map = day_rel_by_scenario[scen]
        scen_results: dict[str, tuple[pd.DataFrame, float]] = {}

        for m_name in ("SeasonalBaseline", "ChronosBolt"):
            res = univariate_cache[m_name]
            scen_results[m_name] = (res["forecasts"].copy(), res["runtime_sec"])

        scen_uncal_lo: list[np.ndarray] = []
        scen_uncal_hi: list[np.ndarray] = []
        explain_overhead = [0.0]

        def _lgb_cb(day_str: str, model: Any, hist: pd.DataFrame, tgt: pd.DataFrame, pred_df: pd.DataFrame) -> None:
            t_cb = time.perf_counter()
            if model.last_uncal_lo is not None and model.last_uncal_hi is not None:
                scen_uncal_lo.append(model.last_uncal_lo.copy())
                scen_uncal_hi.append(model.last_uncal_hi.copy())
            if scen == "noisy_forecast":
                exp_lgb = explain_lgbm_day(model, pred_df, hist, tgt, "noisy_forecast")
                explanations_by_day[day_str]["LightGBM"] = exp_lgb
                if model.last_uncal_lo is not None and model.last_uncal_hi is not None:
                    uncal_lgb_bounds[day_str] = (
                        model.last_uncal_lo.copy(),
                        model.last_uncal_hi.copy(),
                    )
                # Also build Blend explanation right here using exact LightGBM + Chronos models
                chr_info, chr_pred = noisy_chr_cache[day_str]
                w_lgb = blend_w_unusual if rel_map[day_str]["is_unusual"] else blend_w_normal
                w_chr = 1.0 - w_lgb
                blend_pred = pred_df.copy()
                blend_pred["pred"] = w_lgb * pred_df["pred"].to_numpy() + w_chr * chr_pred["pred"].to_numpy()
                blend_pred["lo"] = w_lgb * pred_df["lo"].to_numpy() + w_chr * chr_pred["lo"].to_numpy()
                blend_pred["hi"] = w_lgb * pred_df["hi"].to_numpy() + w_chr * chr_pred["hi"].to_numpy()

                proxy_bl = BlendForecaster(
                    lgb_weight_normal=blend_w_normal,
                    lgb_weight_unusual=blend_w_unusual,
                )
                proxy_bl.lgb_model = model
                proxy_chr = ChronosBoltForecaster()
                proxy_chr.last_day_info = chr_info
                proxy_bl.chronos_model = proxy_chr
                proxy_bl.last_lgb_pred_df = pred_df.copy()
                proxy_bl.last_chronos_pred_df = chr_pred.copy()
                proxy_bl.last_day_info = {**rel_map[day_str], "w_lgb": w_lgb, "w_chronos": w_chr}
                explanations_by_day[day_str]["Blend"] = explain_blend_day(
                    proxy_bl, blend_pred, hist, tgt, "noisy_forecast"
                )
            explain_overhead[0] += time.perf_counter() - t_cb

        lgb_res = rolling_forecast(
            lambda: LightGBMForecaster(**lgb_kwargs),
            grid_fcst,
            test_days,
            weather_scenario=scen,
            refit_every=1,
            forecast_table=grid_fcst,
            on_day_predicted=_lgb_cb,
        )
        lgb_forecast_rt = max(0.01, lgb_res["runtime_sec"] - explain_overhead[0])
        scen_results["LightGBM"] = (lgb_res["forecasts"].copy(), lgb_forecast_rt)

        # Track uncalibrated coverage for LightGBM in this scenario
        if scen_uncal_lo:
            lgb_fc_tmp = lgb_res["forecasts"]
            obs_m = lgb_fc_tmp["observed"].to_numpy(dtype=bool)
            y_all = lgb_fc_tmp["actual"].to_numpy(dtype=float)[obs_m]
            u_lo = np.concatenate(scen_uncal_lo)[obs_m]
            u_hi = np.concatenate(scen_uncal_hi)[obs_m]
            uncal_coverage_stats[f"LightGBM_{scen}"] = round(
                float(np.mean((y_all >= u_lo) & (y_all <= u_hi))), 4
            )

        lgb_fc, lgb_rt = scen_results["LightGBM"]
        chr_fc, chr_rt = scen_results["ChronosBolt"]
        w_vec = lgb_fc["day"].map(
            lambda d: blend_w_unusual if rel_map[d]["is_unusual"] else blend_w_normal
        ).to_numpy(dtype=float)
        blend_fc = lgb_fc.copy()
        blend_fc["pred"] = w_vec * lgb_fc["pred"].to_numpy() + (1.0 - w_vec) * chr_fc["pred"].to_numpy()
        blend_fc["lo"] = w_vec * lgb_fc["lo"].to_numpy() + (1.0 - w_vec) * chr_fc["lo"].to_numpy()
        blend_fc["hi"] = w_vec * lgb_fc["hi"].to_numpy() + (1.0 - w_vec) * chr_fc["hi"].to_numpy()
        scen_results["Blend"] = (blend_fc, round(lgb_rt + chr_rt, 2))

        if scen_uncal_lo:
            obs_m = blend_fc["observed"].to_numpy(dtype=bool)
            y_all = blend_fc["actual"].to_numpy(dtype=float)[obs_m]
            b_u_lo = (w_vec * np.concatenate(scen_uncal_lo) + (1.0 - w_vec) * chr_fc["lo"].to_numpy())[obs_m]
            b_u_hi = (w_vec * np.concatenate(scen_uncal_hi) + (1.0 - w_vec) * chr_fc["hi"].to_numpy())[obs_m]
            uncal_coverage_stats[f"Blend_{scen}"] = round(
                float(np.mean((y_all >= b_u_lo) & (y_all <= b_u_hi))), 4
            )

        for model_name in ("SeasonalBaseline", "LightGBM", "ChronosBolt", "Blend"):
            fc, rt = scen_results[model_name]
            fc = fc.copy()
            fc["model"] = model_name
            fc["weather_scenario"] = scen
            fc["scenario_label"] = SCENARIO_LABELS[scen]
            fc["is_unusual"] = fc["day"].map(lambda d: rel_map[d]["is_unusual"])
            fc["reliability"] = fc["day"].map(lambda d: rel_map[d]["reliability"])
            fc["reliability_reason"] = fc["day"].map(
                lambda d: rel_map[d]["reliability_reason"]
            )
            all_forecasts.append(fc)

            for split_name, sub in [
                ("All", fc),
                ("Normal", fc[~fc["is_unusual"]]),
                ("Unusual", fc[fc["is_unusual"]]),
            ]:
                m = _compute_metrics(sub)
                comparison_rows.append(
                    {
                        "model": model_name,
                        "weather_scenario": scen,
                        "scenario_label": SCENARIO_LABELS[scen],
                        "day_group": split_name,
                        "n_hours": m["n_hours"],
                        "mae": m["mae"],
                        "rmse": m["rmse"],
                        "coverage_80": m["coverage_80"],
                        "coverage_note": "n=28 days (noisy)" if not np.isnan(m["coverage_80"]) else "",
                        "runtime_sec": round(rt, 2),
                    }
                )

    comp_df = pd.DataFrame(comparison_rows)
    fc_df = pd.concat(all_forecasts, ignore_index=True)

    ordered_cols = [
        "ts",
        "day",
        "model",
        "pred",
        "actual",
        "lo",
        "hi",
        "weather_scenario",
        "scenario_label",
        "observed",
        "is_unusual",
        "reliability",
        "reliability_reason",
    ]
    fc_df = fc_df[ordered_cols]

    os.makedirs(Path(out_comparison_csv).parent, exist_ok=True)
    comp_df.to_csv(out_comparison_csv, index=False)
    fc_df.to_csv(out_forecasts_csv, index=False)

    return {
        "comparison": comp_df,
        "forecasts": fc_df,
        "day_reliability": day_rel_by_scenario["noisy_forecast"],
        "explanations_by_day": explanations_by_day,
        "uncalibrated_coverage": uncal_coverage_stats,
    }
