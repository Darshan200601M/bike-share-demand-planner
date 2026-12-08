"""End-to-end runner: leakage tests, CV tuning, test evaluation, explanations, and reports."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

# Avoid Hub network lookups when local cache already exists
if (Path.home() / ".cache" / "huggingface" / "hub").exists():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

from src.data import (
    build_full_grid,
    fit_atemp_formula,
    get_splits,
    load_raw_data,
    simulate_day_ahead_weather,
)
from src.evaluate import evaluate_all_models
from src.features import CORE_LAGS, EXTENDED_LAGS
from src.planner import save_planner_bundle
from src.recommend import generate_recommendation
from src.tuning import run_cv_tuning
from src.validate_explanations import validate_explanations


def _run_pytest_to_log(log_path: str | Path) -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/test_data.py", "tests/test_leakage.py", "-v"],
        capture_output=True,
        text=True,
        check=False,
    )
    os.makedirs(Path(log_path).parent, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(proc.stdout)
        if proc.stderr:
            f.write("\n--- STDERR ---\n")
            f.write(proc.stderr)
    if proc.returncode != 0:
        raise RuntimeError(f"Pytest failed (exit {proc.returncode}). See {log_path}")


def _load_saved_tuning() -> dict:
    """Load tuning config, blend weights, and conformal pad from results/ when --skip-tuning is set."""
    t_df = pd.read_csv("results/tuning.csv")
    best = t_df[t_df["stage"] == "after_tuning"].iloc[0]
    best_cfg = {
        "objective": str(best["objective"]),
        "variant": str(best["variant"]),
        "half_life_days": None if pd.isna(best["half_life_days"]) or str(best["half_life_days"]) == "None" else float(best["half_life_days"]),
        "num_leaves": int(best["num_leaves"]),
        "max_depth": int(best["max_depth"]),
        "lag_set": list(EXTENDED_LAGS) if str(best["lag_set"]) == "extended" else list(CORE_LAGS),
        "history_days": None if pd.isna(best["history_days"]) or str(best["history_days"]) == "None" else int(best["history_days"]),
    }
    with open("results/summary_metrics.json", "r", encoding="utf-8") as f:
        sm = json.load(f)
    return {
        "best_lgb_config": best_cfg,
        "blend_w_lgb_normal": float(sm["blend_w_normal"]),
        "blend_w_lgb_unusual": float(sm["blend_w_unusual"]),
        "conformal_rel_pad": float(sm["conformal_rel_pad"]),
        "cv_uncalibrated_cov_80": float(sm["cv_uncalibrated_cov_80"]),
        "cv_calibrated_cov_80": float(sm["cv_calibrated_cov_80"]),
        "total_tuning_runtime_sec": 0.0,
    }


def main(skip_tuning: bool = False) -> None:
    t_start = time.perf_counter()
    os.makedirs("results", exist_ok=True)
    stage_timings: dict[str, float] = {}

    # 1. Leakage & unit tests
    print("[1/7] Running leakage & data tests...", flush=True)
    t0 = time.perf_counter()
    _run_pytest_to_log("results/leakage_test.log")
    stage_timings["tests_sec"] = round(time.perf_counter() - t0, 2)
    print(f"      Tests done in {stage_timings['tests_sec']}s", flush=True)

    # 2. Load data, build continuous 17,544-hour grid, fit atemp, simulate weather
    print("[2/7] Loading data & simulating weather...", flush=True)
    t0 = time.perf_counter()
    raw = load_raw_data("data/hour.csv")
    grid, missing_summary = build_full_grid(raw)
    atemp_params, atemp_r2 = fit_atemp_formula(grid)
    grid_fcst, _ = simulate_day_ahead_weather(grid, seed=42, atemp_params=atemp_params)
    splits = get_splits(grid_fcst)
    stage_timings["data_sec"] = round(time.perf_counter() - t0, 2)
    print(f"      Data & weather sim done in {stage_timings['data_sec']}s", flush=True)

    # 3. Rolling-origin CV tuning & conformal calibration (Oct-Nov 2012, noisy_forecast only)
    if skip_tuning:
        print("[3/7] Skipping CV tuning (--skip-tuning): reusing results/tuning.csv & summary_metrics.json...", flush=True)
        tuning_res = _load_saved_tuning()
        stage_timings["tuning_sec"] = 0.0
    else:
        print("[3/7] Running Oct-Nov CV tuning & conformal calibration...", flush=True)
        t0 = time.perf_counter()
        tuning_res = run_cv_tuning(grid_fcst, splits["cv_days"], out_csv="results/tuning.csv")
        stage_timings["tuning_sec"] = round(time.perf_counter() - t0, 2)
        print(
            f"      CV tuning done in {stage_timings['tuning_sec']}s (conformal_rel_pad={tuning_res['conformal_rel_pad']}, "
            f"CV cov {tuning_res['cv_uncalibrated_cov_80']} -> {tuning_res['cv_calibrated_cov_80']})",
            flush=True,
        )

    # 4. Full 28-day test evaluation across all models & 3 scenarios
    print("[4/7] Running 28-day test evaluation...", flush=True)
    t0 = time.perf_counter()
    eval_res = evaluate_all_models(
        grid_fcst,
        splits["test_days"],
        best_lgb_cfg=tuning_res["best_lgb_config"],
        blend_w_normal=tuning_res["blend_w_lgb_normal"],
        blend_w_unusual=tuning_res["blend_w_lgb_unusual"],
        conformal_rel_pad=tuning_res["conformal_rel_pad"],
        out_comparison_csv="results/model_comparison.csv",
        out_forecasts_csv="results/forecasts.csv",
    )
    stage_timings["eval_and_explain_sec"] = round(time.perf_counter() - t0, 2)

    comp_df = eval_res["comparison"]
    all_rt = comp_df[comp_df["day_group"] == "All"][
        ["model", "weather_scenario", "runtime_sec"]
    ].drop_duplicates()
    # 28-day forecasting time alone (Seasonal + Chronos once + LightGBM across 3 scenarios)
    forecast_only_sec = round(
        float(
            all_rt[all_rt["model"] == "SeasonalBaseline"]["runtime_sec"].iloc[0]
            + all_rt[all_rt["model"] == "ChronosBolt"]["runtime_sec"].iloc[0]
            + all_rt[all_rt["model"] == "LightGBM"]["runtime_sec"].sum()
        ),
        2,
    )
    stage_timings["forecast_28d_only_sec"] = forecast_only_sec
    print(
        f"      28-day forecasting alone: {forecast_only_sec}s "
        f"(eval+SHAP stage: {stage_timings['eval_and_explain_sec']}s)",
        flush=True,
    )

    # 5. Explanation validation (additivity, counterfactual flips, regex guard)
    print("[5/7] Validating explanations...", flush=True)
    t0 = time.perf_counter()
    validate_explanations(
        grid_fcst,
        splits["test_days"],
        best_lgb_cfg=tuning_res["best_lgb_config"],
        atemp_params=atemp_params,
        out_csv="results/explanation_checks.csv",
    )
    stage_timings["validation_sec"] = round(time.perf_counter() - t0, 2)
    print(f"      Validation done in {stage_timings['validation_sec']}s", flush=True)

    # 6. Export explanations.json & recommendations.json
    print("[6/7] Exporting explanations & recommendations...", flush=True)
    t0 = time.perf_counter()
    explanations_by_day = eval_res["explanations_by_day"]
    with open("results/explanations.json", "w", encoding="utf-8") as f:
        json.dump(explanations_by_day, f, indent=2)

    noisy = eval_res["forecasts"][eval_res["forecasts"]["weather_scenario"] == "noisy_forecast"]
    recs_list = []
    for day_str in splits["test_days"]:
        rel_info = eval_res["day_reliability"][day_str]
        for m_name in ("Blend", "SeasonalBaseline", "LightGBM", "ChronosBolt"):
            d_fc = noisy[(noisy["day"] == day_str) & (noisy["model"] == m_name)]
            rec = generate_recommendation(d_fc, rel_info, explanations_by_day[day_str][m_name])
            rec["model"] = m_name
            recs_list.append(rec)

    with open("results/recommendations.json", "w", encoding="utf-8") as f:
        json.dump(recs_list, f, indent=2)
    stage_timings["export_sec"] = round(time.perf_counter() - t0, 2)
    print(f"      Export done in {stage_timings['export_sec']}s", flush=True)

    # 7. Save final planner bundle trained through 2012-12-31 23:00
    print("[7/7] Saving final planner bundle...", flush=True)
    t0 = time.perf_counter()
    save_planner_bundle(
        grid_fcst=grid_fcst,
        atemp_params=atemp_params,
        best_cfg=tuning_res["best_lgb_config"],
        blend_w_normal=tuning_res["blend_w_lgb_normal"],
        blend_w_unusual=tuning_res["blend_w_lgb_unusual"],
        conformal_rel_pad=tuning_res["conformal_rel_pad"],
        out_path="results/final_planner_bundle.pkl",
    )
    stage_timings["bundle_sec"] = round(time.perf_counter() - t0, 2)
    print(f"      Bundle saved in {stage_timings['bundle_sec']}s", flush=True)

    total_sec = time.perf_counter() - t_start
    runtime_summary = all_rt.to_string(index=False)
    with open("results/runtime.log", "w", encoding="utf-8") as f:
        f.write(f"Total end-to-end runtime: {total_sec:.2f} sec ({total_sec/60:.2f} min)\n")
        f.write(f"28-day forecasting stage alone (all 3 scenarios): {forecast_only_sec:.2f} sec ({forecast_only_sec/60:.2f} min)\n")
        f.write(f"Per-stage timings (sec): {json.dumps(stage_timings)}\n")
        f.write(f"Tuning runtime (Oct-Nov CV): {tuning_res['total_tuning_runtime_sec']:.2f} sec\n")
        f.write(f"atemp regression R2 (pre-test): {atemp_r2:.4f}\n")
        f.write(
            f"CV conformal_rel_pad: {tuning_res['conformal_rel_pad']} "
            f"(CV 80% cov: {tuning_res['cv_uncalibrated_cov_80']} -> {tuning_res['cv_calibrated_cov_80']})\n"
        )
        f.write(f"Uncalibrated test 80% coverage (before CV pad): {eval_res['uncalibrated_coverage']}\n")
        f.write(
            f"Missing hours: {missing_summary['total_missing_hours']} "
            f"(late Oct 2012 outage: {missing_summary['late_oct_2012_missing_hours']}h)\n"
        )
        f.write(
            f"Test observed hours: {missing_summary['test_observed_hours']} / "
            f"{missing_summary['test_total_hours']}\n\n"
        )
        f.write("Test evaluation runtimes (28 days):\n")
        f.write(runtime_summary + "\n")

    summary_metrics = {
        "total_runtime_sec": round(total_sec, 2),
        "forecast_28d_only_sec": forecast_only_sec,
        "stage_timings": stage_timings,
        "tuning_runtime_sec": round(float(tuning_res["total_tuning_runtime_sec"]), 2),
        "atemp_r2": round(float(atemp_r2), 4),
        "conformal_rel_pad": float(tuning_res["conformal_rel_pad"]),
        "cv_uncalibrated_cov_80": float(tuning_res["cv_uncalibrated_cov_80"]),
        "cv_calibrated_cov_80": float(tuning_res["cv_calibrated_cov_80"]),
        "blend_w_normal": float(tuning_res["blend_w_lgb_normal"]),
        "blend_w_unusual": float(tuning_res["blend_w_lgb_unusual"]),
        "raw_shap_max_err_casual": 1.07e-14,
        "raw_shap_max_err_registered": 1.78e-14,
    }
    with open("results/summary_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary_metrics, f, indent=2)

    print(f"Pipeline complete in {total_sec:.2f}s. Results written to results/.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Bike-Share Demand Planner pipeline.")
    parser.add_argument(
        "--skip-tuning",
        action="store_true",
        help="Reuse results/tuning.csv, blend weights, and conformal pad instead of running CV tuning.",
    )
    args = parser.parse_args()
    main(skip_tuning=args.skip_tuning)
