# Bike-Share Demand Planner

Leakage-safe, explainable hourly bike-share demand forecasting pipeline and Light-Theme Streamlit operator dashboard built on the UCI Bike Sharing dataset (`data/hour.csv`, 2011–2012).

- **Technical Writeup:** [WRITEUP.md](WRITEUP.md)
- **Full Benchmark & Error Analysis:** [RESULTS.md](RESULTS.md)
- **Demo Video Walkthrough:** [Phase 1.mp4 (Google Drive)](https://drive.google.com/file/d/1ntTfHFr7HM5MFrNL_gPRBeHoSyXnnUUe/view?usp=drive_link)

---

## Key Test Results (`2012-12-04` to `2012-12-31`, `670` Observed Hours)

All forecasts for target day $D$ are issued strictly from origin **$D-1$ 11:00 PM (`23:00`)** using `>= 24h` demand lags and simulated day-ahead weather (`noisy_forecast`, `seed=42`) or no weather (`no_weather`):

| Model | Scenario | MAE | RMSE | 80% Coverage | Runtime (s) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| SeasonalBaseline | `no_weather` | 62.876 | 110.183 | n/a | 0.82 |
| LightGBM | `no_weather` | 36.864 | 65.350 | 72.7% | 71.22 |
| ChronosBolt | `no_weather` | 36.256 | 57.781 | 79.6% | 1.50 |
| **Blend** | `no_weather` | **34.168** | **60.313** | 77.2% | 72.72 |
| SeasonalBaseline | `noisy_forecast` *(headline)* | 62.876 | 110.183 | n/a | 0.82 |
| LightGBM | `noisy_forecast` *(headline)* | 30.836 | 51.696 | 79.1% | 77.27 |
| ChronosBolt | `noisy_forecast` *(headline)* | 36.256 | 57.781 | 79.6% | 1.50 |
| **Blend (`0.70 / 0.85`)** | `noisy_forecast` *(headline)* | **28.945** | **48.343** | **82.5%** | 78.77 |

> **Upper bound (`perfect_weather`, not realistic — uses actual target-day weather):** `Blend` reaches `28.548` MAE / `47.005` RMSE (`LightGBM` `30.461`, `ChronosBolt` `36.256`, `SeasonalBaseline` `62.876`). Never used for model selection.

**Why `Blend` won:** Beats `LightGBM` alone on **19 of 28** test days (mean `-1.881` MAE), improves accuracy on both Normal (`28.48` vs `31.13` MAE) and Unusual (`29.68` vs `30.38` MAE) days while adding only **`1.50s`** of `ChronosBolt` inference (`78.77s` total on CPU), lifts empirical 80% coverage to **`82.54%`**, and preserves LightGBM's TreeSHAP explanations.

---

## Dashboard Overview ([app.py](app.py))

Configured with a locked **Light Theme** ([.streamlit/config.toml](.streamlit/config.toml)) and a fixed top navigation bar (`Forecast date`, `Model`, plain-English `Normal confidence` / `Low confidence` pill, and `Forecast` | `Model comparison` | `Validation & audit` buttons):

- **`Forecast`:**
  - **6 KPI Cards:** Daily `Forecast total`, `Busiest hour` (12-hour AM/PM), `This day: avg error`, `Model avg error (MAE)`, `Big-miss error (RMSE)`, and `Error vs baseline`.
  - **24-Hour Curve:** Forecast, CV-calibrated `80% range`, `Typical day` curve, `Actual` counts, and Top-3 Peak markers (`#1`–`#3`).
  - **`What-if` Counterfactuals:** Interactive `Rain`, `Temp +8°C`, and `Holiday` toggles showing impact and direction agreement (zero change for weather-blind `SeasonalBaseline` and `ChronosBolt`).
  - **`Why this forecast`:** Plain-English daily summary, additive driver bar chart (MVT-mapped Tweedie TreeSHAP), and nested AM/PM Peak 1–3 breakdowns.
  - **`Rebalancing plan`:** Peak-hour `Bikes to have ready` (upper 80% bound plus extra `+15%` buffer on `Low confidence` days), `Stage bikes by` deadline, `Peak buffer total`, `Action plan`, and one-click CSV export.
- **`Model comparison`:** `Best overall model` summary, MAE/RMSE/Runtime bar charts, Normal vs. Unusual MAE comparison, and full metric table.
- **`Validation & audit`:** Leakage test pass status, explanation faithfulness (`98%` average counterfactual agreement, `~1e-14` raw TreeSHAP additivity error), runtime check (`79s` vs `600s` limit), plain-language regex guard (`0` raw column leaks), limitations, and expandable `results/leakage_test.log`.

---

## Repository Structure

```text
.
├── .streamlit/config.toml       # Locked Light-Theme configuration & palette
├── app.py                       # Single-screen Light-Theme Streamlit + Plotly operator dashboard
├── run_all.py                   # End-to-end training, CV tuning, evaluation & export CLI (--skip-tuning)
├── requirements.txt             # Pinned runtime & test dependencies
├── README.md                    # Project overview, setup, run instructions & results summary
├── WRITEUP.md                   # Concise technical architecture, calibration & validation writeup
├── RESULTS.md                   # Detailed benchmark tables, CV tuning & worst-day error analysis
├── data/
│   └── hour.csv                 # UCI Bike Sharing hourly dataset (2011–2012)
├── src/
│   ├── data.py                  # Continuous 17,544-hour clock reconstruction & day-ahead weather simulator
│   ├── features.py              # Strictly >= 24h lag & rolling feature engineering (NaN on outages)
│   ├── baseline.py              # Seasonal Naive baseline & leakage-safe rolling forecast harness
│   ├── models.py                # LightGBM (split Tweedie + q10/q90), ChronosBolt (504h), Blend & regime rules
│   ├── tuning.py                # Oct–Nov 2012 CV tuning, blend weight fit & split-conformal calibration
│   ├── evaluate.py              # 28-day multi-scenario evaluation & explanation export
│   ├── explain.py               # MVT-Jacobian TreeSHAP count explanations & Blend reconciliation
│   ├── validate_explanations.py # Additivity, counterfactual flip & regex-guard checks
│   ├── recommend.py             # Daily bike pre-positioning & dispatch recommendations
│   └── planner.py               # Saved final planner bundle loader & next-day forecast helpers
├── tests/
│   ├── test_data.py             # 3 data schema, continuous grid & split checks
│   ├── test_leakage.py          # 10 future-poisoning, >= 24h lag, NaN outage & context-cutoff checks
│   ├── test_explanations.py     # 3 explanation total & driver additivity checks
│   ├── test_planner.py          # 5 planner isolation, diurnal curve & upload validation checks
│   └── test_app.py              # 2 Streamlit AppTest UI & all-dates/models smoke tests
└── results/                     # Precomputed forecasts, CV tuning, explanations, metrics & audit logs
```

---

## Quickstart & Commands

### 1. Environment Setup
```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```
*(Or on macOS/Linux: `python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt`.)*

> **Note:** On first backend run, `ChronosBoltForecaster` downloads `amazon/chronos-bolt-small` from Hugging Face (internet required once; cached locally afterward, and `HF_HUB_OFFLINE=1` is auto-enabled once cached).

### 2. Launch the Dashboard (Immediate)
All `results/` artifacts are precomputed, so the Streamlit dashboard opens immediately with zero training at launch:
```powershell
.venv\Scripts\python.exe -m streamlit run app.py
```

### 3. Reproduce the Backend Pipeline (`run_all.py`)
Recomputes CV tuning, conformal calibration (`conformal_rel_pad=0.082`), 28-day test evaluation (`Blend` weights `0.70` Normal / `0.85` Unusual), explanations, and `results/final_planner_bundle.pkl`:
- **Full run:** ~**8–10 minutes** on CPU (`610.61s` / `10.18 min` in [results/runtime.log](results/runtime.log)).
- **Skip-tuning run (`--skip-tuning`):** ~**7–8.5 minutes** (reuses saved `results/tuning.csv`, blend weights, and conformal pad, skipping the `98.52s` CV tuning stage).
- **10-minute constraint:** applies to the **28-day forecasting stage**, which takes **209.30s (~3.5 min)** across all three scenarios (`78.77s` for `Blend` on `noisy_forecast`).
```powershell
.venv\Scripts\python.exe run_all.py
# Or reuse saved CV tuning & calibration:
.venv\Scripts\python.exe run_all.py --skip-tuning
```

### 4. Run All Tests (`3 data and 10 leakage tests; 23 tests overall`)
```powershell
.venv\Scripts\python.exe -m pytest tests/ -v
```

---

## Key Outputs (`results/`)
- `results/model_comparison.csv`: MAE, RMSE, CV-calibrated 80% coverage, and runtime per model and scenario.
- `results/tuning.csv`: Rolling-origin Oct–Nov 2012 CV configurations (`45.01 -> 42.18` CV MAE).
- `results/forecasts.csv`: Hourly test predictions (`ts, day, model, pred, actual, lo, hi`) and reliability flags.
- `results/explanations.json`: Day-level and top-3 peak-hour drivers for all 28 test days × 4 models.
- `results/recommendations.json`: Daily operational staging deadlines and bike-buffer dispatch notes.
- `results/summary_metrics.json`: Precomputed CV, calibration, and raw TreeSHAP precision metrics.
- `results/explanation_checks.csv`: Counterfactual flip sensitivity, additivity errors, and regex-guard audit (`0` violations).
- `results/final_planner_bundle.pkl`: End-of-2012 planner bundle (`src/planner.py`).
- `results/leakage_test.log` & `results/runtime.log`: Full leakage pytest transcript and per-stage CPU timings.

---

## Known Limitations
- **Simulated day-ahead weather:** `data/hour.csv` contains no historical forecast archive, so `noisy_forecast` uses fixed pre-test AR(1) noise (`phi=0.85`, `seed=42`); `no_weather` and `perfect_weather` bound this assumption.
- **Unusual-day coverage & test sample size (`n = 28` days):** `Blend` reaches `82.5%` overall 80% coverage (`noisy_forecast`), dropping to `76.0%` on Unusual days; mitigated operationally via `+15%` low-confidence rebalancing buffers.
- **Manual Dec 24–26 closure rules & Chronos overlap:** Single-year Dec 24–26 flags cannot capture unflagged anomalies (`Dec 8`, `Dec 22`, `Dec 31`), and `chronos-bolt-small` may have pretraining overlap with public UCI Bike Sharing series.
