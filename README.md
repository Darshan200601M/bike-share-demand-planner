# Bike-Share Demand Planner

**Leakage-safe, explainable hourly demand forecasting for bike-share operations.**
Forecasts every hour of tomorrow, explains why in plain English, and turns the forecast into a rebalancing plan.

![Blend MAE](https://img.shields.io/badge/Blend%20MAE-28.95-0F766E)
![Baseline MAE](https://img.shields.io/badge/Weekly%20baseline%20MAE-62.88-94A3B8)
![Tests](https://img.shields.io/badge/tests-23%20passed-16A34A)
![Leakage](https://img.shields.io/badge/future%20leakage-none%20detected-16A34A)
![Stack](https://img.shields.io/badge/LightGBM%20%2B%20Chronos--Bolt-Streamlit-475569)

| | |
|---|---|
| **Technical write-up** | [WRITEUP.md](WRITEUP.md) |
| **Full benchmark and error analysis** | [RESULTS.md](RESULTS.md) |
| **Demo video** | [Phase 1.mp4 (Google Drive)](https://drive.google.com/file/d/1ntTfHFr7HM5MFrNL_gPRBeHoSyXnnUUe/view?usp=drive_link) |

---

## Highlights

| Metric (Dec 4–31, 2012, 670 observed hours) | Result |
|---|---|
| Blend MAE / RMSE | **28.945 / 48.343** rentals per hour |
| Weekly baseline MAE / RMSE | 62.876 / 110.183 |
| 80% range coverage | 82.5% overall (76.0% on unusual days) |
| Blend vs LightGBM alone | Wins on **19 of 28** days |
| Forecast stage runtime (Blend, 28 daily refits) | 78.77 s on CPU |

---

## Problem

An operator must decide the night before where to place bikes. This project forecasts all 24 hours of the next day from **11:00 PM the day before**, using only information that is really available at that moment, and reports how reliable each forecast is.

---

## Workflow

```mermaid
flowchart LR
    A["data/hour.csv<br/>17,379 rows"] --> B["Continuous 17,544 h clock<br/>165 gaps flagged"]
    W["Day-ahead weather<br/>simulated, seed 42"] --> C
    B --> C["Leakage-safe features<br/>every demand lag at least 24 h"]
    C --> D1["Seasonal baseline<br/>same hour last week"]
    C --> D2["LightGBM<br/>split Tweedie, q10/q90"]
    C --> D3["Chronos-Bolt<br/>504 h context"]
    D2 --> E["Blend<br/>regime-weighted"]
    D3 --> E
    E --> F["Conformal 80% range"]
    D2 --> G["TreeSHAP explanations<br/>plain-English drivers"]
    D1 --> H[("results/")]
    F --> H
    G --> H
    H --> I["Streamlit dashboard<br/>forecast, what-if, rebalancing plan"]
    T["23 tests<br/>data, leakage, explanations, app"] -.-> C
    T -.-> I
```

| Stage | Module | Output |
|---|---|---|
| 1. Data and leakage tests | `tests/` | `leakage_test.log` |
| 2. Hourly clock and weather simulation | `src/data.py` | continuous grid |
| 3. CV tuning and calibration (Oct–Nov 2012 only) | `src/tuning.py` | `tuning.csv`, blend weights, conformal pad |
| 4. 28-day rolling evaluation and explanations | `src/evaluate.py`, `src/explain.py` | `forecasts.csv`, `model_comparison.csv`, `explanations.json` |
| 5. Explanation audit | `src/validate_explanations.py` | `explanation_checks.csv` |
| 6. Dispatch recommendations | `src/recommend.py` | `recommendations.json` |
| 7. Planner bundle and runtime log | `src/planner.py` | `final_planner_bundle.pkl`, `runtime.log` |

### What the forecast may and may not use

```mermaid
flowchart LR
    subgraph known["Known at D-1 23:00"]
        K1["Demand history up to D-1 23:00"]
        K2["Calendar and holidays for day D"]
        K3["Day-ahead weather forecast for day D"]
    end
    subgraph never["Never used"]
        X1["Day D actual rentals"]
        X2["Any lag shorter than 24 h"]
        X3["Actual day D weather"]
    end
    known --> M["Model"] --> O["24 hourly forecasts for day D"]
    style never fill:#FEE2E2,stroke:#EF4444
    style known fill:#DCFCE7,stroke:#16A34A
```

Weather scenarios:

| Scenario | Description | Use |
|---|---|---|
| `no_weather` | Target-day weather removed | Weather-free benchmark |
| `noisy_forecast` | Simulated day-ahead forecast (AR(1) noise, `seed=42`) | **Headline result** |
| `perfect_weather` | Actual target-day weather | Upper bound only, never used for selection |

### How the Blend chooses its weights

```mermaid
flowchart TD
    S["Target day D"] --> R{"Unusual day?<br/>holiday, Dec 24-26, 3+ rain hours,<br/>min temp under 4 C, abnormal yesterday"}
    R -- "No" --> N["70% LightGBM + 30% Chronos-Bolt"]
    R -- "Yes" --> U["85% LightGBM + 15% Chronos-Bolt"]
    N --> B["Blend forecast"]
    U --> B
```

Chronos-Bolt is smooth on normal days but cannot see storms or holidays, so it gets less weight on unusual days. The weights were fitted on Oct–Nov 2012 only, never on the test month.

---

## Results

All forecasts for target day D are issued from origin D−1 23:00. Scored on the 670 observed hours of Dec 4–31, 2012.

| Model | Scenario | MAE | RMSE | 80% coverage | Runtime (s) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| SeasonalBaseline | `no_weather` | 62.876 | 110.183 | n/a | 0.82 |
| LightGBM | `no_weather` | 36.864 | 65.350 | 72.7% | 71.22 |
| ChronosBolt | `no_weather` | 36.256 | 57.781 | 79.6% | 1.50 |
| **Blend** | `no_weather` | **34.168** | **60.313** | 77.2% | 72.72 |
| SeasonalBaseline | `noisy_forecast` *(headline)* | 62.876 | 110.183 | n/a | 0.82 |
| LightGBM | `noisy_forecast` *(headline)* | 30.836 | 51.696 | 79.1% | 77.27 |
| ChronosBolt | `noisy_forecast` *(headline)* | 36.256 | 57.781 | 79.6% | 1.50 |
| **Blend (0.70 / 0.85)** | `noisy_forecast` *(headline)* | **28.945** | **48.343** | **82.5%** | 78.77 |

> **Upper bound (`perfect_weather`, not realistic):** Blend reaches 28.548 MAE / 47.005 RMSE (LightGBM 30.461, ChronosBolt 36.256, SeasonalBaseline 62.876). It is never used for model selection.

**Why Blend won.** It beats LightGBM alone on 19 of 28 test days (mean −1.881 MAE), is more accurate on both normal days (28.48 vs 31.13 MAE) and unusual days (29.68 vs 30.38 MAE), adds only 1.50 s of Chronos-Bolt inference, lifts 80% coverage to 82.54%, and keeps LightGBM's TreeSHAP explanations.

---

## Dashboard

A single-screen, light-theme operator dashboard ([app.py](app.py), [.streamlit/config.toml](.streamlit/config.toml)) with a fixed top bar: forecast date, model, and a plain-English confidence pill.

| View | What it shows |
|---|---|
| **Forecast** | 6 KPI cards; 24-hour chart with forecast, actual, 80% range, typical day and peak markers #1–#3; **What-if** (rain, +8°C, holiday) with a direction-agreement check; **Why this forecast** driver bars and peak breakdowns; **Rebalancing plan** with CSV export |
| **Model comparison** | Best-model summary, MAE / RMSE / runtime charts, normal vs unusual MAE, full metric table |
| **Validation & audit** | Leakage test, explanation faithfulness (98% average what-if agreement, ~1e-14 additivity error), runtime vs the 600 s limit, plain-language check (0 raw column names), limitations, raw leakage log |

Rebalancing plan: peak-hour **Bikes to have ready** (upper 80% bound, plus a 15% buffer on low-confidence days), **Stage bikes by** deadline, peak buffer total, and action plan.

---

## Explainability

- **Exact TreeSHAP** on the fitted LightGBM models, converted to rental counts so the drivers add up to the forecast gap with zero residual.
- **Seven plain-English concepts** plus "other factors": time-of-day pattern, calendar/holiday, recent demand, temperature, weather conditions, humidity/wind, long-term trend. No raw column names reach the user.
- **Model-specific explanations.** Switching the model rewrites the explanation. For Blend, the Chronos-Bolt contribution is shown as its own pattern adjustment.

---

## Repository structure

```text
.
├── .streamlit/config.toml       # Locked light-theme configuration
├── app.py                       # Single-screen Streamlit + Plotly operator dashboard
├── run_all.py                   # End-to-end training, tuning, evaluation and export (--skip-tuning)
├── requirements.txt             # Pinned runtime and test dependencies
├── README.md                    # Project overview, setup and results
├── WRITEUP.md                   # Technical architecture, calibration and validation
├── RESULTS.md                   # Benchmark tables, CV tuning and worst-day analysis
├── data/
│   └── hour.csv                 # UCI Bike Sharing hourly dataset (2011-2012)
├── src/
│   ├── data.py                  # 17,544-hour clock and day-ahead weather simulator
│   ├── features.py              # Lags of at least 24 h and rolling features (NaN on outages)
│   ├── baseline.py              # Seasonal Naive baseline and leakage-safe rolling harness
│   ├── models.py                # LightGBM, ChronosBolt (504 h), Blend and regime rules
│   ├── tuning.py                # Oct-Nov CV tuning, blend weights, conformal calibration
│   ├── evaluate.py              # 28-day multi-scenario evaluation and explanation export
│   ├── explain.py               # Count-space TreeSHAP explanations and Blend reconciliation
│   ├── validate_explanations.py # Additivity, what-if direction and raw-name checks
│   ├── recommend.py             # Bike pre-positioning and dispatch recommendations
│   └── planner.py               # Planner bundle loader and next-day forecast helpers
├── tests/                       # 23 tests (data, leakage, explanations, planner, app)
└── results/                     # Precomputed forecasts, tuning, explanations, metrics and audit logs
```

---

## Quickstart

### 1. Install

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

macOS / Linux: `python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt`

> On the first backend run, `amazon/chronos-bolt-small` is downloaded from Hugging Face (internet needed once, cached afterwards).

### 2. Launch the dashboard

All `results/` files are precomputed, so the dashboard opens immediately with no training:

```powershell
.venv\Scripts\python.exe -m streamlit run app.py
```

### 3. Rebuild the backend (optional)

```powershell
.venv\Scripts\python.exe run_all.py
# or reuse saved tuning and calibration:
.venv\Scripts\python.exe run_all.py --skip-tuning
```

| Run | Time on CPU |
|---|---|
| Full `run_all.py` | about 8–10 min (610.61 s in `results/runtime.log`) |
| `--skip-tuning` | about 7–8.5 min |
| 28-day forecasting stage (all 3 scenarios) | 209.30 s |
| Blend, `noisy_forecast` | 78.77 s |

The 10-minute constraint applies to the 28-day forecasting stage.

### 4. Run the tests

```powershell
.venv\Scripts\python.exe -m pytest tests/ -v
```

| File | Tests | Checks |
|---|---:|---|
| `test_data.py` | 3 | Schema, continuous grid, chronological splits |
| `test_leakage.py` | 10 | Corrupting future rows leaves predictions bit-identical; lags of at least 24 h; Chronos context ends at D−1 23:00 |
| `test_explanations.py` | 3 | Explanation totals match forecasts across 28 days × 4 models |
| `test_planner.py` | 5 | Planner isolation, diurnal curve, upload validation |
| `test_app.py` | 2 | Every date and model, what-if and navigation |

---

## Key outputs (`results/`)

| File | Contents |
|---|---|
| `model_comparison.csv` | MAE, RMSE, calibrated 80% coverage and runtime per model and scenario |
| `tuning.csv` | Oct–Nov 2012 CV configurations (45.01 → 42.18 CV MAE) |
| `forecasts.csv` | Hourly test predictions (`ts, day, model, pred, actual, lo, hi`) and reliability flags |
| `explanations.json` | Day-level and top-3 peak-hour drivers for 28 days × 4 models |
| `recommendations.json` | Staging deadlines and buffer notes per day |
| `summary_metrics.json` | CV, calibration and TreeSHAP precision metrics |
| `explanation_checks.csv` | What-if direction, additivity errors and raw-name audit (0 violations) |
| `final_planner_bundle.pkl` | End-of-2012 planner bundle (`src/planner.py`) |
| `leakage_test.log`, `runtime.log` | Leakage test transcript and per-stage CPU timings |

---

## Known limitations

- **Simulated day-ahead weather.** `data/hour.csv` has no forecast archive, so `noisy_forecast` uses fixed, pre-test AR(1) noise (`phi=0.85`, `seed=42`). `no_weather` and `perfect_weather` bound this assumption.
- **Unusual-day coverage and one small test window (28 days).** Blend reaches 82.5% coverage overall but 76.0% on unusual days. The 15% low-confidence rebalancing buffer is the mitigation.
- **Manual Dec 24–26 rules.** They cannot catch unflagged shifts (Dec 8, Dec 22, Dec 31).
- **Chronos pretraining overlap.** `chronos-bolt-small` may have seen the public UCI Bike Sharing series. This is disclosed, and LightGBM, trained from scratch, is the primary model.
- **Explanations are not causal.** They show what the model uses, not true causes.

---

## Data and author

- **Data:** UCI Bike Sharing dataset (Capital Bikeshare, 2011–2012).
- **Author:** Darshan ([@Darshan200601M](https://github.com/Darshan200601M)).
