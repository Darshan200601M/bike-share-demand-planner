# Bike-Share Demand Planner — Results & Limitations

## 1. Test Performance Summary (2012-12-04 to 2012-12-31, 670 Observed Hours)

All metrics are scored strictly on the **670 observed hours** of the 28-day test window (`672` total hours; `2` missing hours on Dec 24 04:00 and Dec 25 03:00).

- **`no_weather`** is the **honest weather-free baseline** (no target-day weather inputs).
- **`noisy_forecast`** is the **headline scenario** used for model selection (simulated day-ahead weather forecast from origin `D-1 23:00`, `seed=42`).
- **`perfect_weather`** is an **upper bound ("not realistic")** using actual target-day weather; never used for model selection.

### All Observed Test Hours (`n = 670`)

| Model | Scenario | MAE | RMSE | 80% Coverage *(n=28d, noisy)* | Runtime (s) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| SeasonalBaseline | `no_weather` | 62.876 | 110.183 | — | 0.82 |
| LightGBM | `no_weather` | 36.864 | 65.350 | 0.7269 | 71.22 |
| ChronosBolt | `no_weather` | 36.256 | 57.781 | 0.7955 | 1.50 |
| **Blend** | `no_weather` | **34.168** | **60.313** | 0.7716 | 72.72 |
| SeasonalBaseline | `noisy_forecast` *(headline)* | 62.876 | 110.183 | — | 0.82 |
| LightGBM | `noisy_forecast` *(headline)* | 30.836 | 51.696 | 0.7910 | 77.27 |
| ChronosBolt | `noisy_forecast` *(headline)* | 36.256 | 57.781 | 0.7955 | 1.50 |
| **Blend** | `noisy_forecast` *(headline)* | **28.945** | **48.343** | 0.8254 | 78.77 |
| SeasonalBaseline | `perfect_weather` *(not realistic)* | 62.876 | 110.183 | — | 0.82 |
| LightGBM | `perfect_weather` *(not realistic)* | 30.461 | 49.909 | 0.8164 | 58.49 |
| ChronosBolt | `perfect_weather` *(not realistic)* | 36.256 | 57.781 | 0.7955 | 1.50 |
| **Blend** | `perfect_weather` *(not realistic)* | **28.548** | **47.005** | 0.8269 | 60.00 |

### Normal vs. Unusual Days (`noisy_forecast`, Headline)

| Model | Normal Days MAE (`n=408h`) | Normal Days RMSE | Unusual Days MAE (`n=262h`) | Unusual Days RMSE |
| :--- | ---: | ---: | ---: | ---: |
| SeasonalBaseline | 42.350 | 71.640 | 94.840 | 151.835 |
| LightGBM | 31.128 | 53.403 | 30.382 | 48.918 |
| ChronosBolt | 30.597 | 47.630 | 45.068 | 70.745 |
| **Blend** | **28.475** | **48.654** | **29.677** | **47.855** |

---

## 2. What Tuning Changed (Oct–Nov 2012 CV Only)

Rolling-origin CV on `2012-10-01` to `2012-11-30` (`noisy_forecast`, `refit_every=14`, `120` trees, `98.52s` total) evaluated **19** configurations (`results/tuning.csv`) and selected the best-of-19:
- **Before tuning** (`total` `cnt`, `regression` L2, `num_leaves=31`, `half_life=None`, `core` lags): CV MAE = **45.01**, RMSE = **73.72**.
- **After tuning** (`split` `casual + registered`, `tweedie` variance power `1.3`, `num_leaves=63`, `max_depth=-1`, `half_life=None`, `core` lags `[24, 48, 168, 336]`, full history): CV MAE = **42.18**, RMSE = **69.49**.
- **Blend weights** fit on pre-test CV Normal days: `w_lgb = 0.70` (Normal) and `w_lgb = 0.85` (Unusual, down-weighting univariate Chronos-Bolt). Note: `blend_w_lgb_unusual` (`0.85`) was derived from `w_lgb_normal` on the 20 CV Unusual days in Oct–Nov 2012, which are heavily influenced by Hurricane Sandy (Oct 29–31 outage and aftermath).
- **CV conformal interval calibration** (Oct–Nov 2012 observed hours only): calibrated `conformal_rel_pad = 0.082` (raising CV 80% coverage from `0.6515` to `0.8001`). On the 28-day test set, empirical 80% coverage improved as follows:
  - `LightGBM`: `60.45% -> 72.69%` (`no_weather`), `67.16% -> 79.10%` (`noisy_forecast`, Normal `82.60%` / Unusual `73.66%`), `68.51% -> 81.64%` (`perfect_weather`).
  - `Blend`: `70.90% -> 77.16%` (`no_weather`), `75.82% -> 82.54%` (`noisy_forecast`, Normal `86.76%` / Unusual `75.95%`), `76.72% -> 82.69%` (`perfect_weather`).

### Paired Per-Day Comparison (`Blend` vs. `LightGBM`, `noisy_forecast`)
- **Daily wins / losses**: `Blend` achieved lower MAE than `LightGBM` on **19 of 28** test days (9 losses), with a mean daily MAE difference (`Blend - LightGBM`) of **`-1.881`** rentals/hr (10,000-resample bootstrap 95% CI: `[-3.469, -0.389]`). Because consecutive days are temporally dependent (overlapping lags and shared seasonal regime), this bootstrap interval treats days as roughly exchangeable and is reported as a descriptive summary rather than a formal independence test.

---

## 3. Worst Test Days & Why (`Blend`, `noisy_forecast`)

1. **`2012-12-08` (MAE 69.58, Normal, 24 observed hours)**: Saturday, `temp` `14.8–17.2°C`, `weathersit` `1–2`, `holiday=0`. Actual `5,582` vs. Blend `4,088` (LightGBM `3,970`, Seasonal `5,191`). Blend underpredicted afternoon leisure riding (`11:00–16:00`: actual `404–547/hr` vs. Blend `264–353/hr`) due to unusually warm December weather (*hypothesis*: tree model anchored to colder recent December weekends).
2. **`2012-12-22` (MAE 59.81, Normal, 24 observed hours)**: Saturday, `temp` `9.0–13.1°C`, `weathersit=1`, `holiday=0`. Actual `1,749` vs. Blend `3,185` (LightGBM `3,179`, Seasonal `5,047`). Both models overpredicted all day (`11:00–16:00` actual `146–161/hr` vs. Blend `229–337/hr`, Seasonal `393–456/hr`) (*hypothesis*: pre-Christmas weekend travel/shopping shift not captured by calendar flags).
3. **`2012-12-24` (MAE 57.04, Unusual — Low reliability, 23 observed hours)**: Christmas Eve (`is_dec_24=1`, `weathersit=3` rain/snow, `recent demand below norm`; hour `04:00` missing). Over the **23 observed hours**, actual `920` vs. Blend `2,133` (LightGBM `2,098`, Seasonal `4,580`). Flagged `Low` reliability so operational recommendations add a contingency buffer.
4. **`2012-12-31` (MAE 49.11, Normal, 24 observed hours)**: Monday (New Year's Eve), `temp` `5.7–11.5°C`, `weathersit` `1–2`, `holiday=0`. Actual `2,729` vs. Blend `3,193` (LightGBM `3,072`, Seasonal `920`, which copied Christmas Eve!). Blend overpredicted morning/evening commute peaks (`08:00` actual `196` vs. `363`; `17:00` actual `164` vs. `404`) and underpredicted midday leisure (`15:00` actual `315` vs. `181`), while Seasonal collapsed by copying Dec 24.
5. **`2012-12-20` (MAE 39.26, Unusual — Low reliability, 24 observed hours)**: Rain/snow forecast day (`Actual 4,128` vs. `Blend 4,961`, `LightGBM 4,885`, `Seasonal 5,532`) with sharp weather-driven ridership drop.

---

## 4. Explanation & Leakage Verification

- **Test suite**: `3 data and 10 leakage tests; 23 tests overall` (`results/leakage_test.log` + full `pytest tests/ -v` across data, leakage, explanations, planner, and app smoke tests).
- **Explanation checks (`results/explanation_checks.csv`)**:
  - Raw TreeSHAP additivity error in log/margin space: `~1e-14` (`1.07e-14` `casual` / `1.78e-14` `registered`); count-space additivity uses positive per-submodel MVT Jacobian multipliers so log-space gaps never flip signs and sum exactly to `pred - typical`.
  - Regex-guard violations: `0` across all 28 test days $\times$ 4 models (`explanations.json`).
  - Counterfactual factor-flip direction pass rates: Rain (`weathersit=3`) **100.0%**, Temp `+8°C` **96.4%**, Holiday flip **96.4%**.
- **Total `run_all.py` runtime**: **610.61s (10.18 min)** end-to-end on CPU (`results/runtime.log`), with **209.30s (~3.5 min)** for the 28-day forecasting stage across all 3 scenarios (< 10 min forecast-stage limit; `Blend noisy_forecast` takes `78.77s`). Prior two-run reproducibility check confirmed bit-identical `forecasts.csv` and metric-only `model_comparison.csv` (differing only in wall-clock `runtime_sec`).

---

## 5. Limitations & Assumptions

1. **Small test sample (`n = 28` days)**: Empirical 80% interval coverage estimates are noisy over 28 days.
2. **Christmas-specific features**: `is_dec_24`, `is_dec_25`, `is_dec_26`, and `is_xmas_closure` are manual calendar rules rather than learned from multi-year holiday history.
3. **Interval calibration & Unusual-day undercoverage**: Overall 80% coverage on `noisy_forecast` is **79.1%** (`LightGBM`) and **82.5%** (`Blend`), but coverage is lower on Unusual days (**73.7%** LightGBM / **76.0%** Blend). Caveat: `conformal_rel_pad` (`0.082`) was calibrated on CV using `14`-day refits (`120` point trees / `200` quantile trees), whereas final test evaluation uses daily refits and `350` point trees (`200` quantile trees).
4. **Chronos pretraining overlap**: `amazon/chronos-bolt-small` is a pretrained foundation model whose pretraining corpus may overlap with public 2011–2012 UCI Bike Sharing series.
5. **CV vs. test refit cadence**: CV tuning used `refit_every=14` and `120` trees (`200` trees for CV conformal calibration) for CPU runtime efficiency, whereas final test evaluation used daily refit (`refit_every=1`) and `350` trees.
6. **SHAP log-space vs. count-space**: Tweedie LightGBM TreeSHAP values are exact in raw log/margin space (`~1e-14`), converted to count space per sub-model using strictly positive Mean-Value-Theorem multipliers against a 600-row normal `(weekday, hr)` reference pool.
7. **Simulated day-ahead weather**: No real historical weather forecast archive exists in `data/hour.csv`; noise stds (`1.1*sqrt(h/24)°C` temp, `4.5*sqrt(h/24)%` hum, `2.5*sqrt(h/24) km/h` windspeed, AR(1) `phi=0.85`, `seed=42`) were set by assumption before viewing any test-window metrics, and `atemp` was recomputed via pre-test linear regression ($R^2 = 0.9765$).
8. **Pre-test fixed thresholds**: `classify_day_reliability` thresholds (`rain_hrs >= 3`, `max_ws == 4`, `min_temp_c < 4.0`, `|z| > 1.75`) and weather noise stds were fixed prior to running or viewing any test-window evaluation. `blend_w_lgb_unusual` (`0.85`) was derived from `blend_w_lgb_normal` (`0.70`) on the 20 CV Unusual days (Oct–Nov 2012), which are dominated by Hurricane Sandy (Oct 29–31).
