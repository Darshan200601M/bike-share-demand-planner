# Bike-Share Demand Planner — Technical Documentation

## 1. Problem Formulation & Origin Discipline
All forecasts for target day $D$ are issued strictly at origin **$D-1$ 23:00 (`11:00 PM`)** to support next-day bike rebalancing without future leakage.

1. **Continuous 17,544-Hour Clock (`src/data.py`):** Raw UCI Bike Sharing data (`data/hour.csv`, `17,379` rows from `2011-01-01` to `2012-12-31`) is reindexed onto an unbroken hourly grid (`165` missing hours explicitly flagged `observed=False`, including the 36-hour Hurricane Sandy outage in late Oct 2012 and `2` hours in Dec 2012).
2. **Leakage-Safe Features (`src/features.py`):** Every demand lag (`[24, 48, 168, 336]` hours), `casual`/`registered` lag (`24h, 168h`), and rolling baseline has a minimum lag of **`>= 24` hours** and excludes unobserved rows from training (`observed=True`). Whenever a lag lands on an outage hour, it yields `NaN` rather than `0`.
3. **Three Weather Regimes (`src/baseline.py`):**
   - `no_weather`: Honest weather-free benchmark (calendar + demand lags only).
   - `noisy_forecast` *(headline selection scenario)*: Simulated day-ahead weather (`seed=42`, AR(1) `phi=0.85` with horizon-growing noise fixed pre-test; `atemp` reconstructed via pre-test regression, $R^2 = 0.9765$).
   - `perfect_weather` *(upper bound only, not realistic)*: Actual target-day weather; excluded from model selection.

---

## 2. Modeling, Pre-Test Tuning & Blending Rationale

### Oct–Nov 2012 Cross-Validation Tuning (`src/tuning.py`)
Rolling-origin CV (`2012-10-01` to `2012-11-30`, `noisy_forecast`, `refit_every=14`, `120` trees, `98.52s`) evaluated **19** configurations (`results/tuning.csv`) without touching December test data:
- **Baseline config (`before_tuning`):** total `cnt`, L2 `regression`, `31` leaves, full history, `core` lags → **45.01 CV MAE** (`73.72` RMSE).
- **Selected config (`after_tuning`):** **`split` (`casual + registered`)**, **`tweedie` loss** (variance power `1.3`), **`num_leaves=63`** (`max_depth=-1`), no recency decay, `core` lags `[24, 48, 168, 336]`, full history → **42.18 CV MAE** (`69.49` RMSE).

### Why `Blend` (`LightGBM + Chronos-Bolt`) Was Selected (`src/models.py`, `src/evaluate.py`)
`LightGBM` (`split` Tweedie) and `Chronos-Bolt` (`amazon/chronos-bolt-small`, zero-shot `504h` univariate demand context) have complementary failure modes:
- On **Normal days (`n = 408h`)**, `ChronosBolt` ignores noisy day-ahead weather and achieves `30.60` MAE (slightly smoother than `LightGBM`'s `31.13` MAE).
- On **Unusual days (`n = 262h`)** — flagged at forecast time by `classify_day_reliability()` (public holiday, Dec 24–26 closure window, `>= 3h` rain/snow or storm, `min temp < 4.0°C`, or yesterday's demand `|z| > 1.75` vs. 28-day norm) — `ChronosBolt` degrades to `45.07` MAE because it ignores weather and holidays, while `LightGBM` holds **`30.38` MAE**.

We fitted regime weights strictly on pre-test CV Normal hours (`w_lgb = 0.70`) and halved Chronos's weight on Unusual days (`w_lgb = 0.85`):

| Model | `noisy_forecast` MAE / RMSE | Normal MAE | Unusual MAE | 80% Cov | Runtime (`28d` CPU) |
| :--- | :---: | ---: | ---: | ---: | ---: |
| `SeasonalBaseline` | 62.88 / 110.18 | 42.35 | 94.84 | n/a | 0.82s |
| `ChronosBolt` | 36.26 / 57.78 | 30.60 | 45.07 | 79.6% | 1.50s |
| `LightGBM` | 30.84 / 51.70 | 31.13 | 30.38 | 79.1% | 77.27s |
| **`Blend` (`0.70 / 0.85`)** | **28.95 / 48.34** | **28.48** | **29.68** | **82.5%** | **78.77s** |

- **Accuracy:** Lowest error in both regimes (`28.95` MAE on `noisy_forecast`, `34.17` MAE on `no_weather`), winning **`19 of 28`** test days vs. `LightGBM` alone (mean `-1.881` MAE).
- **Efficiency:** Adding `ChronosBolt` adds only **`1.50s`** (`< 2%` compute overhead) over `LightGBM`.

---

## 3. Explanations, Interval Calibration & Operator Dashboard

- **Tweedie TreeSHAP with Exact Count Reconciliation (`src/explain.py`):** `shap.TreeExplainer` runs on the exact fitted `casual` + `registered` models (`350` trees) against a 600-row normal `(weekday, hr)` reference pool. Log-margin SHAP deviations are converted to counts per sub-model using strictly positive Mean-Value-Theorem Jacobian multipliers `(exp(z_tgt) - exp(z_ref)) / (z_tgt - z_ref)`, grouped into 7 plain-English concepts + `other factors` (`0.0` count-space additivity error). For `Blend`, `(Blend - LightGBM)` is tracked explicitly as `Chronos-Bolt pattern adjustment`.
- **CV Split-Conformal 80% Intervals (`src/tuning.py`, `src/models.py`):** LightGBM `q10`/`q90` bounds (`200` trees) are widened by `conformal_rel_pad * max(pred, 20.0)` with `conformal_rel_pad = 0.082` fitted strictly on Oct–Nov CV residuals (`CV` coverage `65.15% -> 80.01%`), lifting test coverage on `noisy_forecast` from `67.16% -> 79.10%` (`LightGBM`) and `75.82% -> 82.54%` (`Blend`).
- **Operator Dashboard & Dispatch (`app.py`, `src/recommend.py`):** Locked Light-Theme single-screen app (`.streamlit/config.toml`) with fixed header controls (`Forecast date`, `Model`, plain-English confidence indicator, and `Forecast` / `Model comparison` / `Validation & audit` tabs), 12-hour AM/PM formatting, interactive `What-if` toggles, and Peak 1–3 rebalancing CSV export with a `+15%` low-confidence contingency buffer. *(Programmatic next-day and multi-day forecast helpers are maintained in `src/planner.py`.)*

---

## 4. Verification & Audit

- **Automated Test Suite (`3 data and 10 leakage tests; 23 tests overall` via `pytest tests/ -v`):**
  - `test_data.py` (`3`): Schema, `17,544h` hourly continuity, chronological splits, deterministic weather simulation.
  - `test_leakage.py` (`10`): Bit-identical predictions when future rows `>= D 00:00` are poisoned (`no_weather` & `noisy_forecast`), sensitivity check on `perfect_weather`, `lag >= 24h`, `NaN` on outage lags, CV `< TEST_START`, per-refit cutoff `< D`, real `ChronosBolt` `504h` context tensor spy check, and zero raw feature name leaks.
  - `test_explanations.py` (`3`) & `test_planner.py` (`5`) & `test_app.py` (`2`): Explanation totals match `forecasts.csv` across all 28 days × 4 models, planner isolation/diurnal curve/CSV checks, and full 28-day × 4-model + tab/What-if Streamlit `AppTest` verification.
- **Explanation Faithfulness (`results/explanation_checks.csv`):** Max raw log-space TreeSHAP additivity error `1.07e-14` (`casual`) / `1.78e-14` (`registered`), `0` regex leaks, and counterfactual flip direction pass rates of **100.0%** (Rain), **96.4%** (`+8°C` temp), and **96.4%** (Holiday).

---

## 5. Limitations & Engineering Mitigations

1. **Unusual-day coverage gap (`73.7%` LightGBM / `76.0%` Blend vs `82.6%` / `86.8%` Normal):** Moreover, `conformal_rel_pad` (`0.082`) was calibrated on CV using `14`-day refits (`120`/`200` trees) while test evaluation uses daily refits (`350`/`200` trees).
   - *Mitigation:* Added automatic `+15%` rebalancing buffers and higher LightGBM weight (`0.85`) on Unusual days; in production, calibrate separate conformal pads for Normal vs. Unusual regimes on matching daily-refit cadence.
2. **Simulated weather (`noisy_forecast`) & single 28-day test window (`n = 28` days):** No forecast archive exists in `hour.csv`, and single-year Dec 24–26 rules miss unflagged calendar shifts (`Dec 8`, `Dec 22`, `Dec 31`).
   - *Mitigation:* Fixed weather noise parameters prior to test evaluation, verified `Blend` also wins weather-free (`34.17` MAE), and designed `prepare_target_day_inputs()` so live weather-API feeds plug in cleanly across multi-year rolling windows.
3. **Chronos foundation-model pretraining overlap:** `amazon/chronos-bolt-small` may have pretraining exposure to public 2011–2012 UCI Bike Sharing data.
   - *Mitigation:* Disclosed transparently and paired `ChronosBolt` with a from-scratch, strictly leakage-tested `LightGBM` primary model.
