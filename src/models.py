"""Forecasting models: LightGBM (with variants & q10/q90), Chronos-Bolt, and Blend."""

from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from chronos import BaseChronosPipeline

from src.data import WEATHER_SCALES
from src.features import CORE_LAGS, build_feature_frame

_CHRONOS_CACHE: dict[str, Any] = {}


def get_chronos_pipeline(model_id: str = "amazon/chronos-bolt-small") -> Any:
    """Load and cache Chronos-Bolt pipeline on CPU."""
    if model_id not in _CHRONOS_CACHE:
        _CHRONOS_CACHE[model_id] = BaseChronosPipeline.from_pretrained(
            model_id, device_map="cpu", dtype=torch.float32
        )
    return _CHRONOS_CACHE[model_id]


def classify_day_reliability(
    history_df: pd.DataFrame,
    target_day_df: pd.DataFrame,
    weather_scenario: str = "noisy_forecast",
) -> dict[str, Any]:
    """Classify target day as Normal/Unusual and High/Low reliability using forecast-time info only."""
    reasons: list[str] = []

    is_holiday = int(target_day_df["holiday"].max()) == 1
    if is_holiday:
        reasons.append("public holiday")

    ts = pd.to_datetime(target_day_df["ts"])
    is_xmas = bool(((ts.dt.month == 12) & (ts.dt.day.isin([24, 25, 26]))).any())
    if is_xmas:
        reasons.append("Dec 24-26 holiday closure window")

    if weather_scenario != "no_weather" and "weathersit" in target_day_df.columns:
        rain_hrs = int((target_day_df["weathersit"] >= 3).sum())
        max_ws = int(target_day_df["weathersit"].max())
        min_temp_c = float(target_day_df["temp"].min() * WEATHER_SCALES["temp"])
        if rain_hrs >= 3 or max_ws == 4:
            reasons.append("rain/snow weather forecast")
        if min_temp_c < 4.0:
            reasons.append(f"extreme cold forecast (min {min_temp_c:.1f}C)")

    # Check if yesterday's observed demand was outside normal 28-day range
    obs_hist = history_df[history_df["observed"].astype(bool)]
    if len(obs_hist) >= 24 * 14:
        daily = obs_hist.groupby("dteday")["cnt"].mean().sort_index()
        if len(daily) >= 15:
            last_day_mean = float(daily.iloc[-1])
            prior_28 = daily.iloc[-29:-1]
            mu = float(prior_28.mean())
            sd = float(prior_28.std(ddof=1)) if len(prior_28) > 1 else 0.0
            if sd > 1e-6 and abs(last_day_mean - mu) / sd > 1.75:
                direction = "above" if last_day_mean > mu else "below"
                reasons.append(f"recent demand unusually {direction} 4-week norm")

    is_unusual = len(reasons) > 0
    reliability = "Low" if is_unusual else "High"
    reason_text = (
        "Unusual day: " + "; ".join(reasons)
        if is_unusual
        else "Normal day: calendar, weather, and recent demand within typical range."
    )
    return {
        "day": str(target_day_df["dteday"].iloc[0]),
        "is_unusual": is_unusual,
        "reliability": reliability,
        "reliability_reason": reason_text,
    }


def _compute_recency_weights(
    train_ts: pd.Series, ref_ts: pd.Timestamp, half_life_days: float | None
) -> np.ndarray:
    """Compute exponential recency weights decaying with age from ref_ts."""
    if half_life_days is None or half_life_days <= 0:
        return np.ones(len(train_ts), dtype=float)
    age_days = (ref_ts - pd.to_datetime(train_ts)).dt.total_seconds().to_numpy() / 86400.0
    age_days = np.maximum(age_days, 0.0)
    return np.power(0.5, age_days / float(half_life_days))


class LightGBMForecaster:
    """Daily-refit LightGBM forecaster with Poisson/Tweedie/L2 loss, variants, and q10/q90."""

    name = "LightGBM"

    def __init__(
        self,
        objective: str = "poisson",
        variant: str = "total",
        half_life_days: float | None = 90.0,
        num_leaves: int = 31,
        max_depth: int = -1,
        n_estimators: int = 350,
        learning_rate: float = 0.05,
        lag_set: list[int] | None = None,
        history_days: int | None = None,
        random_state: int = 42,
        fit_quantiles: bool = True,
        conformal_rel_pad: float = 0.0,
    ) -> None:
        self.objective = objective
        self.variant = variant
        self.half_life_days = half_life_days
        self.num_leaves = num_leaves
        self.max_depth = max_depth
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.lag_set = list(lag_set) if lag_set is not None else list(CORE_LAGS)
        self.history_days = history_days
        self.random_state = random_state
        self.fit_quantiles = fit_quantiles
        self.conformal_rel_pad = float(conformal_rel_pad)

        self._history_cache: pd.DataFrame | None = None
        self._needs_refit: bool = True
        self._cached_q10: Any = None
        self._cached_q90: Any = None
        self.last_uncal_lo: np.ndarray | None = None
        self.last_uncal_hi: np.ndarray | None = None
        self.last_model: Any = None
        self.last_X_target: pd.DataFrame | None = None
        self.last_X_train: pd.DataFrame | None = None
        self.last_train_df: pd.DataFrame | None = None
        self.last_feature_cols: list[str] = []
        self.last_day_info: dict[str, Any] = {}

    def _make_regressor(self, objective: str, alpha: float | None = None) -> lgb.LGBMRegressor:
        params: dict[str, Any] = {
            "objective": objective,
            "num_leaves": self.num_leaves,
            "max_depth": self.max_depth,
            "n_estimators": self.n_estimators if alpha is None else min(self.n_estimators, 200),
            "learning_rate": self.learning_rate,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "min_child_samples": 20,
            "random_state": self.random_state,
            "n_jobs": 4,
            "deterministic": True,
            "force_col_wise": True,
            "verbose": -1,
        }
        if objective == "tweedie":
            params["tweedie_variance_power"] = 1.3
        if alpha is not None:
            params["alpha"] = alpha
        return lgb.LGBMRegressor(**params)

    def fit(self, history_df: pd.DataFrame) -> "LightGBMForecaster":
        if self.history_days is not None:
            cutoff = history_df["ts"].max() - pd.Timedelta(days=self.history_days)
            self._history_cache = history_df[history_df["ts"] >= cutoff].copy()
        else:
            self._history_cache = history_df.copy()
        self._needs_refit = True
        return self

    def predict_day(
        self,
        history_df: pd.DataFrame,
        target_day_df: pd.DataFrame,
        weather_scenario: str = "noisy_forecast",
    ) -> pd.DataFrame:
        hist = history_df
        if self.history_days is not None:
            cutoff = history_df["ts"].max() - pd.Timedelta(days=self.history_days)
            hist = history_df[history_df["ts"] >= cutoff].copy()

        # When reusing a previously fitted model (refit_every > 1), only build features
        # using the recent 60 days of history needed for lag_504 and 28-day rollings.
        feat_hist = hist
        if not self._needs_refit and self.last_model is not None:
            recent_cut = target_day_df["ts"].min() - pd.Timedelta(days=60)
            feat_hist = hist[hist["ts"] >= recent_cut].copy()

        train_df, tgt_df, feature_cols = build_feature_frame(
            feat_hist,
            target_day_df,
            weather_scenario=weather_scenario,
            lag_set=self.lag_set,
        )

        X_train = train_df[feature_cols]
        X_tgt = tgt_df[feature_cols]

        if self._needs_refit or self.last_model is None:
            ref_ts = pd.Timestamp(target_day_df["dteday"].iloc[0])
            weights = _compute_recency_weights(train_df["ts"], ref_ts, self.half_life_days)

            if self.variant == "total":
                y_train = train_df["cnt"].to_numpy(dtype=float)
                model = self._make_regressor(self.objective)
                model.fit(X_train, y_train, sample_weight=weights)
                self.last_model = model
            elif self.variant == "split":
                m_cas = self._make_regressor(self.objective)
                m_reg = self._make_regressor(self.objective)
                m_cas.fit(X_train, train_df["casual"].to_numpy(dtype=float), sample_weight=weights)
                m_reg.fit(X_train, train_df["registered"].to_numpy(dtype=float), sample_weight=weights)
                self.last_model = (m_cas, m_reg)
            elif self.variant == "relative":
                base_train = np.maximum(
                    train_df["same_wd_hr_4w_mean"].fillna(1.0).to_numpy(dtype=float), 1.0
                )
                y_rel = train_df["cnt"].to_numpy(dtype=float) / base_train
                model = self._make_regressor(
                    "regression" if self.objective == "regression" else self.objective
                )
                model.fit(X_train, y_rel, sample_weight=weights)
                self.last_model = model
            else:
                raise ValueError(f"Unknown LightGBM variant: {self.variant}")

            if self.fit_quantiles:
                y_cnt = train_df["cnt"].to_numpy(dtype=float)
                m_q10 = self._make_regressor("quantile", alpha=0.10)
                m_q90 = self._make_regressor("quantile", alpha=0.90)
                m_q10.fit(X_train, y_cnt, sample_weight=weights)
                m_q90.fit(X_train, y_cnt, sample_weight=weights)
                self._cached_q10 = m_q10
                self._cached_q90 = m_q90

            self.last_X_train = X_train.copy()
            self.last_train_df = train_df.copy()
            self._needs_refit = False

        if self.variant == "total":
            pred = np.clip(self.last_model.predict(X_tgt), 0.0, None)
        elif self.variant == "split":
            m_cas, m_reg = self.last_model
            pred = np.clip(m_cas.predict(X_tgt), 0.0, None) + np.clip(
                m_reg.predict(X_tgt), 0.0, None
            )
        else:
            base_tgt = np.maximum(
                tgt_df["same_wd_hr_4w_mean"].fillna(1.0).to_numpy(dtype=float), 1.0
            )
            pred = np.clip(self.last_model.predict(X_tgt) * base_tgt, 0.0, None)

        if self.fit_quantiles and self._cached_q10 is not None:
            lo_raw = np.clip(np.minimum(self._cached_q10.predict(X_tgt), pred), 0.0, None)
            hi_raw = np.maximum(self._cached_q90.predict(X_tgt), pred)
            self.last_uncal_lo = lo_raw.astype(float)
            self.last_uncal_hi = hi_raw.astype(float)
            if self.conformal_rel_pad > 0.0:
                scale = np.maximum(pred, 20.0)
                lo = np.clip(lo_raw - self.conformal_rel_pad * scale, 0.0, None)
                hi = hi_raw + self.conformal_rel_pad * scale
            else:
                lo = lo_raw
                hi = hi_raw
        else:
            lo = np.full(len(pred), np.nan)
            hi = np.full(len(pred), np.nan)
            self.last_uncal_lo = None
            self.last_uncal_hi = None

        rel_info = classify_day_reliability(history_df, target_day_df, weather_scenario)
        self.last_X_target = X_tgt.copy()
        self.last_feature_cols = list(feature_cols)
        self.last_day_info = rel_info

        return pd.DataFrame(
            {
                "ts": target_day_df["ts"].values,
                "day": target_day_df["dteday"].values,
                "pred": pred.astype(float),
                "lo": lo.astype(float),
                "hi": hi.astype(float),
            }
        )


class ChronosBoltForecaster:
    """Zero-shot Chronos-Bolt (small) forecaster using a 504h context ending at D-1 23:00."""

    name = "ChronosBolt"

    def __init__(self, context_hours: int = 504, model_id: str = "amazon/chronos-bolt-small") -> None:
        self.context_hours = context_hours
        self.model_id = model_id
        self.last_day_info: dict[str, Any] = {}

    def fit(self, history_df: pd.DataFrame) -> "ChronosBoltForecaster":
        get_chronos_pipeline(self.model_id)
        return self

    def predict_day(
        self,
        history_df: pd.DataFrame,
        target_day_df: pd.DataFrame,
        weather_scenario: str = "noisy_forecast",
    ) -> pd.DataFrame:
        pipe = get_chronos_pipeline(self.model_id)
        torch.manual_seed(42)
        ctx_df = history_df.sort_values("ts").iloc[-self.context_hours :]
        ctx_vals = ctx_df["cnt"].to_numpy(dtype=np.float32)
        ctx_tensor = torch.tensor(ctx_vals, dtype=torch.float32).unsqueeze(0)

        quantiles, mean = pipe.predict_quantiles(
            ctx_tensor, prediction_length=24, quantile_levels=[0.1, 0.5, 0.9]
        )
        q_np = quantiles[0].detach().cpu().numpy()  # shape (24, 3)
        lo = np.clip(q_np[:, 0], 0.0, None)
        pred = np.clip(q_np[:, 1], 0.0, None)
        hi = np.maximum(np.clip(q_np[:, 2], 0.0, None), pred)

        rel_info = classify_day_reliability(history_df, target_day_df, weather_scenario)
        rel_info["chronos_ctx_mean"] = float(np.mean(ctx_vals))
        rel_info["chronos_ctx_last24_mean"] = float(np.mean(ctx_vals[-24:]))
        self.last_day_info = rel_info

        return pd.DataFrame(
            {
                "ts": target_day_df["ts"].values,
                "day": target_day_df["dteday"].values,
                "pred": pred.astype(float),
                "lo": lo.astype(float),
                "hi": hi.astype(float),
            }
        )


class BlendForecaster:
    """Weighted blend of LightGBM + Chronos-Bolt, lowering Chronos weight on unusual days."""

    name = "Blend"

    def __init__(
        self,
        lgb_weight_normal: float = 0.75,
        lgb_weight_unusual: float = 0.90,
        lgb_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self.lgb_weight_normal = lgb_weight_normal
        self.lgb_weight_unusual = lgb_weight_unusual
        self.lgb_model = LightGBMForecaster(**(lgb_kwargs or {}))
        self.chronos_model = ChronosBoltForecaster()
        self.last_lgb_pred_df: pd.DataFrame | None = None
        self.last_chronos_pred_df: pd.DataFrame | None = None
        self.last_day_info: dict[str, Any] = {}

    def fit(self, history_df: pd.DataFrame) -> "BlendForecaster":
        self.lgb_model.fit(history_df)
        self.chronos_model.fit(history_df)
        return self

    def predict_day(
        self,
        history_df: pd.DataFrame,
        target_day_df: pd.DataFrame,
        weather_scenario: str = "noisy_forecast",
    ) -> pd.DataFrame:
        p_lgb = self.lgb_model.predict_day(history_df, target_day_df, weather_scenario)
        p_chr = self.chronos_model.predict_day(history_df, target_day_df, weather_scenario)
        self.last_lgb_pred_df = p_lgb.copy()
        self.last_chronos_pred_df = p_chr.copy()

        rel_info = dict(self.lgb_model.last_day_info)
        w_lgb = self.lgb_weight_unusual if rel_info["is_unusual"] else self.lgb_weight_normal
        w_chr = 1.0 - w_lgb
        rel_info["w_lgb"] = w_lgb
        rel_info["w_chronos"] = w_chr
        self.last_day_info = rel_info

        return pd.DataFrame(
            {
                "ts": target_day_df["ts"].values,
                "day": target_day_df["dteday"].values,
                "pred": w_lgb * p_lgb["pred"].to_numpy() + w_chr * p_chr["pred"].to_numpy(),
                "lo": w_lgb * p_lgb["lo"].to_numpy() + w_chr * p_chr["lo"].to_numpy(),
                "hi": w_lgb * p_lgb["hi"].to_numpy() + w_chr * p_chr["hi"].to_numpy(),
            }
        )
