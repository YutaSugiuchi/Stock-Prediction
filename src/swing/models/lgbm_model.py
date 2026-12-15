from __future__ import annotations

import warnings
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.swing.models.base import SwingModel


class GlobalLGBMModel(SwingModel):
    """Cross-stock global LightGBM model with strict in-fold preprocessing."""

    def __init__(
        self,
        params: dict[str, Any] | None = None,
        task_type: str = "classification",
        purge_days: int = 10,
        time_decay_half_life_days: float | None = None,
        name: str = "lgbm_global",
    ) -> None:
        self.name = name
        self.task_type = task_type
        self.purge_days = purge_days
        self.params = dict(params or {})
        param_hl = self.params.pop("time_decay_half_life_days", None)
        self.time_decay_half_life_days = (
            time_decay_half_life_days if time_decay_half_life_days is not None else param_hl
        )
        self.use_early_stopping: bool = bool(self.params.pop("use_early_stopping", True))
        self.n_ensemble_seeds: int = max(1, int(self.params.pop("n_ensemble_seeds", 1)))
        self.seed_stride: int = max(1, int(self.params.pop("seed_stride", 101)))
        self.model: lgb.LGBMClassifier | lgb.LGBMRegressor | None = None
        self.models_: list[lgb.LGBMClassifier | lgb.LGBMRegressor] = []
        self.feature_medians_: pd.Series | None = None
        self.clip_low_: pd.Series | None = None
        self.clip_high_: pd.Series | None = None
        self.reg_mean_: float = 0.0
        self.reg_std_: float = 1.0

    def _fit_transform_features(self, df: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
        x = df[feature_cols].astype(np.float32).copy()
        self.feature_medians_ = x.median(numeric_only=True).fillna(0.0)
        self.clip_low_ = x.quantile(0.005).fillna(-1e6)
        self.clip_high_ = x.quantile(0.995).fillna(1e6)
        x = x.fillna(self.feature_medians_).clip(lower=self.clip_low_, upper=self.clip_high_, axis=1)
        return x.to_numpy(dtype=np.float32)

    def _transform_features(self, df: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
        if self.feature_medians_ is None:
            raise RuntimeError("Model must be fitted before transform")
        x = df[feature_cols].astype(np.float32).copy()
        x = x.fillna(self.feature_medians_).clip(lower=self.clip_low_, upper=self.clip_high_, axis=1)
        return x.to_numpy(dtype=np.float32)

    def _compute_sample_weights(self, dates_series: pd.Series) -> np.ndarray | None:
        if self.time_decay_half_life_days is None or self.time_decay_half_life_days <= 0:
            return None
        dt = pd.to_datetime(dates_series)
        max_dt = dt.max()
        age_days = (max_dt - dt).dt.days.clip(lower=0).to_numpy(dtype=np.float64)
        weights = np.power(0.5, age_days / float(self.time_decay_half_life_days))
        mean_w = float(np.mean(weights))
        if mean_w > 0:
            weights = weights / mean_w
        return weights.astype(np.float32)

    def fit(
        self,
        train_df: pd.DataFrame,
        feature_cols: list[str],
        target_col: str = "target",
    ) -> None:
        clean = train_df.dropna(subset=[target_col]).copy()
        if "in_universe" in clean.columns:
            univ_clean = clean[clean["in_universe"].fillna(False)]
            if len(univ_clean) >= 500:
                clean = univ_clean

        if len(clean) < 100:
            raise ValueError(f"Insufficient training rows for LightGBM: {len(clean)}")

        # Chronological internal validation split with purge gap (only when early stopping is enabled)
        dates = np.sort(clean["date"].unique())
        use_es = self.use_early_stopping and (len(dates) >= 80)
        if use_es:
            val_len = max(15, int(len(dates) * 0.15))
            fit_end_idx = len(dates) - val_len - self.purge_days
            if fit_end_idx < 30:
                use_es = False

        if use_es:
            fit_dates = set(dates[:fit_end_idx])
            val_dates = set(dates[fit_end_idx + self.purge_days :])
            fit_part = clean[clean["date"].isin(fit_dates)]
            val_part = clean[clean["date"].isin(val_dates)]
            X_fit = self._fit_transform_features(fit_part, feature_cols)
            X_val = self._transform_features(val_part, feature_cols)
            y_fit = fit_part[target_col].to_numpy()
            y_val = val_part[target_col].to_numpy()
            w_fit = self._compute_sample_weights(fit_part["date"])
        else:
            X_fit = self._fit_transform_features(clean, feature_cols)
            y_fit = clean[target_col].to_numpy()
            w_fit = self._compute_sample_weights(clean["date"])
            X_val, y_val = None, None

        default_params: dict[str, Any] = {
            "n_estimators": 300,
            "learning_rate": 0.03,
            "num_leaves": 31,
            "max_depth": 5,
            "min_child_samples": 80,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "reg_alpha": 1.0,
            "reg_lambda": 5.0,
            "random_state": 42,
            "n_jobs": -1,
            "verbose": -1,
        }
        default_params.update(self.params)
        base_seed = int(default_params.get("random_state", 42))

        self.models_ = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if self.task_type == "classification":
                y_fit_bin = y_fit.astype(int)
                for i in range(self.n_ensemble_seeds):
                    seed_i = base_seed + i * self.seed_stride
                    p_i = dict(default_params)
                    p_i["random_state"] = seed_i
                    p_i["bagging_seed"] = seed_i + 17
                    p_i["feature_fraction_seed"] = seed_i + 31
                    clf = lgb.LGBMClassifier(**p_i)
                    if X_val is not None and len(np.unique(y_val.astype(int))) == 2:
                        clf.fit(
                            X_fit,
                            y_fit_bin,
                            sample_weight=w_fit,
                            eval_set=[(X_val, y_val.astype(int))],
                            callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
                        )
                    else:
                        clf.fit(X_fit, y_fit_bin, sample_weight=w_fit)
                    self.models_.append(clf)
            else:
                y_fit_f = y_fit.astype(np.float32)
                self.reg_mean_ = float(np.mean(y_fit_f))
                self.reg_std_ = float(np.std(y_fit_f)) or 1.0
                for i in range(self.n_ensemble_seeds):
                    seed_i = base_seed + i * self.seed_stride
                    p_i = dict(default_params)
                    p_i["random_state"] = seed_i
                    p_i["bagging_seed"] = seed_i + 17
                    p_i["feature_fraction_seed"] = seed_i + 31
                    reg = lgb.LGBMRegressor(**p_i)
                    if X_val is not None and len(y_val) > 20:
                        reg.fit(
                            X_fit,
                            y_fit_f,
                            sample_weight=w_fit,
                            eval_set=[(X_val, y_val.astype(np.float32))],
                            callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
                        )
                    else:
                        reg.fit(X_fit, y_fit_f, sample_weight=w_fit)
                    self.models_.append(reg)

        self.model = self.models_[0]

    def predict_scores(
        self,
        test_df: pd.DataFrame,
        feature_cols: list[str],
        history_df: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        if not self.models_:
            raise RuntimeError("Model must be fitted before prediction")
        if test_df.empty:
            return pd.DataFrame(columns=["date", "code", "score"])

        X_test = self._transform_features(test_df, feature_cols)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if self.task_type == "classification":
                preds = [m.predict_proba(X_test)[:, 1] for m in self.models_]
                scores = np.mean(preds, axis=0)
            else:
                raw_preds = [m.predict(X_test) for m in self.models_]
                raw_pred = np.mean(raw_preds, axis=0)
                # Map regression prediction to (0, 1) score via training-standardized sigmoid
                z = np.clip((raw_pred - self.reg_mean_) / (self.reg_std_ + 1e-9), -6.0, 6.0)
                scores = 1.0 / (1.0 + np.exp(-z))

        return pd.DataFrame(
            {
                "date": test_df["date"].to_numpy(),
                "code": test_df["code"].to_numpy(),
                "score": scores.astype(float),
            }
        )
