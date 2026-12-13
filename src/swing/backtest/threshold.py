from __future__ import annotations

from collections import deque

import numpy as np
import pandas as pd


def apply_causal_rolling_quantile_threshold(
    signals_df: pd.DataFrame,
    panel_df: pd.DataFrame,
    *,
    quantile: float = 0.985,
    lookback_days: int = 60,
    min_floor_score: float = 0.50,
    universe_only: bool = True,
) -> pd.DataFrame:
    """Apply a strictly causal rolling-quantile dynamic threshold per trading day.

    For every trading date `t`:
    1. Collect historical scores ONLY from dates in `[t - lookback_days + 1 .. t]`
       (never peeking at any date > t).
    2. Compute `q_th = quantile(historical_scores, quantile)` and set
       `dyn_th = max(q_th, min_floor_score)`.
    3. Keep scores `>= dyn_th`; set below-threshold scores to `0.0` (no entry).

    Returns a DataFrame with ['date', 'code', 'score', 'raw_score', 'dynamic_threshold',
    'passed_dynamic_threshold'].
    """
    if not (0.0 < quantile < 1.0):
        raise ValueError(f"quantile must be in (0, 1), got {quantile}")
    if lookback_days < 1:
        raise ValueError(f"lookback_days must be >= 1, got {lookback_days}")
    if signals_df.empty:
        return pd.DataFrame(
            columns=["date", "code", "score", "raw_score", "dynamic_threshold", "passed_dynamic_threshold"]
        )

    sdf = signals_df[["date", "code", "score"]].copy()
    sdf["date"] = pd.to_datetime(sdf["date"]).dt.tz_localize(None).dt.normalize()
    sdf = sdf.rename(columns={"score": "raw_score"})

    if universe_only and "in_universe" in panel_df.columns:
        pm = panel_df[["date", "code", "in_universe"]].copy()
        pm["date"] = pd.to_datetime(pm["date"]).dt.tz_localize(None).dt.normalize()
        sdf = sdf.merge(pm, on=["date", "code"], how="left")
        sdf["in_universe"] = sdf["in_universe"].fillna(False).astype(bool)
    else:
        sdf["in_universe"] = True

    sdf = sdf.sort_values(["date", "code"]).reset_index(drop=True)

    # Strictly chronological rolling buffer of daily score arrays
    history_window: deque[np.ndarray] = deque(maxlen=lookback_days)
    out_frames: list[pd.DataFrame] = []

    for dt, grp in sdf.groupby("date", sort=True):
        # Use only positive finite universe scores observed on day `t` to update history
        valid_mask = grp["in_universe"] & np.isfinite(grp["raw_score"]) & (grp["raw_score"] > 0.0)
        today_scores = grp.loc[valid_mask, "raw_score"].to_numpy(dtype=float)
        if len(today_scores) > 0:
            history_window.append(today_scores)

        if history_window:
            pooled = np.concatenate(list(history_window))
            q_val = float(np.quantile(pooled, quantile))
            dyn_th = max(q_val, float(min_floor_score))
        else:
            dyn_th = float(min_floor_score)

        g_out = grp[["date", "code", "raw_score"]].copy()
        passed = np.isfinite(g_out["raw_score"]) & (g_out["raw_score"] >= dyn_th)
        g_out["dynamic_threshold"] = dyn_th
        g_out["passed_dynamic_threshold"] = passed
        g_out["score"] = np.where(passed, g_out["raw_score"], 0.0)
        out_frames.append(g_out)

    result = pd.concat(out_frames, ignore_index=True)
    return result[["date", "code", "score", "raw_score", "dynamic_threshold", "passed_dynamic_threshold"]]
