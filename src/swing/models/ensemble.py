from __future__ import annotations

import numpy as np
import pandas as pd


def combine_model_signals(
    lgbm_signals: pd.DataFrame,
    lstm_signals: pd.DataFrame,
    *,
    lgbm_weight: float = 0.6,
    lstm_weight: float = 0.4,
    agreement_mode: str = "weighted",
    lgbm_min_score: float = 0.52,
    lstm_min_score: float = 0.52,
) -> pd.DataFrame:
    """Combine OOS signals from Global LightGBM and Global PyTorch LSTM.

    Modes:
    - `weighted`: weighted linear blend of scores.
    - `rank_average`: weighted blend of same-day cross-sectional percentile ranks (scale-free).
    - `both_above_threshold`: agreement filter — outputs blended score ONLY when BOTH
      models independently exceed their thresholds, else 0.0 (pass).
    """
    if lgbm_signals.empty or lstm_signals.empty:
        return pd.DataFrame(columns=["date", "code", "score"])

    merged = pd.merge(
        lgbm_signals[["date", "code", "score"]].rename(columns={"score": "score_lgbm"}),
        lstm_signals[["date", "code", "score"]].rename(columns={"score": "score_lstm"}),
        on=["date", "code"],
        how="inner",
    )
    if merged.empty:
        return pd.DataFrame(columns=["date", "code", "score"])

    w_sum = lgbm_weight + lstm_weight
    wl = lgbm_weight / w_sum
    wd = lstm_weight / w_sum

    if agreement_mode == "weighted":
        merged["score"] = wl * merged["score_lgbm"] + wd * merged["score_lstm"]
    elif agreement_mode == "rank_average":
        r_lgbm = merged.groupby("date")["score_lgbm"].rank(pct=True)
        r_lstm = merged.groupby("date")["score_lstm"].rank(pct=True)
        merged["score"] = wl * r_lgbm + wd * r_lstm
    elif agreement_mode == "both_above_threshold":
        agree = (merged["score_lgbm"] >= lgbm_min_score) & (merged["score_lstm"] >= lstm_min_score)
        blended = wl * merged["score_lgbm"] + wd * merged["score_lstm"]
        merged["score"] = np.where(agree, blended, 0.0)
    else:
        raise ValueError(f"Unsupported ensemble agreement_mode: {agreement_mode}")

    return merged[["date", "code", "score"]].reset_index(drop=True)
