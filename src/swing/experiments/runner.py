from __future__ import annotations

import logging
from typing import Callable

import numpy as np
import pandas as pd

from src.swing.backtest.walk_forward import WalkForwardFold, slice_fold_frames
from src.swing.models.base import SwingModel

logger = logging.getLogger(__name__)


def generate_oos_walk_forward_signals(
    panel_df: pd.DataFrame,
    feature_cols: list[str],
    folds: list[WalkForwardFold],
    model_factory: Callable[[], SwingModel],
    *,
    target_col: str = "target",
    sequence_lookback_days: int = 0,
    label: str = "model",
) -> pd.DataFrame:
    """Run strict chronological walk-forward training and out-of-sample scoring.

    For each fold:
    1. Model and all scalers are fitted strictly on `train_df` (ending `purge_days`
       before `test_start`).
    2. Predictions are produced strictly on `test_df`.
    3. If `sequence_lookback_days > 0` (e.g. LSTM), only historical rows strictly
       preceding `test_start` (up to `sequence_lookback_days + 15` trading days)
       are provided as sequence context, never future rows.
    """
    all_dates = np.sort(panel_df["date"].unique())
    date_to_idx = {pd.Timestamp(d): i for i, d in enumerate(all_dates)}
    oos_frames: list[pd.DataFrame] = []

    for fold in folds:
        train_df, test_df = slice_fold_frames(panel_df, fold)
        if train_df.empty or test_df.empty:
            continue

        model = model_factory()
        model.fit(train_df, feature_cols, target_col=target_col)

        history_df: pd.DataFrame | None = None
        if sequence_lookback_days > 0:
            te_start_idx = date_to_idx.get(fold.test_start, 0)
            ctx_start_idx = max(0, te_start_idx - sequence_lookback_days - 15)
            ctx_start_date = pd.Timestamp(all_dates[ctx_start_idx])
            history_df = panel_df[
                (panel_df["date"] >= ctx_start_date) & (panel_df["date"] < fold.test_start)
            ].copy()

        fold_preds = model.predict_scores(test_df, feature_cols, history_df=history_df)
        if not fold_preds.empty:
            fold_preds["fold_id"] = fold.fold_id
            oos_frames.append(fold_preds)

        logger.info(
            "[%s] Fold %d/%d (%s .. %s) -> %d OOS predictions",
            label,
            fold.fold_id + 1,
            len(folds),
            fold.test_start.strftime("%Y-%m-%d"),
            fold.test_end.strftime("%Y-%m-%d"),
            len(fold_preds),
        )

    if not oos_frames:
        return pd.DataFrame(columns=["date", "code", "score", "fold_id"])

    out = pd.concat(oos_frames, ignore_index=True)
    out = out.sort_values(["date", "score", "code"], ascending=[True, False, True]).reset_index(drop=True)
    return out
