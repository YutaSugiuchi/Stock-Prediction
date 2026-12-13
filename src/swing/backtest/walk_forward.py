from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.swing.config import WalkForwardConfig


@dataclass(frozen=True)
class WalkForwardFold:
    fold_id: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    n_train_days: int
    n_test_days: int
    purge_days: int


def generate_walk_forward_folds(
    trading_dates: pd.DatetimeIndex | np.ndarray | list[pd.Timestamp],
    cfg: WalkForwardConfig,
) -> list[WalkForwardFold]:
    """Create chronological walk-forward folds with a mandatory purge gap.

    Layout for each fold:
        [train_start ... train_end]  <-- purge_days gap -->  [test_start ... test_end]

    No random splitting is permitted. `purge_days` ensures that the forward target
    horizon of the final training sample never overlaps `test_start`.
    """
    dates = pd.DatetimeIndex(pd.to_datetime(trading_dates)).tz_localize(None).normalize()
    dates = dates.drop_duplicates().sort_values()
    n = len(dates)

    if cfg.purge_days < 1:
        raise ValueError("purge_days must be >= 1 to prevent temporal target overlap")

    folds: list[WalkForwardFold] = []
    fold_id = 0
    train_end_idx = cfg.train_days - 1

    while True:
        test_start_idx = train_end_idx + cfg.purge_days + 1
        if test_start_idx >= n:
            break
        test_end_idx = min(n - 1, test_start_idx + cfg.test_days - 1)
        if test_end_idx - test_start_idx + 1 < max(10, cfg.test_days // 4):
            # Avoid tiny trailing stub folds
            break

        if cfg.window_type == "expanding":
            train_start_idx = 0
        elif cfg.window_type == "rolling":
            train_start_idx = max(0, train_end_idx - cfg.train_days + 1)
        else:
            raise ValueError(f"Unsupported walk_forward window_type: {cfg.window_type}")

        folds.append(
            WalkForwardFold(
                fold_id=fold_id,
                train_start=pd.Timestamp(dates[train_start_idx]),
                train_end=pd.Timestamp(dates[train_end_idx]),
                test_start=pd.Timestamp(dates[test_start_idx]),
                test_end=pd.Timestamp(dates[test_end_idx]),
                n_train_days=train_end_idx - train_start_idx + 1,
                n_test_days=test_end_idx - test_start_idx + 1,
                purge_days=cfg.purge_days,
            )
        )
        fold_id += 1
        train_end_idx += cfg.step_days

    return folds


def slice_fold_frames(
    df: pd.DataFrame,
    fold: WalkForwardFold,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Slice train and test DataFrames for a fold and assert strict temporal separation."""
    train_df = df[(df["date"] >= fold.train_start) & (df["date"] <= fold.train_end)].copy()
    test_df = df[(df["date"] >= fold.test_start) & (df["date"] <= fold.test_end)].copy()

    if not train_df.empty and not test_df.empty:
        max_train = train_df["date"].max()
        min_test = test_df["date"].min()
        if max_train >= min_test:
            raise AssertionError(f"Temporal leakage detected: max_train={max_train} >= min_test={min_test}")

    return train_df, test_df
