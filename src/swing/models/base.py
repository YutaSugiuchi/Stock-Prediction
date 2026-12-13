from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd


class SwingModel(ABC):
    """Common interface for cross-sectional Japanese equity swing models."""

    name: str = "base"

    @abstractmethod
    def fit(
        self,
        train_df: pd.DataFrame,
        feature_cols: list[str],
        target_col: str = "target",
    ) -> None:
        """Fit model and any preprocessing scalers strictly on `train_df`."""

    @abstractmethod
    def predict_scores(
        self,
        test_df: pd.DataFrame,
        feature_cols: list[str],
        history_df: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Predict end-of-day cross-sectional scores for `test_df`.

        Returns a DataFrame with columns ['date', 'code', 'score'].
        `history_df` (if provided) may ONLY contain rows with date <= test_df['date'].max()
        for sequence lookback; scalers are NEVER re-fitted during prediction.
        """
