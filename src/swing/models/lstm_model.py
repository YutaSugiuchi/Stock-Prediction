from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from src.swing.models.base import SwingModel


class StockLSTM(nn.Module):
    """Refactored PyTorch LSTM architecture inherited from the repository's original
    StockLSTM (2-layer LSTM + Dropout + Linear head), now trained cross-sectionally
    with strictly leak-free normalized features and in-fold scaling.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 48,
        num_layers: int = 2,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        eff_dropout = dropout if num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=eff_dropout,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        out = self.dropout(out)
        return self.fc(out).squeeze(-1)


class GlobalLSTMModel(SwingModel):
    """Global pooled PyTorch LSTM with strict in-fold StandardScaler fitting and
    zero off-by-one / target-column leakage.
    """

    def __init__(
        self,
        params: dict[str, Any] | None = None,
        task_type: str = "classification",
        purge_days: int = 10,
        random_seed: int = 42,
        name: str = "lstm_global",
    ) -> None:
        self.name = name
        self.task_type = task_type
        self.purge_days = purge_days
        self.random_seed = random_seed

        p = dict(params or {})
        self.seq_length = int(p.get("seq_length", 20))
        self.hidden_size = int(p.get("hidden_size", 48))
        self.num_layers = int(p.get("num_layers", 2))
        self.dropout = float(p.get("dropout", 0.3))
        self.epochs = int(p.get("epochs", 12))
        self.batch_size = int(p.get("batch_size", 256))
        self.learning_rate = float(p.get("learning_rate", 1e-3))
        self.weight_decay = float(p.get("weight_decay", 1e-4))
        self.max_train_samples = int(p.get("max_train_samples", 60_000))
        self.early_stopping_patience = int(p.get("early_stopping_patience", 3))

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_: StockLSTM | None = None
        self.scaler_: StandardScaler | None = None
        self.feature_medians_: pd.Series | None = None
        self.clip_low_: pd.Series | None = None
        self.clip_high_: pd.Series | None = None
        self.reg_mean_: float = 0.0
        self.reg_std_: float = 1.0

    def _fit_scaler(self, train_df: pd.DataFrame, feature_cols: list[str]) -> None:
        x = train_df[feature_cols].astype(np.float32).copy()
        self.feature_medians_ = x.median(numeric_only=True).fillna(0.0)
        self.clip_low_ = x.quantile(0.005).fillna(-1e6)
        self.clip_high_ = x.quantile(0.995).fillna(1e6)
        x = x.fillna(self.feature_medians_).clip(lower=self.clip_low_, upper=self.clip_high_, axis=1)
        self.scaler_ = StandardScaler()
        self.scaler_.fit(x.to_numpy(dtype=np.float32))

    def _transform_matrix(self, df: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
        if self.scaler_ is None or self.feature_medians_ is None:
            raise RuntimeError("LSTM scaler must be fitted on training fold first")
        x = df[feature_cols].astype(np.float32).copy()
        x = x.fillna(self.feature_medians_).clip(lower=self.clip_low_, upper=self.clip_high_, axis=1)
        scaled = self.scaler_.transform(x.to_numpy(dtype=np.float32))
        return np.clip(scaled, -5.0, 5.0).astype(np.float32)

    def _build_sequences(
        self,
        df: pd.DataFrame,
        feature_cols: list[str],
        *,
        target_col: str | None = None,
        allowed_dates: set[pd.Timestamp] | None = None,
        require_in_universe: bool = False,
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray]:
        """Build per-ticker causal sequences where window ending at row `i`
        (dates[i - seq_length + 1 : i + 1]) aligns EXACTLY with target/prediction at row `i`.
        """
        df_sorted = df.sort_values(["code", "date"]).reset_index(drop=True)
        scaled_all = self._transform_matrix(df_sorted, feature_cols)
        dates_all = df_sorted["date"].to_numpy()
        codes_all = df_sorted["code"].to_numpy()
        targets_all = df_sorted[target_col].to_numpy(dtype=np.float32) if target_col else None
        univ_all = (
            df_sorted["in_universe"].fillna(False).to_numpy(dtype=bool)
            if "in_universe" in df_sorted.columns
            else np.ones(len(df_sorted), dtype=bool)
        )

        # Find contiguous slices per ticker
        _, start_indices, counts = np.unique(codes_all, return_index=True, return_counts=True)
        order = np.argsort(start_indices)
        start_indices = start_indices[order]
        counts = counts[order]

        x_list: list[np.ndarray] = []
        y_list: list[np.ndarray] = []
        d_list: list[np.ndarray] = []
        c_list: list[np.ndarray] = []
        seq = self.seq_length

        if allowed_dates is not None:
            allowed_arr = np.array(
                [np.datetime64(pd.Timestamp(d)) for d in allowed_dates],
                dtype="datetime64[ns]",
            )
            allowed_arr.sort()
        else:
            allowed_arr = None

        for start, cnt in zip(start_indices, counts):
            if cnt < seq:
                continue
            end = start + cnt
            mat = scaled_all[start:end]  # (cnt, n_features)
            windows = sliding_window_view(mat, window_shape=seq, axis=0)
            windows = np.transpose(windows, (0, 2, 1))

            end_dates = dates_all[start + seq - 1 : end]
            end_codes = codes_all[start + seq - 1 : end]
            mask = np.ones(len(end_dates), dtype=bool)

            if allowed_arr is not None:
                idx_pos = np.searchsorted(allowed_arr, end_dates)
                in_bounds = idx_pos < len(allowed_arr)
                safe_pos = np.where(in_bounds, idx_pos, 0)
                mask &= in_bounds & (allowed_arr[safe_pos] == end_dates)
            if require_in_universe:
                mask &= univ_all[start + seq - 1 : end]
            if targets_all is not None:
                end_y = targets_all[start + seq - 1 : end]
                mask &= np.isfinite(end_y)
            else:
                end_y = None

            if not np.any(mask):
                continue

            x_list.append(np.ascontiguousarray(windows[mask], dtype=np.float32))
            d_list.append(end_dates[mask])
            c_list.append(end_codes[mask])
            if end_y is not None:
                y_list.append(end_y[mask])

        if not x_list:
            empty_x = np.empty((0, seq, len(feature_cols)), dtype=np.float32)
            empty_y = np.empty((0,), dtype=np.float32) if target_col else None
            return empty_x, empty_y, np.empty((0,), dtype="datetime64[ns]"), np.empty((0,), dtype=object)

        X = np.concatenate(x_list, axis=0)
        D = np.concatenate(d_list, axis=0)
        C = np.concatenate(c_list, axis=0)
        Y = np.concatenate(y_list, axis=0) if target_col else None
        return X, Y, D, C

    def fit(
        self,
        train_df: pd.DataFrame,
        feature_cols: list[str],
        target_col: str = "target",
    ) -> None:
        torch.manual_seed(self.random_seed)
        np.random.seed(self.random_seed)
        if self.device.type == "cpu":
            torch.set_num_threads(min(4, max(1, torch.get_num_threads())))

        # Fit scaler strictly on training fold rows
        self._fit_scaler(train_df, feature_cols)

        dates = np.sort(train_df["date"].unique())
        val_len = max(15, int(len(dates) * 0.15))
        fit_end_idx = len(dates) - val_len - self.purge_days
        use_val = len(dates) >= 80 and fit_end_idx >= self.seq_length + 10

        if use_val:
            fit_dates = set(pd.to_datetime(dates[:fit_end_idx]))
            val_dates = set(pd.to_datetime(dates[fit_end_idx + self.purge_days :]))
            X_fit, y_fit, d_fit, _ = self._build_sequences(
                train_df,
                feature_cols,
                target_col=target_col,
                allowed_dates=fit_dates,
                require_in_universe=True,
            )
            X_val, y_val, _, _ = self._build_sequences(
                train_df,
                feature_cols,
                target_col=target_col,
                allowed_dates=val_dates,
                require_in_universe=True,
            )
        else:
            X_fit, y_fit, d_fit, _ = self._build_sequences(
                train_df,
                feature_cols,
                target_col=target_col,
                require_in_universe=True,
            )
            X_val, y_val = None, None

        if len(X_fit) < 64:
            # Fallback without universe restriction if training fold is small (e.g. unit tests)
            X_fit, y_fit, d_fit, _ = self._build_sequences(
                train_df,
                feature_cols,
                target_col=target_col,
                require_in_universe=False,
            )
            X_val, y_val = None, None

        if len(X_fit) == 0 or y_fit is None:
            raise ValueError("No valid training sequences constructed for GlobalLSTMModel")

        # Keep most recent samples up to max_train_samples so CPU training stays tractable
        if len(X_fit) > self.max_train_samples:
            order = np.argsort(d_fit)[-self.max_train_samples :]
            X_fit = X_fit[order]
            y_fit = y_fit[order]

        if self.task_type != "classification":
            self.reg_mean_ = float(np.mean(y_fit))
            self.reg_std_ = float(np.std(y_fit)) or 1.0
            y_fit_train = ((y_fit - self.reg_mean_) / self.reg_std_).astype(np.float32)
            y_val_train = (
                ((y_val - self.reg_mean_) / self.reg_std_).astype(np.float32)
                if y_val is not None and len(y_val) > 0
                else None
            )
            criterion: nn.Module = nn.HuberLoss()
        else:
            y_fit_train = y_fit.astype(np.float32)
            y_val_train = y_val.astype(np.float32) if y_val is not None and len(y_val) > 0 else None
            criterion = nn.BCEWithLogitsLoss()

        self.model_ = StockLSTM(
            input_size=len(feature_cols),
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            dropout=self.dropout,
        ).to(self.device)

        optimizer = torch.optim.AdamW(
            self.model_.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )

        X_fit_t = torch.from_numpy(X_fit)
        y_fit_t = torch.from_numpy(y_fit_train)
        n_fit = len(X_fit_t)
        gen = torch.Generator().manual_seed(self.random_seed)

        best_val_loss = float("inf")
        best_state: dict[str, torch.Tensor] | None = None
        stale_epochs = 0

        for _epoch in range(self.epochs):
            self.model_.train()
            perm = torch.randperm(n_fit, generator=gen)
            for i in range(0, n_fit, self.batch_size):
                idx_b = perm[i : i + self.batch_size]
                xb = X_fit_t[idx_b].to(self.device)
                yb = y_fit_t[idx_b].to(self.device)
                optimizer.zero_grad()
                logits = self.model_(xb)
                loss = criterion(logits, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model_.parameters(), max_norm=1.0)
                optimizer.step()

            if X_val is not None and y_val_train is not None and len(X_val) > 0:
                self.model_.eval()
                val_losses: list[float] = []
                with torch.no_grad():
                    for i in range(0, len(X_val), self.batch_size * 2):
                        xb = torch.from_numpy(X_val[i : i + self.batch_size * 2]).to(self.device)
                        yb = torch.from_numpy(y_val_train[i : i + self.batch_size * 2]).to(self.device)
                        val_losses.append(float(criterion(self.model_(xb), yb).item()) * len(xb))
                val_loss = sum(val_losses) / len(X_val)
                if val_loss < best_val_loss - 1e-5:
                    best_val_loss = val_loss
                    best_state = {k: v.detach().cpu().clone() for k, v in self.model_.state_dict().items()}
                    stale_epochs = 0
                else:
                    stale_epochs += 1
                    if stale_epochs >= self.early_stopping_patience:
                        break

        if best_state is not None:
            self.model_.load_state_dict(best_state)

    def predict_scores(
        self,
        test_df: pd.DataFrame,
        feature_cols: list[str],
        history_df: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        if self.model_ is None or self.scaler_ is None:
            raise RuntimeError("GlobalLSTMModel must be fitted before prediction")
        if test_df.empty:
            return pd.DataFrame(columns=["date", "code", "score"])

        test_dates = set(pd.to_datetime(test_df["date"].unique()))
        max_test_date = test_df["date"].max()

        if history_df is not None and not history_df.empty:
            # Strict causality check: history_df must NEVER contain dates beyond max_test_date
            hist = history_df[history_df["date"] <= max_test_date]
            combined = (
                pd.concat([hist, test_df], ignore_index=True)
                .drop_duplicates(subset=["code", "date"], keep="last")
            )
        else:
            combined = test_df

        X_te, _, D_te, C_te = self._build_sequences(
            combined,
            feature_cols,
            target_col=None,
            allowed_dates=test_dates,
            require_in_universe=False,
        )
        if len(X_te) == 0:
            return pd.DataFrame(columns=["date", "code", "score"])

        self.model_.eval()
        preds: list[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(X_te), self.batch_size * 2):
                xb = torch.from_numpy(X_te[i : i + self.batch_size * 2]).to(self.device)
                out = self.model_(xb)
                probs = torch.sigmoid(out).cpu().numpy()
                preds.append(probs)

        scores = np.concatenate(preds, axis=0)
        return pd.DataFrame({"date": pd.to_datetime(D_te), "code": C_te, "score": scores.astype(float)})
