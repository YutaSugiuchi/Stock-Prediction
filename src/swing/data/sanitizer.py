from __future__ import annotations

import numpy as np
import pandas as pd


OHLCV_COLUMNS = ["date", "code", "open", "high", "low", "close", "volume"]


def sanitize_ohlcv(
    df: pd.DataFrame,
    max_abs_daily_return: float = 0.35,
    min_valid_history_days: int = 60,
) -> pd.DataFrame:
    """Clean split-adjusted OHLCV data to prevent split/corrupt-tick artifacts.

    Rules:
    1. Enforce columns ['date', 'code', 'open', 'high', 'low', 'close', 'volume']
       with tz-naive normalized dates.
    2. Drop non-positive prices, negative volume, or NaN prices.
    3. Drop severely inconsistent OHLC rows (high < low or negative spread beyond
       tiny rounding noise), and clamp tiny float precision discrepancies.
    4. Remove extreme one-day price spikes (|ret| > max_abs_daily_return) that
       indicate unadjusted splits or corrupted ticks, while keeping legitimate
       trading days.
    5. Remove tickers with fewer than `min_valid_history_days` clean rows.
    """
    if df.empty:
        return pd.DataFrame(columns=OHLCV_COLUMNS)

    out = df.copy()
    out.columns = [str(c).lower() for c in out.columns]
    missing = [c for c in OHLCV_COLUMNS if c not in out.columns]
    if missing:
        raise ValueError(f"Missing required OHLCV columns: {missing}")

    out = out[OHLCV_COLUMNS].copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    if getattr(out["date"].dt, "tz", None) is not None:
        out["date"] = out["date"].dt.tz_localize(None)
    out["date"] = out["date"].dt.normalize()
    out["code"] = out["code"].astype(str).str.strip()

    for col in ("open", "high", "low", "close", "volume"):
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out = out.dropna(subset=["date", "code", "open", "high", "low", "close", "volume"])
    out = out[
        (out["open"] > 0)
        & (out["high"] > 0)
        & (out["low"] > 0)
        & (out["close"] > 0)
        & (out["volume"] >= 0)
    ]

    # Reject clearly broken bars where high < low by more than 0.1%
    valid_hl = out["high"] >= out["low"] * 0.999
    out = out[valid_hl].copy()

    # Clamp minor floating-point adjustment artifacts so low <= min(open, close) <= max(open, close) <= high
    bar_max = np.maximum(out["open"].to_numpy(), out["close"].to_numpy())
    bar_min = np.minimum(out["open"].to_numpy(), out["close"].to_numpy())
    out["high"] = np.maximum(out["high"].to_numpy(), bar_max)
    out["low"] = np.minimum(out["low"].to_numpy(), bar_min)

    # Deduplicate and sort
    out = out.sort_values(["code", "date"]).drop_duplicates(subset=["code", "date"], keep="last")

    # Detect and drop corrupted tick spikes (e.g. unadjusted splits / bad prints)
    if max_abs_daily_return is not None and max_abs_daily_return > 0:
        prev_close = out.groupby("code")["close"].shift(1)
        daily_ret = (out["close"] / prev_close) - 1.0
        # Drop bars with implausible single-day jumps (beyond TSE daily price limit ~30% + margin)
        bad_spike = daily_ret.abs() > max_abs_daily_return
        # Also drop zero-volume bars that sit right on a price jump
        bad_zero_vol = (out["volume"] == 0) & (daily_ret.abs() > 0.05)
        out = out[~(bad_spike | bad_zero_vol)].copy()

    # Enforce minimum clean history length per ticker
    if min_valid_history_days > 1:
        counts = out.groupby("code")["date"].transform("count")
        out = out[counts >= min_valid_history_days].copy()

    return out.reset_index(drop=True)


def sanitize_benchmark_series(
    series: pd.Series,
    *,
    max_abs_daily_return: float = 0.35,
) -> pd.Series:
    """Strictly causal spike filter for price-level benchmark series (e.g. Nikkei, TOPIX ETF, FX).

    Drops observations that jump by more than `max_abs_daily_return` relative to the
    most recent clean observation (such as temporary 10:1 Yahoo Finance split-adjustment
    glitches on ETFs like 1306.T), without peeking at any future dates.
    """
    if series is None or series.empty:
        return pd.Series(dtype=float)

    s = pd.to_numeric(series, errors="coerce").dropna().copy()
    if s.empty:
        return pd.Series(dtype=float)

    idx = pd.to_datetime(s.index, errors="coerce")
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    s.index = idx.normalize()
    s = s[~s.index.duplicated(keep="last")].sort_index()
    s = s[s > 0.0]
    if s.empty or max_abs_daily_return is None or max_abs_daily_return <= 0:
        return s

    keep_mask = np.zeros(len(s), dtype=bool)
    vals = s.to_numpy(dtype=float)
    last_clean: float | None = None
    for i, val in enumerate(vals):
        if not np.isfinite(val) or val <= 0.0:
            continue
        if last_clean is None:
            keep_mask[i] = True
            last_clean = val
            continue
        rel_chg = abs((val / last_clean) - 1.0)
        if rel_chg <= max_abs_daily_return:
            keep_mask[i] = True
            last_clean = val
    return s.iloc[keep_mask]
