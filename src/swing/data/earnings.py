from __future__ import annotations

import numpy as np
import pandas as pd

from src.swing.config import EarningsFilterConfig


def apply_earnings_and_volatility_filter(
    df: pd.DataFrame,
    earnings_df: pd.DataFrame | None,
    cfg: EarningsFilterConfig,
) -> pd.DataFrame:
    """Flag blackout dates around earnings announcements (+-N business days) and
    apply a point-in-time abnormal volatility/gap fallback filter.

    All fallback signals use ONLY information observed on or before date `t`
    (zero look-ahead). Earnings blackout masks [E - exclude_days_before,
    E + exclude_days_after] in trading-day index units.
    """
    out = df.sort_values(["code", "date"]).copy()
    if out.empty:
        out["is_earnings_blackout"] = pd.Series(dtype=bool)
        out["is_volatility_blackout"] = pd.Series(dtype=bool)
        out["entry_allowed_by_event"] = pd.Series(dtype=bool)
        return out

    # 1) Known earnings dates blackout (+-N trading days on the market calendar)
    trading_dates = np.sort(out["date"].unique())
    blackout_pairs: set[tuple[str, pd.Timestamp]] = set()

    if earnings_df is not None and not earnings_df.empty:
        edf = earnings_df.copy()
        edf["code"] = edf["code"].astype(str).str.strip()
        edf["earnings_date"] = pd.to_datetime(edf["earnings_date"], errors="coerce")
        if getattr(edf["earnings_date"].dt, "tz", None) is not None:
            edf["earnings_date"] = edf["earnings_date"].dt.tz_localize(None)
        edf["earnings_date"] = edf["earnings_date"].dt.normalize()
        edf = edf.dropna(subset=["code", "earnings_date"])

        valid_codes = set(out["code"].unique())
        edf = edf[edf["code"].isin(valid_codes)]

        n_dates = len(trading_dates)
        for row in edf.itertuples(index=False):
            e_dt = np.datetime64(row.earnings_date)
            # Position where e_dt would be inserted in trading_dates
            pos = int(np.searchsorted(trading_dates, e_dt, side="left"))
            if pos < n_dates and trading_dates[pos] == e_dt:
                # Exact trading day match: [pos - before, pos + after]
                start_i = max(0, pos - cfg.exclude_days_before)
                end_i = min(n_dates - 1, pos + cfg.exclude_days_after)
            else:
                # Weekend/holiday earnings: cover before trading days prior to pos
                # and after trading days starting from pos
                start_i = max(0, pos - cfg.exclude_days_before)
                end_i = min(n_dates - 1, pos + cfg.exclude_days_after - 1)
            for idx in range(start_i, end_i + 1):
                blackout_pairs.add((row.code, pd.Timestamp(trading_dates[idx])))

    if blackout_pairs:
        key_index = pd.MultiIndex.from_arrays([out["code"], out["date"]])
        blackout_index = pd.MultiIndex.from_tuples(list(blackout_pairs))
        out["is_earnings_blackout"] = key_index.isin(blackout_index)
    else:
        out["is_earnings_blackout"] = False

    # 2) Point-in-time abnormal volatility / gap fallback filter
    if cfg.enable_volatility_fallback:
        prev_close = out.groupby("code")["close"].shift(1)
        gap_abs = ((out["open"] / prev_close) - 1.0).abs()
        prev_gap_abs = gap_abs.groupby(out["code"]).shift(1)
        daily_ret_abs = ((out["close"] / prev_close) - 1.0).abs()

        # True Range & ATR14 (strictly causal)
        tr = np.maximum(
            out["high"] - out["low"],
            np.maximum(
                (out["high"] - prev_close).abs(),
                (out["low"] - prev_close).abs(),
            ),
        )
        atr14 = tr.groupby(out["code"]).transform(lambda s: s.rolling(14, min_periods=5).mean())
        atr_pct = atr14 / out["close"]

        avg_vol20 = out.groupby("code")["volume"].transform(
            lambda s: s.rolling(20, min_periods=10).mean().shift(1)
        )
        vol_ratio = out["volume"] / avg_vol20.replace(0, np.nan)

        abnormal_gap = (gap_abs > cfg.fallback_max_abs_gap_pct) | (
            prev_gap_abs > cfg.fallback_max_abs_gap_pct
        )
        abnormal_atr = atr_pct > cfg.fallback_max_atr_pct
        abnormal_vol_move = (vol_ratio > cfg.fallback_max_volume_spike) & (
            daily_ret_abs > cfg.fallback_spike_min_abs_ret
        )
        out["is_volatility_blackout"] = (
            abnormal_gap.fillna(False)
            | abnormal_atr.fillna(False)
            | abnormal_vol_move.fillna(False)
        )
    else:
        out["is_volatility_blackout"] = False

    out["entry_allowed_by_event"] = ~(
        out["is_earnings_blackout"] | out["is_volatility_blackout"]
    )
    return out.reset_index(drop=True)
