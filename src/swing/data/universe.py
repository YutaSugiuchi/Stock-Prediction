from __future__ import annotations

import io
import re
from typing import Iterable

import numpy as np
import pandas as pd


DOMESTIC_EQUITY_MARKETS = (
    "プライム（内国株式）",
    "スタンダード（内国株式）",
    "グロース（内国株式）",
)


def parse_jpx_listed_excel(raw_bytes: bytes) -> pd.DataFrame:
    """Parse JPX official 'data_j.xls/xlsx' into a normalized domestic equity master table."""
    df = pd.read_excel(io.BytesIO(raw_bytes))
    col_map: dict[str, str] = {}
    used_targets: set[str] = set()
    for col in df.columns:
        s = str(col).strip()
        target: str | None = None
        if s == "コード":
            target = "code"
        elif s == "銘柄名":
            target = "name"
        elif "市場・商品区分" in s:
            target = "market"
        elif s == "33業種区分":
            target = "sector33"
        elif s == "規模区分":
            target = "size_category"

        if target is not None and target not in used_targets:
            col_map[col] = target
            used_targets.add(target)

    df = df.rename(columns=col_map)
    # Keep only unique column names in case unexpected duplicates exist
    df = df.loc[:, ~df.columns.duplicated()].copy()
    required = ["code", "name", "market"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Unexpected JPX Excel schema; missing columns {missing}")

    if "sector33" not in df.columns:
        df["sector33"] = "Unknown"
    if "size_category" not in df.columns:
        df["size_category"] = ""

    # Keep only domestic common equities (exclude ETF, REIT, ETN, PRO Market, foreign stocks)
    df["market"] = df["market"].astype(str).str.strip()
    df = df[df["market"].isin(DOMESTIC_EQUITY_MARKETS)].copy()

    # Normalize TSE ticker codes (4-digit numeric or 2024+ alphanumeric like 130A)
    df["code"] = (
        df["code"]
        .astype(str)
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
        .str.upper()
    )
    valid_code = df["code"].str.match(r"^[0-9A-Z]{4}$")
    df = df[valid_code].copy()

    df["name"] = df["name"].astype(str).str.strip()
    df["sector33"] = df["sector33"].astype(str).str.strip()
    df["size_category"] = df["size_category"].astype(str).str.strip()

    return (
        df[["code", "name", "market", "sector33", "size_category"]]
        .drop_duplicates(subset=["code"])
        .sort_values("code")
        .reset_index(drop=True)
    )


def apply_point_in_time_universe(
    ohlcv: pd.DataFrame,
    min_avg_turnover_jpy: float = 500_000_000.0,
    min_price_jpy: float = 500.0,
    turnover_window_days: int = 20,
    max_universe_size: int = 350,
) -> pd.DataFrame:
    """Apply strict point-in-time liquidity and price screening per trading day.

    For every trading date `t`, eligibility is computed exclusively from data
    available on or before date `t`:
      - `avg_turnover_20d`: trailing `turnover_window_days` mean of `close * volume`
      - `close >= min_price_jpy`
      - `avg_turnover_20d >= min_avg_turnover_jpy`
      - top `max_universe_size` stocks ranked by `avg_turnover_20d` on date `t`
    """
    if ohlcv.empty:
        out = ohlcv.copy()
        for col in ("turnover", "avg_turnover_20d", "turnover_rank", "in_universe"):
            out[col] = pd.Series(dtype=float if col != "in_universe" else bool)
        return out

    df = ohlcv.sort_values(["code", "date"]).copy()
    df["turnover"] = df["close"] * df["volume"]
    df["avg_turnover_20d"] = (
        df.groupby("code")["turnover"]
        .transform(
            lambda s: s.rolling(
                window=turnover_window_days,
                min_periods=turnover_window_days,
            ).mean()
        )
    )

    eligible = (
        df["avg_turnover_20d"].notna()
        & (df["avg_turnover_20d"] >= min_avg_turnover_jpy)
        & (df["close"] >= min_price_jpy)
    )

    # Rank only eligible stocks within each date using descending trailing turnover
    rank_input = df["avg_turnover_20d"].where(eligible, np.nan)
    df["turnover_rank"] = rank_input.groupby(df["date"]).rank(
        method="first", ascending=False
    )
    df["in_universe"] = eligible & (df["turnover_rank"] <= max_universe_size)
    return df.reset_index(drop=True)


def summarize_universe_coverage(df_with_universe: pd.DataFrame) -> dict[str, float]:
    """Return summary diagnostics of the daily dynamic universe."""
    if df_with_universe.empty or "in_universe" not in df_with_universe.columns:
        return {"total_codes": 0, "avg_daily_universe": 0.0, "min_daily_universe": 0, "max_daily_universe": 0}
    daily_counts = df_with_universe.groupby("date")["in_universe"].sum()
    return {
        "total_codes": int(df_with_universe["code"].nunique()),
        "avg_daily_universe": float(daily_counts.mean()),
        "min_daily_universe": int(daily_counts.min()),
        "max_daily_universe": int(daily_counts.max()),
        "latest_daily_universe": int(daily_counts.iloc[-1]),
    }
