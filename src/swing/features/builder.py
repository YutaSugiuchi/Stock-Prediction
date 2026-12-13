from __future__ import annotations

import numpy as np
import pandas as pd

from src.swing.config import FeaturesConfig, TargetConfig


# Strictly excluded from model features (metadata, raw absolute prices, and future targets)
NON_FEATURE_PREFIXES = ("fwd_", "target")
META_AND_RAW_COLS = {
    "date",
    "code",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "turnover",
    "avg_turnover_20d",
    "turnover_rank",
    "in_universe",
    "is_earnings_blackout",
    "is_volatility_blackout",
    "entry_allowed_by_event",
    "atr_14",
    "nikkei_close",
    "topix_etf_close",
    "usdjpy_close",
    "us10y_close",
    "vix_close",
}


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return strictly causal, scale-invariant feature columns.

    Guaranteed NEVER to include raw prices, future returns (`fwd_*`), or targets.
    """
    cols: list[str] = []
    for c in df.columns:
        cl = str(c).lower()
        if cl in META_AND_RAW_COLS:
            continue
        if any(cl.startswith(p) for p in NON_FEATURE_PREFIXES):
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            cols.append(c)
    return cols


def build_features_and_targets(
    ohlcv_with_filters: pd.DataFrame,
    benchmarks_df: pd.DataFrame,
    feat_cfg: FeaturesConfig,
    target_cfg: TargetConfig,
) -> pd.DataFrame:
    """Build cross-stock comparable normalized features and next-open-anchored targets.

    Causality guarantees:
    - Every feature at date `t` uses ONLY OHLCV on or before date `t`, plus
      benchmark values already aligned without timezone look-ahead.
    - Cross-sectional ranks at date `t` use ONLY stocks in the universe on date `t`.
    - Targets are computed from `open[t+1]` (realistic next-day open entry) to
      `close[t+horizon_days]` so labels match the simulator's execution price.
    """
    df = ohlcv_with_filters.sort_values(["code", "date"]).copy()
    if df.empty:
        return df

    eps = 1e-9
    g = df.groupby("code", group_keys=False)

    prev_close = g["close"].shift(1)

    # 1) Multi-horizon price returns
    for w in feat_cfg.return_windows:
        df[f"ret_{w}d"] = g["close"].pct_change(w)

    # 2) Intraday candle & gap structure (scale-free)
    df["gap_1d"] = (df["open"] / prev_close) - 1.0
    df["intraday_ret"] = (df["close"] / df["open"]) - 1.0
    df["hl_range_pct"] = (df["high"] - df["low"]) / (df["close"] + eps)
    df["close_pos_in_bar"] = (df["close"] - df["low"]) / (df["high"] - df["low"] + eps)
    df["upper_shadow_pct"] = (df["high"] - np.maximum(df["open"], df["close"])) / (df["close"] + eps)
    df["lower_shadow_pct"] = (np.minimum(df["open"], df["close"]) - df["low"]) / (df["close"] + eps)

    # 3) Moving average deviations & trend structure
    sma_cache: dict[int, pd.Series] = {}
    for w in feat_cfg.sma_windows:
        sma = g["close"].transform(lambda s, win=w: s.rolling(win, min_periods=win).mean())
        sma_cache[w] = sma
        df[f"sma_dev_{w}"] = (df["close"] / (sma + eps)) - 1.0

    if 5 in sma_cache and 20 in sma_cache:
        df["sma_spread_5_20"] = (sma_cache[5] / (sma_cache[20] + eps)) - 1.0
    if 20 in sma_cache and 60 in sma_cache:
        df["sma_spread_20_60"] = (sma_cache[20] / (sma_cache[60] + eps)) - 1.0

    roll_high_20 = g["high"].transform(lambda s: s.rolling(20, min_periods=10).max())
    roll_low_20 = g["low"].transform(lambda s: s.rolling(20, min_periods=10).min())
    df["dist_from_20d_high"] = (df["close"] / (roll_high_20 + eps)) - 1.0
    df["dist_from_20d_low"] = (df["close"] / (roll_low_20 + eps)) - 1.0

    # 4) Volatility (ATR%, realized vol, Bollinger %B)
    tr = np.maximum(
        df["high"] - df["low"],
        np.maximum(
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ),
    )
    df["atr_14"] = tr.groupby(df["code"]).transform(
        lambda s: s.rolling(feat_cfg.atr_window, min_periods=feat_cfg.atr_window).mean()
    )
    df["atr_pct_14"] = df["atr_14"] / (df["close"] + eps)

    ret_1 = df["ret_1d"] if "ret_1d" in df.columns else g["close"].pct_change(1)
    rv5 = ret_1.groupby(df["code"]).transform(lambda s: s.rolling(5, min_periods=5).std())
    rv20 = ret_1.groupby(df["code"]).transform(
        lambda s: s.rolling(feat_cfg.vol_window, min_periods=feat_cfg.vol_window).std()
    )
    df["realized_vol_20"] = rv20
    df["vol_expansion_5_20"] = rv5 / (rv20 + eps)

    sma20 = sma_cache.get(20)
    if sma20 is None:
        sma20 = g["close"].transform(lambda s: s.rolling(20, min_periods=20).mean())
    std20 = g["close"].transform(lambda s: s.rolling(20, min_periods=20).std())
    bb_upper = sma20 + 2.0 * std20
    bb_lower = sma20 - 2.0 * std20
    df["bb_pct_b"] = (df["close"] - bb_lower) / (bb_upper - bb_lower + eps)

    # 5) RSI (Wilder-like rolling mean)
    delta = g["close"].diff(1)
    gain = delta.clip(lower=0.0).groupby(df["code"]).transform(
        lambda s: s.rolling(feat_cfg.rsi_window, min_periods=feat_cfg.rsi_window).mean()
    )
    loss = (-delta.clip(upper=0.0)).groupby(df["code"]).transform(
        lambda s: s.rolling(feat_cfg.rsi_window, min_periods=feat_cfg.rsi_window).mean()
    )
    df["rsi_14"] = (100.0 - (100.0 / (1.0 + gain / (loss + eps)))) / 100.0

    # 6) Volume & liquidity ratios (scale-free across stocks)
    avg_vol_20 = g["volume"].transform(
        lambda s: s.rolling(feat_cfg.vol_window, min_periods=feat_cfg.vol_window).mean()
    )
    df["log_vol_ratio_20"] = np.log1p(df["volume"] / (avg_vol_20 + 1.0))

    turnover = df["close"] * df["volume"]
    turn_5 = turnover.groupby(df["code"]).transform(lambda s: s.rolling(5, min_periods=5).mean())
    turn_20 = turnover.groupby(df["code"]).transform(lambda s: s.rolling(20, min_periods=20).mean())
    df["turnover_ratio_5_20"] = turn_5 / (turn_20 + eps)
    df["log_turnover_20"] = np.log1p(turn_20.clip(lower=0.0))

    # 7) Benchmarks, Relative Strength vs Nikkei/TOPIX, and Macro context
    bench = benchmarks_df.copy()
    bench.index = pd.to_datetime(bench.index).tz_localize(None).normalize()
    bench = bench.sort_index()

    bench_feats = pd.DataFrame(index=bench.index)
    if "nikkei_close" in bench.columns:
        nk = bench["nikkei_close"]
        bench_feats["nikkei_close"] = nk
        for w in sorted(set(feat_cfg.rs_windows + [1, 5, 20])):
            bench_feats[f"nikkei_ret_{w}d"] = nk.pct_change(w)
        nk_sma20 = nk.rolling(20, min_periods=20).mean()
        bench_feats["nikkei_sma_dev_20"] = (nk / (nk_sma20 + eps)) - 1.0
        bench_feats["nikkei_vol_20"] = nk.pct_change(1).rolling(20, min_periods=20).std()

    if "topix_etf_close" in bench.columns:
        tp = bench["topix_etf_close"]
        bench_feats["topix_etf_close"] = tp
        for w in feat_cfg.rs_windows:
            bench_feats[f"topix_ret_{w}d"] = tp.pct_change(w)

    if "usdjpy_close" in bench.columns:
        fx = bench["usdjpy_close"]
        bench_feats["usdjpy_ret_5d"] = fx.pct_change(5)
        bench_feats["usdjpy_ret_20d"] = fx.pct_change(20)

    if "us10y_close" in bench.columns:
        u10 = bench["us10y_close"]
        bench_feats["us10y_diff_5d"] = u10.diff(5)

    if "vix_close" in bench.columns:
        vx = bench["vix_close"]
        bench_feats["vix_level_norm"] = vx / 20.0
        bench_feats["vix_ret_5d"] = vx.pct_change(5)

    bench_feats = bench_feats.reset_index().rename(columns={"index": "date"})
    df = df.merge(bench_feats, on="date", how="left")

    # Relative strength (stock return minus index return)
    for w in feat_cfg.rs_windows:
        if f"ret_{w}d" in df.columns and f"nikkei_ret_{w}d" in df.columns:
            df[f"rs_nikkei_{w}d"] = df[f"ret_{w}d"] - df[f"nikkei_ret_{w}d"]
        if f"ret_{w}d" in df.columns and f"topix_ret_{w}d" in df.columns:
            df[f"rs_topix_{w}d"] = df[f"ret_{w}d"] - df[f"topix_ret_{w}d"]

    # Calendar cyclical features
    df["dow_sin"] = np.sin(2 * np.pi * df["date"].dt.dayofweek / 5.0)
    df["dow_cos"] = np.cos(2 * np.pi * df["date"].dt.dayofweek / 5.0)

    # 8) Cross-sectional percentile ranks within each trading day (strictly same-day)
    cs_source_cols = [
        c
        for c in ("ret_5d", "ret_20d", "atr_pct_14", "log_vol_ratio_20", "rs_nikkei_20d", "sma_dev_20")
        if c in df.columns
    ]
    universe_mask = df["in_universe"].fillna(False) if "in_universe" in df.columns else pd.Series(True, index=df.index)
    for c in cs_source_cols:
        # Compute percentile rank using only same-day universe members (no future info)
        masked_vals = df[c].where(universe_mask, np.nan)
        df[f"cs_rank_{c}"] = masked_vals.groupby(df["date"]).rank(pct=True)

    # 9) Future targets anchored to NEXT trading day's OPEN (no close-to-close fantasy!)
    df = df.sort_values(["code", "date"]).reset_index(drop=True)
    g2 = df.groupby("code", group_keys=False)
    h = int(target_cfg.horizon_days)
    next_open = g2["open"].shift(-1)
    future_close = g2["close"].shift(-h)
    df["fwd_entry_open"] = next_open
    df["fwd_ret_h"] = (future_close / (next_open + eps)) - 1.0

    # Benchmark forward return over matching window (t -> t+h; approximated on Nikkei close)
    if "nikkei_close" in df.columns:
        nk_now = df["nikkei_close"]
        nk_future = g2["nikkei_close"].shift(-h)
        df["fwd_nikkei_ret_h"] = (nk_future / (nk_now + eps)) - 1.0
        df["fwd_excess_ret_h"] = df["fwd_ret_h"] - df["fwd_nikkei_ret_h"]
    else:
        df["fwd_nikkei_ret_h"] = 0.0
        df["fwd_excess_ret_h"] = df["fwd_ret_h"]

    # Construct primary target column according to target_cfg.mode
    if target_cfg.mode == "excess_return_positive":
        df["target"] = np.where(
            df["fwd_excess_ret_h"].notna(),
            (df["fwd_excess_ret_h"] > 0.0).astype(float),
            np.nan,
        )
    elif target_cfg.mode == "return_threshold":
        df["target"] = np.where(
            df["fwd_ret_h"].notna(),
            (df["fwd_ret_h"] >= target_cfg.threshold_return).astype(float),
            np.nan,
        )
    elif target_cfg.mode == "excess_return_reg":
        df["target"] = df["fwd_excess_ret_h"]
    else:
        raise ValueError(f"Unsupported target mode: {target_cfg.mode}")

    # Replace infinities cleanly
    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].replace([np.inf, -np.inf], np.nan)
    return df
