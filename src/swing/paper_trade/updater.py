from __future__ import annotations

import copy
import logging
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from src.swing.config import AppConfig
from src.swing.data.sanitizer import sanitize_ohlcv
from src.swing.data.storage import cache_exists, load_dataframe, save_dataframe
from src.swing.data.yfinance_provider import (
    YFinanceMarketDataProvider,
    _extract_batch_ohlcv,
    align_benchmarks_to_jp_calendar,
)

logger = logging.getLogger(__name__)


def load_cached_10y_data(cfg: AppConfig) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load locally cached 10-year OHLCV, aligned benchmarks, and earnings dates
    without importing any PyTorch / backtest scripts.
    """
    base_provider = YFinanceMarketDataProvider(cfg.data)
    ohlcv_10y_path = Path(cfg.data.raw_dir) / "ohlcv_10y.parquet"
    bench_10y_path = Path(cfg.data.raw_dir) / "benchmarks_raw_10y.parquet"

    if not cache_exists(ohlcv_10y_path) or not cache_exists(bench_10y_path):
        return update_incremental_market_data(cfg, bootstrap_if_missing=True)

    ohlcv = load_dataframe(ohlcv_10y_path)
    ohlcv["date"] = pd.to_datetime(ohlcv["date"]).dt.tz_localize(None).dt.normalize()
    raw_bench = load_dataframe(bench_10y_path)
    trading_dates = ohlcv["date"].drop_duplicates().sort_values()
    aligned_bench = align_benchmarks_to_jp_calendar(
        raw_series={c: raw_bench[c].dropna() for c in raw_bench.columns},
        jp_trading_dates=trading_dates,
        us_shifted_keys=cfg.data.us_shifted_benchmarks,
    )
    earnings = (
        load_dataframe(base_provider.earnings_cache_path)
        if cache_exists(base_provider.earnings_cache_path)
        else pd.DataFrame(columns=["code", "earnings_date", "source"])
    )
    return ohlcv, aligned_bench, earnings


def update_incremental_market_data(
    cfg: AppConfig,
    *,
    incremental_days: int = 10,
    bootstrap_if_missing: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Incrementally fetch the latest `incremental_days` calendar days from yfinance
    and merge into the local 10-year OHLCV & benchmark Parquet caches.

    If `bootstrap_if_missing=True` (e.g. cold GitHub Actions cache), automatically
    bootstraps the JPX master, 450-stock candidate pool, and 10-year history.
    """
    base_provider = YFinanceMarketDataProvider(cfg.data)
    ohlcv_10y_path = Path(cfg.data.raw_dir) / "ohlcv_10y.parquet"
    bench_10y_path = Path(cfg.data.raw_dir) / "benchmarks_raw_10y.parquet"

    if not cache_exists(ohlcv_10y_path) or not cache_exists(bench_10y_path):
        if not bootstrap_if_missing:
            raise FileNotFoundError(
                "10-year cache not found. Run `scripts/verify_train_window.py --fetch-only` first."
            )
        logger.info("Cold cache detected; bootstrapping JPX master, candidate pool, and 10y history...")
        listed = base_provider.fetch_listed_stocks(force_refresh=False)
        pool = base_provider.build_candidate_pool(listed_df=listed, force_refresh=False)
        codes_init = pool["code"].astype(str).tolist()

        cfg_10 = copy.deepcopy(cfg.data)
        cfg_10.lookback_years = 10
        p10 = YFinanceMarketDataProvider(cfg_10)
        p10.ohlcv_cache_path = ohlcv_10y_path
        p10.bench_raw_cache_path = bench_10y_path
        end_dt_b = datetime.now().date()
        start_dt_b = end_dt_b - timedelta(days=int(10 * 365.25) + 45)
        ohlcv_b = p10.fetch_daily_ohlcv(
            codes=codes_init,
            start_date=start_dt_b.strftime("%Y-%m-%d"),
            end_date=end_dt_b.strftime("%Y-%m-%d"),
            force_refresh=False,
        )
        ohlcv_b["date"] = pd.to_datetime(ohlcv_b["date"]).dt.tz_localize(None).dt.normalize()
        td_b = ohlcv_b["date"].drop_duplicates().sort_values()
        bench_b = p10.fetch_benchmarks(
            start_date=start_dt_b.strftime("%Y-%m-%d"),
            end_date=end_dt_b.strftime("%Y-%m-%d"),
            trading_dates=td_b,
            force_refresh=False,
        )
        earnings_b = pd.DataFrame(columns=["code", "earnings_date", "source"])
        return ohlcv_b, bench_b, earnings_b

    ohlcv = load_dataframe(ohlcv_10y_path)
    ohlcv["date"] = pd.to_datetime(ohlcv["date"]).dt.tz_localize(None).dt.normalize()
    raw_bench = load_dataframe(bench_10y_path)

    codes = sorted(ohlcv["code"].astype(str).unique().tolist())
    end_dt = datetime.now().date() + timedelta(days=1)
    last_cached = ohlcv["date"].max().date()
    start_dt = min(last_cached - timedelta(days=3), end_dt - timedelta(days=incremental_days))
    start_str = start_dt.strftime("%Y-%m-%d")
    end_str = end_dt.strftime("%Y-%m-%d")

    logger.info(
        "Incremental yfinance update for %d cached tickers (%s .. %s)...",
        len(codes),
        start_str,
        end_str,
    )
    cfg_tmp = copy.deepcopy(cfg.data)
    p = YFinanceMarketDataProvider(cfg_tmp)

    new_frames: list[pd.DataFrame] = []
    bs = max(50, cfg.data.yf_batch_size)
    for i in range(0, len(codes), bs):
        batch = codes[i : i + bs]
        t2c = {f"{c}.T": c for c in batch}
        raw = p._download_yf_batch(list(t2c.keys()), start=start_str, end=end_str)
        long_df = _extract_batch_ohlcv(raw, t2c)
        if not long_df.empty:
            new_frames.append(long_df)
        if i + bs < len(codes):
            time.sleep(min(1.0, cfg.data.yf_sleep_seconds))

    if new_frames:
        fresh = pd.concat(new_frames, ignore_index=True)
        fresh["date"] = pd.to_datetime(fresh["date"]).dt.tz_localize(None).dt.normalize()

        # Detect split-adjustment mismatches between existing cache and fresh yfinance bars
        # (e.g. yfinance retroactively split-adjusted fresh bars while cache holds pre-split history)
        split_suspects: set[str] = set()
        tail_ctx = ohlcv[ohlcv["date"] >= pd.Timestamp(start_dt) - timedelta(days=15)].copy()
        try:
            overlap = fresh[["code", "date", "close"]].merge(
                tail_ctx[["code", "date", "close"]],
                on=["code", "date"],
                suffixes=("_new", "_old"),
            )
            if not overlap.empty:
                ov_ratio = (overlap["close_new"] / overlap["close_old"] - 1.0).abs()
                split_suspects.update(overlap.loc[ov_ratio > 0.25, "code"].astype(str).unique().tolist())

            # Also check boundary jump between last cached bar before start_dt and first fresh bar
            pre_boundary = tail_ctx[tail_ctx["date"] < pd.Timestamp(start_dt)].sort_values(["code", "date"]).groupby("code")["close"].last()
            first_fresh = fresh.sort_values(["code", "date"]).groupby("code")["close"].first()
            b_cmp = pd.concat([pre_boundary.rename("old"), first_fresh.rename("new")], axis=1).dropna()
            if not b_cmp.empty:
                b_ratio = (b_cmp["new"] / b_cmp["old"] - 1.0).abs()
                split_suspects.update(b_cmp.index[b_ratio > 0.30].astype(str).tolist())
        except Exception as exc:
            logger.debug("Split mismatch pre-check skipped: %s", exc)

        if split_suspects:
            suspect_list = sorted(split_suspects)
            logger.warning(
                "Detected %d ticker(s) with possible split-adjustment mismatch vs cache: %s. "
                "Refreshing full 10y history for affected ticker(s)...",
                len(suspect_list),
                ", ".join(suspect_list[:10]),
            )
            try:
                hist_start = ohlcv["date"].min().strftime("%Y-%m-%d")
                t2c_fix = {f"{c}.T": c for c in suspect_list}
                raw_fix = p._download_yf_batch(list(t2c_fix.keys()), start=hist_start, end=end_str)
                fix_df = _extract_batch_ohlcv(raw_fix, t2c_fix)
                if not fix_df.empty:
                    fix_df["date"] = pd.to_datetime(fix_df["date"]).dt.tz_localize(None).dt.normalize()
                    fix_clean = sanitize_ohlcv(
                        fix_df,
                        max_abs_daily_return=cfg.data.max_abs_daily_return,
                        min_valid_history_days=1,
                    )
                    refreshed_codes = set(fix_clean["code"].astype(str).unique().tolist())
                    if refreshed_codes:
                        ohlcv = ohlcv[~ohlcv["code"].astype(str).isin(refreshed_codes)].copy()
                        ohlcv = pd.concat([ohlcv, fix_clean], ignore_index=True)
                        fresh = fresh[~fresh["code"].astype(str).isin(refreshed_codes)].copy()
                        tail_ctx = ohlcv[ohlcv["date"] >= pd.Timestamp(start_dt) - timedelta(days=15)].copy()
                        logger.info("Refreshed full split-adjusted history for %d ticker(s): %s", len(refreshed_codes), ", ".join(sorted(refreshed_codes)))
            except Exception as exc:
                logger.warning("Full refresh for split-suspect tickers failed (will rely on pre-inference quarantine): %s", exc)

        # Only append/update rows strictly >= start_dt after sanitizing together with tail history
        if not fresh.empty:
            combined_tail = pd.concat([tail_ctx, fresh], ignore_index=True)
            clean_tail = sanitize_ohlcv(
                combined_tail,
                max_abs_daily_return=cfg.data.max_abs_daily_return,
                min_valid_history_days=1,
            )
            older = ohlcv[ohlcv["date"] < pd.Timestamp(start_dt) - timedelta(days=15)].copy()
            ohlcv = (
                pd.concat([older, clean_tail], ignore_index=True)
                .sort_values(["code", "date"])
                .drop_duplicates(subset=["code", "date"], keep="last")
                .reset_index(drop=True)
            )
        else:
            ohlcv = (
                ohlcv.sort_values(["code", "date"])
                .drop_duplicates(subset=["code", "date"], keep="last")
                .reset_index(drop=True)
            )
        save_dataframe(ohlcv, ohlcv_10y_path, index=False)
        logger.info("Updated OHLCV cache: %d rows, latest date=%s", len(ohlcv), ohlcv["date"].max().strftime("%Y-%m-%d"))

    # Incremental benchmark update
    bench_series: dict[str, pd.Series] = {}
    for col in raw_bench.columns:
        bench_series[col] = raw_bench[col].dropna()

    for name, ticker in cfg.data.benchmarks.items():
        df_t = p._download_yf_batch([ticker], start=start_str, end=end_str)
        if df_t is None or df_t.empty:
            continue
        if isinstance(df_t.columns, pd.MultiIndex):
            if ticker in df_t.columns.get_level_values(0):
                df_t = df_t[ticker]
            else:
                df_t.columns = df_t.columns.get_level_values(0)
        cols_lower = {str(c).lower(): c for c in df_t.columns}
        if "close" not in cols_lower:
            continue
        s = df_t[cols_lower["close"]].dropna().copy()
        idx = pd.to_datetime(s.index)
        if getattr(idx, "tz", None) is not None:
            idx = idx.tz_localize(None)
        s.index = idx.normalize()
        if name in bench_series:
            merged_s = pd.concat([bench_series[name], s])
            merged_s = merged_s[~merged_s.index.duplicated(keep="last")].sort_index()
            bench_series[name] = merged_s
        else:
            bench_series[name] = s[~s.index.duplicated(keep="last")].sort_index()

    updated_raw_bench = pd.DataFrame(bench_series)
    updated_raw_bench.index.name = "date"
    save_dataframe(updated_raw_bench, bench_10y_path, index=True)

    trading_dates = ohlcv["date"].drop_duplicates().sort_values()
    aligned_bench = align_benchmarks_to_jp_calendar(
        raw_series={c: updated_raw_bench[c].dropna() for c in updated_raw_bench.columns},
        jp_trading_dates=trading_dates,
        us_shifted_keys=cfg.data.us_shifted_benchmarks,
    )

    earnings = (
        load_dataframe(base_provider.earnings_cache_path)
        if cache_exists(base_provider.earnings_cache_path)
        else pd.DataFrame(columns=["code", "earnings_date", "source"])
    )
    return ohlcv, aligned_bench, earnings
