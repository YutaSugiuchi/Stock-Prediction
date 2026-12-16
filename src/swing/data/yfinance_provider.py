from __future__ import annotations

import logging
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import urljoin

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from bs4 import BeautifulSoup

from src.swing.config import DataConfig
from src.swing.data.provider import MarketDataProvider
from src.swing.data.sanitizer import OHLCV_COLUMNS, sanitize_benchmark_series, sanitize_ohlcv
from src.swing.data.storage import cache_exists, load_dataframe, save_dataframe
from src.swing.data.universe import parse_jpx_listed_excel

logger = logging.getLogger(__name__)


def align_benchmarks_to_jp_calendar(
    raw_series: dict[str, pd.Series],
    jp_trading_dates: pd.DatetimeIndex,
    us_shifted_keys: list[str] | set[str],
) -> pd.DataFrame:
    """Align benchmark series to Japan trading dates without timezone look-ahead.

    - For Japan/FX series: use latest observation with `obs_date <= jp_date`.
    - For US-session series (`us_shifted_keys`, e.g. `^TNX`, `^VIX`):
      US close on date D finishes at ~06:00 JST on D+1, which is AFTER Japan
      close (15:30 JST) on date D. Therefore we enforce strict inequality
      `obs_date < jp_date` (`allow_exact_matches=False`) via `merge_asof`.
    """
    jp_dates = pd.DatetimeIndex(pd.to_datetime(jp_trading_dates)).tz_localize(None).normalize()
    jp_dates = jp_dates.drop_duplicates().sort_values()
    base = pd.DataFrame({"date": jp_dates})

    us_set = set(us_shifted_keys)
    # Volatility/yield series (e.g. VIX, US10Y) can legitimately move >35% in crises;
    # apply split/bad-tick spike sanitization to equity indices & FX price-level series.
    skip_spike_keys = {"vix", "us10y"}
    for name, series in raw_series.items():
        if series is None or series.empty:
            base[f"{name}_close"] = np.nan
            continue
        if name not in skip_spike_keys:
            s = sanitize_benchmark_series(series, max_abs_daily_return=0.35)
        else:
            s = series.dropna().copy()
            idx = pd.to_datetime(s.index)
            if getattr(idx, "tz", None) is not None:
                idx = idx.tz_localize(None)
            s.index = idx.normalize()
            s = s[~s.index.duplicated(keep="last")].sort_index()
        if s.empty:
            base[f"{name}_close"] = np.nan
            continue
        rhs = pd.DataFrame({"obs_date": s.index, f"{name}_close": s.to_numpy(dtype=float)})

        merged = pd.merge_asof(
            base[["date"]],
            rhs,
            left_on="date",
            right_on="obs_date",
            direction="backward",
            allow_exact_matches=(name not in us_set),
        )
        base[f"{name}_close"] = merged[f"{name}_close"].to_numpy()

    return base.set_index("date")


def _extract_batch_ohlcv(raw: pd.DataFrame, ticker_to_code: dict[str, str]) -> pd.DataFrame:
    """Convert yfinance multi-ticker DataFrame into long-form OHLCV."""
    if raw is None or raw.empty:
        return pd.DataFrame(columns=OHLCV_COLUMNS)

    frames: list[pd.DataFrame] = []
    if isinstance(raw.columns, pd.MultiIndex):
        level0 = set(raw.columns.get_level_values(0))
        level1 = set(raw.columns.get_level_values(1))
        for ticker, code in ticker_to_code.items():
            sub = None
            if ticker in level0:
                sub = raw[ticker].copy()
            elif ticker in level1:
                sub = raw.xs(ticker, axis=1, level=1).copy()
            if sub is None or sub.empty:
                continue
            sub.columns = [str(c).lower() for c in sub.columns]
            if not {"open", "high", "low", "close", "volume"}.issubset(sub.columns):
                continue
            sub = sub[["open", "high", "low", "close", "volume"]].dropna(subset=["close"])
            if sub.empty:
                continue
            sub = sub.reset_index()
            date_col = sub.columns[0]
            sub = sub.rename(columns={date_col: "date"})
            sub["code"] = code
            frames.append(sub[OHLCV_COLUMNS])
    else:
        # Single ticker download
        if len(ticker_to_code) == 1:
            code = next(iter(ticker_to_code.values()))
            sub = raw.copy()
            sub.columns = [str(c).lower() for c in sub.columns]
            if {"open", "high", "low", "close", "volume"}.issubset(sub.columns):
                sub = sub[["open", "high", "low", "close", "volume"]].dropna(subset=["close"])
                if not sub.empty:
                    sub = sub.reset_index()
                    date_col = sub.columns[0]
                    sub = sub.rename(columns={date_col: "date"})
                    sub["code"] = code
                    frames.append(sub[OHLCV_COLUMNS])

    if not frames:
        return pd.DataFrame(columns=OHLCV_COLUMNS)
    return pd.concat(frames, ignore_index=True)


class YFinanceMarketDataProvider(MarketDataProvider):
    """JPX + yfinance MarketDataProvider with local Parquet caching & rate-limit backoff."""

    def __init__(self, cfg: DataConfig) -> None:
        self.cfg = cfg
        self.raw_dir = Path(cfg.raw_dir)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.jpx_cache_path = self.raw_dir / "jpx_listed.parquet"
        self.pool_cache_path = self.raw_dir / "candidate_pool.parquet"
        self.ohlcv_cache_path = self.raw_dir / "ohlcv.parquet"
        self.bench_raw_cache_path = self.raw_dir / "benchmarks_raw.parquet"
        self.earnings_cache_path = self.raw_dir / "earnings_dates.parquet"

    def _is_cache_fresh(self, path: Path) -> bool:
        if not path.exists():
            return False
        age_hours = (time.time() - path.stat().st_mtime) / 3600.0
        return age_hours <= self.cfg.cache_max_age_hours

    def _resolve_jpx_excel_url(self) -> str:
        url = self.cfg.jpx_list_url
        if url.lower().endswith((".xls", ".xlsx")):
            return url
        resp = requests.get(url, timeout=30, headers={"User-Agent": "Mozilla/5.0"})
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        for a in soup.find_all("a", href=True):
            href = str(a["href"])
            if "data_j.xls" in href.lower():
                return urljoin(url, href)
        for a in soup.find_all("a", href=True):
            href = str(a["href"])
            if href.lower().endswith((".xls", ".xlsx")):
                return urljoin(url, href)
        raise RuntimeError(f"Could not find data_j.xls link on JPX page: {url}")

    def fetch_listed_stocks(self, force_refresh: bool = False) -> pd.DataFrame:
        if not force_refresh and cache_exists(self.jpx_cache_path):
            logger.info("Loading JPX listed stocks from cache: %s", self.jpx_cache_path)
            return load_dataframe(self.jpx_cache_path)

        excel_url = self._resolve_jpx_excel_url()
        logger.info("Downloading JPX listed stocks master from %s", excel_url)
        resp = requests.get(
            excel_url,
            timeout=30,
            headers={"User-Agent": "Mozilla/5.0"},
        )
        resp.raise_for_status()
        df = parse_jpx_listed_excel(resp.content)
        saved = save_dataframe(df, self.jpx_cache_path, index=False)
        logger.info("Cached %d domestic listed stocks to %s", len(df), saved)
        return df

    def _download_yf_batch(
        self,
        tickers: list[str],
        *,
        start: str | None = None,
        end: str | None = None,
        period: str | None = None,
    ) -> pd.DataFrame:
        kwargs: dict = {
            "tickers": tickers,
            "auto_adjust": True,
            "group_by": "ticker",
            "progress": False,
            "threads": True,
        }
        if period is not None:
            kwargs["period"] = period
        else:
            kwargs["start"] = start
            kwargs["end"] = end

        last_exc: Exception | None = None
        for attempt in range(1, self.cfg.yf_max_retries + 1):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    return yf.download(**kwargs)
            except Exception as exc:
                last_exc = exc
                wait = self.cfg.yf_sleep_seconds * (2 ** (attempt - 1))
                logger.warning("yfinance batch failed (attempt %d): %s; retrying in %.1fs", attempt, exc, wait)
                time.sleep(wait)
        logger.error("yfinance batch permanently failed for %d tickers: %s", len(tickers), last_exc)
        return pd.DataFrame()

    def build_candidate_pool(
        self,
        listed_df: pd.DataFrame | None = None,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """Stage-1 coarse liquidity screen to pick ~450 liquid TSE stocks for 5-year history fetch.

        Note: Backtesting itself NEVER uses this screen directly for trading eligibility;
        `apply_point_in_time_universe` strictly enforces rolling 20-day turnover >= 500M JPY
        and price >= 500 JPY as of each trading date `t`.
        """
        if not force_refresh and cache_exists(self.pool_cache_path):
            logger.info("Loading candidate pool from cache: %s", self.pool_cache_path)
            return load_dataframe(self.pool_cache_path)

        if listed_df is None:
            listed_df = self.fetch_listed_stocks(force_refresh=force_refresh)

        # Prioritize Prime market first (holds almost all >=500M JPY/day stocks),
        # plus TOPIX/JPX large/mid/small constituents if marked
        prime_df = listed_df[listed_df["market"] == "プライム（内国株式）"].copy()
        if prime_df.empty:
            prime_df = listed_df.copy()

        codes = prime_df["code"].tolist()
        logger.info(
            "Stage-1 liquidity screening across %d Prime stocks (1-month snapshot)...",
            len(codes),
        )
        rows: list[dict] = []
        batch_size = max(50, self.cfg.yf_batch_size)
        for i in range(0, len(codes), batch_size):
            batch_codes = codes[i : i + batch_size]
            t2c = {f"{c}.T": c for c in batch_codes}
            raw = self._download_yf_batch(list(t2c.keys()), period="1mo")
            long_df = _extract_batch_ohlcv(raw, t2c)
            if not long_df.empty:
                long_df["turnover"] = long_df["close"] * long_df["volume"]
                agg = (
                    long_df.groupby("code")
                    .agg(
                        avg_turnover=("turnover", "mean"),
                        last_close=("close", "last"),
                        obs_days=("close", "count"),
                    )
                    .reset_index()
                )
                rows.extend(agg.to_dict(orient="records"))
            if ((i // batch_size) + 1) % 5 == 0 or i + batch_size >= len(codes):
                logger.info(
                    "Stage-1 screening progress: %d / %d stocks",
                    min(i + batch_size, len(codes)),
                    len(codes),
                )
            if i + batch_size < len(codes):
                time.sleep(self.cfg.yf_sleep_seconds)

        if not rows:
            raise RuntimeError("Stage-1 screening returned no valid ticker snapshots from yfinance")

        snap = pd.DataFrame(rows)
        # Keep generous buffer (turnover >= 200M JPY, price >= 350 JPY) so PIT screen
        # has plenty of historically qualifying names across the 5-year window
        filtered = snap[
            (snap["obs_days"] >= 10)
            & (snap["avg_turnover"] >= self.cfg.min_avg_turnover_jpy * 0.4)
            & (snap["last_close"] >= self.cfg.min_price_jpy * 0.7)
        ].sort_values("avg_turnover", ascending=False)

        pool = filtered.head(self.cfg.candidate_pool_size).merge(
            listed_df[["code", "name", "market", "sector33"]], on="code", how="left"
        )
        saved = save_dataframe(pool, self.pool_cache_path, index=False)
        logger.info("Cached candidate pool (%d stocks) to %s", len(pool), saved)
        return pool.reset_index(drop=True)

    def fetch_daily_ohlcv(
        self,
        codes: list[str],
        start_date: str,
        end_date: str,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        existing_df = pd.DataFrame(columns=OHLCV_COLUMNS)
        cached_codes: set[str] = set()
        if not force_refresh and cache_exists(self.ohlcv_cache_path):
            existing_df = load_dataframe(self.ohlcv_cache_path)
            if not existing_df.empty:
                cached_codes = set(existing_df["code"].astype(str).unique())

        missing_codes = [c for c in codes if c not in cached_codes]
        if not missing_codes and not existing_df.empty:
            logger.info(
                "Loaded %d tickers (%d rows) from OHLCV Parquet cache: %s",
                len(cached_codes),
                len(existing_df),
                self.ohlcv_cache_path,
            )
            sub = existing_df[existing_df["code"].isin(set(codes))].copy()
            sub = sub[(sub["date"] >= pd.Timestamp(start_date)) & (sub["date"] <= pd.Timestamp(end_date))]
            return sub.reset_index(drop=True)

        logger.info(
            "Downloading 5y split-adjusted OHLCV for %d missing tickers (batch=%d)...",
            len(missing_codes),
            self.cfg.yf_batch_size,
        )
        accumulated = [existing_df] if not existing_df.empty else []
        batch_size = self.cfg.yf_batch_size

        for i in range(0, len(missing_codes), batch_size):
            batch_codes = missing_codes[i : i + batch_size]
            t2c = {f"{c}.T": c for c in batch_codes}
            raw = self._download_yf_batch(list(t2c.keys()), start=start_date, end=end_date)
            long_df = _extract_batch_ohlcv(raw, t2c)
            if not long_df.empty:
                clean_batch = sanitize_ohlcv(
                    long_df,
                    max_abs_daily_return=self.cfg.max_abs_daily_return,
                    min_valid_history_days=self.cfg.min_valid_history_days,
                )
                if not clean_batch.empty:
                    accumulated.append(clean_batch)
                    # Incremental checkpoint save so partial progress survives interruptions
                    merged_so_far = pd.concat(accumulated, ignore_index=True)
                    merged_so_far = (
                        merged_so_far.sort_values(["code", "date"])
                        .drop_duplicates(subset=["code", "date"], keep="last")
                        .reset_index(drop=True)
                    )
                    save_dataframe(merged_so_far, self.ohlcv_cache_path, index=False)
                    accumulated = [merged_so_far]
            logger.info(
                "OHLCV fetch progress: %d / %d tickers",
                min(i + batch_size, len(missing_codes)),
                len(missing_codes),
            )
            if i + batch_size < len(missing_codes):
                time.sleep(self.cfg.yf_sleep_seconds)

        if not accumulated:
            return pd.DataFrame(columns=OHLCV_COLUMNS)

        final_df = accumulated[0]
        final_df = final_df[final_df["code"].isin(set(codes))].copy()
        final_df = final_df[
            (final_df["date"] >= pd.Timestamp(start_date))
            & (final_df["date"] <= pd.Timestamp(end_date))
        ]
        return final_df.reset_index(drop=True)

    def fetch_benchmarks(
        self,
        start_date: str,
        end_date: str,
        trading_dates: pd.DatetimeIndex | None = None,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        # Start slightly earlier so lagged US benchmarks have values on start_date
        padded_start = (pd.Timestamp(start_date) - timedelta(days=15)).strftime("%Y-%m-%d")

        if not force_refresh and cache_exists(self.bench_raw_cache_path):
            raw_bench = load_dataframe(self.bench_raw_cache_path)
        else:
            series_dict: dict[str, pd.Series] = {}
            for name, ticker in self.cfg.benchmarks.items():
                df_t = self._download_yf_batch([ticker], start=padded_start, end=end_date)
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
                s = s[~s.index.duplicated(keep="last")].sort_index()
                series_dict[name] = s
                time.sleep(0.5)

            if not series_dict:
                raise RuntimeError("Failed to download benchmark indices from yfinance")
            raw_bench = pd.DataFrame(series_dict)
            raw_bench.index.name = "date"
            save_dataframe(raw_bench, self.bench_raw_cache_path, index=True)

        raw_series = {col: raw_bench[col].dropna() for col in raw_bench.columns}
        if trading_dates is None:
            if "nikkei" in raw_series and not raw_series["nikkei"].empty:
                trading_dates = raw_series["nikkei"].index
            else:
                trading_dates = raw_bench.index
        trading_dates = pd.DatetimeIndex(trading_dates)
        trading_dates = trading_dates[
            (trading_dates >= pd.Timestamp(start_date))
            & (trading_dates <= pd.Timestamp(end_date))
        ]
        return align_benchmarks_to_jp_calendar(
            raw_series=raw_series,
            jp_trading_dates=trading_dates,
            us_shifted_keys=self.cfg.us_shifted_benchmarks,
        )

    def _fetch_single_earnings(self, code: str) -> list[dict]:
        rows: list[dict] = []
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                t = yf.Ticker(f"{code}.T")
                ed = t.get_earnings_dates(limit=24)
            if ed is not None and not ed.empty:
                idx = pd.to_datetime(ed.index, errors="coerce")
                if getattr(idx, "tz", None) is not None:
                    idx = idx.tz_localize(None)
                for dt in idx.dropna().normalize().unique():
                    rows.append(
                        {
                            "code": code,
                            "earnings_date": pd.Timestamp(dt),
                            "source": "yfinance",
                        }
                    )
        except Exception:
            # yfinance frequently lacks historical earnings dates for TSE tickers
            pass
        return rows

    def fetch_earnings_dates(
        self,
        codes: list[str],
        force_refresh: bool = False,
        max_workers: int = 4,
    ) -> pd.DataFrame:
        cols = ["code", "earnings_date", "source"]
        existing = pd.DataFrame(columns=cols)
        attempted_path = self.raw_dir / "earnings_attempted.parquet"
        attempted_codes: set[str] = set()

        if not force_refresh and cache_exists(self.earnings_cache_path):
            existing = load_dataframe(self.earnings_cache_path)
            if cache_exists(attempted_path):
                attempted_codes = set(load_dataframe(attempted_path)["code"].astype(str))
            else:
                attempted_codes = set(existing["code"].astype(str).unique())

        missing = [c for c in codes if c not in attempted_codes]
        if not missing:
            logger.info(
                "Loaded cached earnings dates: %d records across %d codes",
                len(existing),
                existing["code"].nunique() if not existing.empty else 0,
            )
            return existing[existing["code"].isin(set(codes))].reset_index(drop=True)

        logger.info("Fetching available yfinance earnings dates for %d tickers...", len(missing))
        new_rows: list[dict] = []
        done_codes: list[str] = []

        # Gentle concurrency to avoid Yahoo rate limiting
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {pool.submit(self._fetch_single_earnings, c): c for c in missing}
            for idx, fut in enumerate(as_completed(futures), start=1):
                code = futures[fut]
                done_codes.append(code)
                try:
                    new_rows.extend(fut.result())
                except Exception:
                    pass
                if idx % 50 == 0 or idx == len(missing):
                    logger.info("Earnings fetch progress: %d / %d tickers", idx, len(missing))

        if new_rows:
            combined = pd.concat([existing, pd.DataFrame(new_rows)], ignore_index=True)
            combined = combined.drop_duplicates(subset=["code", "earnings_date"]).reset_index(drop=True)
        else:
            combined = existing.copy()

        save_dataframe(combined, self.earnings_cache_path, index=False)
        all_attempted = sorted(attempted_codes.union(done_codes))
        save_dataframe(pd.DataFrame({"code": all_attempted}), attempted_path, index=False)

        cov_codes = combined["code"].nunique() if not combined.empty else 0
        logger.info(
            "Earnings cache updated: %d events across %d / %d tickers (%.1f%% coverage)",
            len(combined),
            cov_codes,
            len(all_attempted),
            100.0 * cov_codes / max(len(all_attempted), 1),
        )
        return combined[combined["code"].isin(set(codes))].reset_index(drop=True)
