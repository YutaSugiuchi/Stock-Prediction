from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd


class MarketDataProvider(ABC):
    """Abstract interface for market data sources (yfinance, J-Quants API, etc.).

    Swapping yfinance for J-Quants API in future phases only requires implementing
    this interface without modifying feature engineering, walk-forward validation,
    or the portfolio simulator.
    """

    @abstractmethod
    def fetch_listed_stocks(self, force_refresh: bool = False) -> pd.DataFrame:
        """Return listed domestic stocks with columns: ['code', 'name', 'market', 'sector33']."""

    @abstractmethod
    def fetch_daily_ohlcv(
        self,
        codes: list[str],
        start_date: str,
        end_date: str,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """Return split-adjusted & sanitized daily OHLCV with columns:
        ['date', 'code', 'open', 'high', 'low', 'close', 'volume'].
        """

    @abstractmethod
    def fetch_benchmarks(
        self,
        start_date: str,
        end_date: str,
        trading_dates: pd.DatetimeIndex | None = None,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """Return benchmark & macro close series indexed by Japan trading date.
        US-timezone series must already be lagged so no look-ahead leakage occurs
        as of Japan market close (15:30 JST).
        """

    @abstractmethod
    def fetch_earnings_dates(
        self,
        codes: list[str],
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """Return known earnings announcement dates with columns:
        ['code', 'earnings_date', 'source'].
        """
