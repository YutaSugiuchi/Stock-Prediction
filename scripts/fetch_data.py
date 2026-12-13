from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.swing.config import load_config
from src.swing.data.universe import apply_point_in_time_universe, summarize_universe_coverage
from src.swing.data.yfinance_provider import YFinanceMarketDataProvider


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch & cache JPX + yfinance market data (Parquet).")
    parser.add_argument("--config", default="config/default.yaml", help="Path to YAML config.")
    parser.add_argument("--force-refresh", action="store_true", help="Ignore caches and re-download.")
    parser.add_argument("--skip-earnings", action="store_true", help="Skip yfinance earnings date fetch.")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    cfg = load_config(args.config)
    provider = YFinanceMarketDataProvider(cfg.data)

    end_dt = datetime.now().date()
    start_dt = end_dt - timedelta(days=int(cfg.data.lookback_years * 365.25) + 45)
    start_str = start_dt.strftime("%Y-%m-%d")
    end_str = end_dt.strftime("%Y-%m-%d")

    listed = provider.fetch_listed_stocks(force_refresh=args.force_refresh)
    logging.info("Listed domestic stocks: %d", len(listed))

    pool = provider.build_candidate_pool(listed_df=listed, force_refresh=args.force_refresh)
    codes = pool["code"].astype(str).tolist()
    logging.info("Candidate pool size: %d stocks", len(codes))

    ohlcv = provider.fetch_daily_ohlcv(
        codes=codes,
        start_date=start_str,
        end_date=end_str,
        force_refresh=args.force_refresh,
    )
    logging.info("Sanitized OHLCV: %d rows, %d tickers (%s .. %s)",
                 len(ohlcv),
                 ohlcv["code"].nunique() if not ohlcv.empty else 0,
                 ohlcv["date"].min().strftime("%Y-%m-%d") if not ohlcv.empty else "N/A",
                 ohlcv["date"].max().strftime("%Y-%m-%d") if not ohlcv.empty else "N/A")

    trading_dates = ohlcv["date"].drop_duplicates().sort_values() if not ohlcv.empty else None
    bench = provider.fetch_benchmarks(
        start_date=start_str,
        end_date=end_str,
        trading_dates=trading_dates,
        force_refresh=args.force_refresh,
    )
    logging.info("Benchmarks aligned: %d days, cols=%s", len(bench), list(bench.columns))

    pit = apply_point_in_time_universe(
        ohlcv,
        min_avg_turnover_jpy=cfg.data.min_avg_turnover_jpy,
        min_price_jpy=cfg.data.min_price_jpy,
        turnover_window_days=cfg.data.turnover_window_days,
        max_universe_size=cfg.data.target_universe_size,
    )
    cov = summarize_universe_coverage(pit)
    logging.info("Point-in-time dynamic universe summary: %s", cov)

    if not args.skip_earnings:
        earnings = provider.fetch_earnings_dates(
            codes=codes,
            force_refresh=args.force_refresh,
        )
        logging.info("Cached earnings rows: %d", len(earnings))


if __name__ == "__main__":
    main()
