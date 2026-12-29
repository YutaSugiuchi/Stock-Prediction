from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.swing.config import load_config
from src.swing.data.storage import cache_exists, load_dataframe
from src.swing.data.yfinance_provider import YFinanceMarketDataProvider
from src.swing.env import load_dotenv_file
from src.swing.market_calendar import is_tse_trading_day
from src.swing.notify.chart import render_3month_candlestick_chart
from src.swing.notify.discord import send_discord_candidate
from src.swing.paper_trade.account import PaperAccountLedger
from src.swing.paper_trade.report import send_daily_paper_report
from src.swing.paper_trade.updater import load_cached_10y_data, update_incremental_market_data
from src.swing.pipeline.daily_candidates import (
    annotate_meta_with_portfolio_skips,
    extract_daily_candidates,
    filter_candidates_against_portfolio,
)
from src.swing.veto.llm_veto import evaluate_candidate_veto
from src.swing.veto.news_fetcher import fetch_company_intel, fetch_jpx_upcoming_earnings_map

logger = logging.getLogger(__name__)


def should_skip_duplicate_notifications(already_processed: bool, *, force_notify: bool = False) -> bool:
    """Return True when the trading date was already processed and duplicate Discord
    candidate / daily-report notifications must be suppressed for idempotency.
    """
    return bool(already_processed) and not bool(force_notify)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase 3 Daily Runner: Market Update -> Paper Account Fill/Exit -> Phase 2 Veto & Buy Alerts -> Daily Account Report."
    )
    parser.add_argument("--config", default="config/default.yaml", help="Path to YAML config.")
    parser.add_argument("--db-path", default=None, help="Override SQLite DB path.")
    parser.add_argument("--initial-capital", type=float, default=None, help="Initial paper capital JPY (used on first init or --reset-account).")
    parser.add_argument("--reset-account", action="store_true", help="Reset paper trading DB from scratch before running.")
    parser.add_argument("--as-of-date", default=None, help="Process a specific trading date YYYY-MM-DD (default: latest date in market data).")
    parser.add_argument("--skip-fetch", action="store_true", help="Skip live yfinance incremental fetch (use local cache).")
    parser.add_argument("--skip-jpx-earnings", action="store_true", help="Skip JPX upcoming earnings schedule fetch.")
    parser.add_argument("--provider", default=None, choices=["gemini", "openai", "rule_only"], help="Override LLM provider.")
    parser.add_argument("--ignore-holiday-check", action="store_true", help="Run even on weekends/holidays (for manual tests).")
    parser.add_argument("--force-notify", action="store_true", help="Allow Discord notifications even if today was already processed.")
    parser.add_argument("--dry-run", action="store_true", help="Do not POST to Discord; save reports & charts locally.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    load_dotenv_file(".env")
    cfg = load_config(args.config)

    if not args.ignore_holiday_check and args.as_of_date is None:
        is_open, reason = is_tse_trading_day()
        if not is_open:
            logger.info("TSE closed today (%s). Skipping daily paper trading run cleanly.", reason)
            return

    init_cap = float(args.initial_capital if args.initial_capital is not None else cfg.portfolio.initial_capital_jpy)
    db_path = Path(args.db_path or cfg.phase3.db_path)
    export_dir = Path(cfg.phase3.export_dir)

    # 1) Market data update (or cached load)
    if args.skip_fetch:
        ohlcv_10y, bench_10y, hist_earnings = load_cached_10y_data(cfg)
    else:
        ohlcv_10y, bench_10y, hist_earnings = update_incremental_market_data(
            cfg,
            incremental_days=cfg.phase3.incremental_fetch_days,
        )

    base_provider = YFinanceMarketDataProvider(cfg.data)
    jpx_master = (
        load_dataframe(base_provider.jpx_cache_path)
        if cache_exists(base_provider.jpx_cache_path)
        else None
    )

    with PaperAccountLedger(db_path) as ledger:
        ledger.initialize(initial_capital_jpy=init_cap, reset=args.reset_account)
        current_equity = ledger.get_current_equity()

        # 2) Extract Phase 1 candidates & full feature panel (which includes causal atr_14)
        # Return all threshold-passing candidates so we can filter out held positions & held sectors
        # AFTER today's exits/fills without wasting top_k slots.
        as_of_ts = pd.Timestamp(args.as_of_date) if args.as_of_date else None
        raw_candidates, panel_upto, meta = extract_daily_candidates(
            ohlcv_df=ohlcv_10y,
            bench_df=bench_10y,
            earnings_df=hist_earnings,
            jpx_master_df=jpx_master,
            cfg=cfg,
            as_of_date=as_of_ts,
            account_equity_jpy=current_equity,
            return_all_passed=True,
        )
        today_str = meta["signal_date"]
        today_ts = pd.Timestamp(today_str)

        # Build today's real OHLC + ATR bar dictionary for virtual account mark-to-market & fills
        today_panel = panel_upto[panel_upto["date"] == today_ts]
        daily_bars: dict[str, dict] = {}
        for row in today_panel[["code", "open", "high", "low", "close", "atr_14"]].to_dict(orient="records"):
            daily_bars[str(row["code"])] = row
        # Fallback to raw OHLCV for any already-held position that may have been quarantined from inference
        raw_today = ohlcv_10y[pd.to_datetime(ohlcv_10y["date"]).dt.normalize() == today_ts]
        for row in raw_today[["code", "open", "high", "low", "close"]].to_dict(orient="records"):
            c_str = str(row["code"])
            if c_str not in daily_bars:
                daily_bars[c_str] = {**row, "atr_14": float(row["close"]) * 0.03}

        # 3) Update virtual paper account for TODAY (fills previous pending orders at today's open + checks exits)
        day_summary = ledger.process_trading_day(
            trading_date=today_str,
            daily_bars=daily_bars,
            cfg=cfg.portfolio,
        )
        logger.info(
            "Paper Account [%s] | Equity=¥%s (%s / %+.2f%%) | Cash=¥%s | OpenPos=%d | Opened=%d | Closed=%d%s",
            today_str,
            f"{day_summary.equity_jpy:,.0f}",
            f"{day_summary.total_pnl_jpy:+,.0f}",
            day_summary.total_pnl_pct,
            f"{day_summary.cash_jpy:,.0f}",
            len(day_summary.open_positions),
            len(day_summary.opened_today),
            len(day_summary.closed_today),
            " [ALREADY_PROCESSED]" if day_summary.already_processed else "",
        )

        if should_skip_duplicate_notifications(day_summary.already_processed, force_notify=args.force_notify):
            logger.info(
                "Trading date %s was already processed; skipping duplicate Phase 2 Veto / Discord notifications "
                "(use --force-notify to override).",
                today_str,
            )
            ledger.export_csv_snapshots(export_dir)
            return

        # Re-size candidate recommendations against the freshly updated end-of-day equity
        updated_equity = day_summary.equity_jpy

        # Step 2 pre-Phase-2 filter: exclude already-held stocks & held-sector stocks before LLM review
        candidates, skipped_portfolio = filter_candidates_against_portfolio(
            raw_candidates,
            day_summary.open_positions,
            max_positions_per_sector=cfg.portfolio.max_positions_per_sector,
            top_k=cfg.portfolio.top_k_candidates_per_day,
        )
        annotate_meta_with_portfolio_skips(meta, skipped_portfolio)
        for sk in skipped_portfolio:
            logger.info(
                "  [PORTFOLIO SKIP] %s (%s) [%s] score=%.4f: %s",
                sk["name"],
                sk["code"],
                sk["sector33"],
                sk["score"],
                sk["skip_reason"],
            )

        # 4) Run Phase 2 TDnet/News + LLM Hard Veto on TODAY's actionable top candidates -> notify & queue for NEXT open
        run_dir = Path(cfg.phase2.output_dir) / today_str
        run_dir.mkdir(parents=True, exist_ok=True)
        passed_for_queue: list[dict] = []
        veto_records: list[dict] = []

        if candidates:
            jpx_earnings_map = (
                {}
                if args.skip_jpx_earnings
                else fetch_jpx_upcoming_earnings_map(cfg.phase2.jpx_earnings_page_url)
            )
            from src.swing.pipeline.daily_candidates import compute_order_plan

            for cand in candidates:
                plan = compute_order_plan(cand.latest_close, cand.atr_14, cfg, account_equity_jpy=updated_equity)
                cand.recommended_shares = int(plan["recommended_shares"])
                cand.estimated_budget_jpy = float(plan["estimated_budget_jpy"])

                intel = fetch_company_intel(
                    code=cand.code,
                    name=cand.name,
                    as_of_date=today_str,
                    cfg=cfg.phase2,
                    jpx_earnings_map=jpx_earnings_map,
                )
                decision = evaluate_candidate_veto(
                    candidate=cand,
                    intel=intel,
                    phase2_cfg=cfg.phase2,
                    earnings_cfg=cfg.earnings_filter,
                    provider_override=args.provider,
                )
                veto_records.append(
                    {
                        "code": cand.code,
                        "name": cand.name,
                        "score": cand.score,
                        "veto": bool(decision.veto),
                        "veto_category": decision.veto_category,
                        "veto_reason": decision.veto_reason,
                        "material_summary": decision.material_summary,
                        "caution_flags": list(decision.caution_flags or []),
                        "provider_used": decision.provider_used,
                        "fallback_reason": decision.fallback_reason,
                    }
                )
                if decision.fallback_reason:
                    logger.warning(
                        "  [LLM FALLBACK] %s (%s) -> %s (reason: %s)",
                        cand.name,
                        cand.code,
                        decision.provider_used,
                        decision.fallback_reason,
                    )
                if decision.veto:
                    logger.info(
                        "  [HARD VETO] %s (%s) [%s] (%s): %s",
                        cand.name,
                        cand.code,
                        decision.veto_category,
                        decision.provider_used,
                        decision.veto_reason,
                    )
                    continue
                if decision.caution_flags:
                    logger.info(
                        "  [CAUTION] %s (%s): %s",
                        cand.name,
                        cand.code,
                        " | ".join(decision.caution_flags),
                    )

                ticker_ohlcv = panel_upto[panel_upto["code"].astype(str) == cand.code][
                    ["date", "open", "high", "low", "close", "volume"]
                ]
                chart_path = render_3month_candlestick_chart(
                    ohlcv_ticker_df=ticker_ohlcv,
                    candidate=cand,
                    output_path=run_dir / f"chart_{cand.code}_{today_str}.png",
                    lookback_days=cfg.phase2.chart_lookback_days,
                )
                send_discord_candidate(
                    candidate=cand,
                    veto=decision,
                    intel=intel,
                    chart_path=chart_path,
                    dry_run=args.dry_run,
                    output_dir=run_dir,
                )
                passed_for_queue.append(
                    {
                        **cand.to_dict(),
                        "material_summary": decision.material_summary,
                    }
                )

        if passed_for_queue:
            queued_n = ledger.queue_pending_orders(signal_date=today_str, candidates=passed_for_queue)
            logger.info("Queued %d Veto-passed candidates into SQLite pending_orders for next open.", queued_n)

        # 5) Export CSV snapshots for easy inspection
        ledger.export_csv_snapshots(export_dir)

        # 6) Render daily PDF report & send end-of-day paper account report to Discord
        pending_next = ledger.get_pending_orders(signal_date=today_str)
        if cfg.phase3.send_daily_report:
            pdf_path: Path | None = None
            try:
                from src.swing.paper_trade.pdf_report import render_daily_pdf_report

                snapshots_df = pd.read_sql_query("SELECT * FROM daily_snapshots ORDER BY date", ledger.conn)
                pdf_path = render_daily_pdf_report(
                    summary=day_summary,
                    pending_next_day=pending_next,
                    output_path=export_dir / "reports" / f"daily_report_{today_str}.pdf",
                    scan_meta=meta,
                    snapshots_df=snapshots_df,
                    veto_records=veto_records,
                    max_holding_days=cfg.portfolio.max_holding_days,
                )
            except Exception as exc:
                logger.warning("Failed to render daily PDF report (sending text report without PDF): %s", exc)

            send_daily_paper_report(
                summary=day_summary,
                pending_next_day=pending_next,
                max_holding_days=cfg.portfolio.max_holding_days,
                scan_meta=meta,
                dry_run=args.dry_run,
                output_dir=export_dir / "reports",
                pdf_path=pdf_path,
            )


if __name__ == "__main__":
    main()
