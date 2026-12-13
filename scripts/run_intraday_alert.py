from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.swing.config import load_config
from src.swing.env import load_dotenv_file
from src.swing.market_calendar import JST, is_tse_trading_day
from src.swing.paper_trade.account import PaperAccountLedger
from src.swing.paper_trade.intraday import (
    build_intraday_discord_payload,
    evaluate_intraday_alerts,
    fetch_intraday_snapshots,
    send_intraday_discord_alert,
)

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Intraday Risk & Open-Gap Monitor (09:25 morning / 15:00 pre-close) for Phase 3 Paper Account."
    )
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--db-path", default=None)
    parser.add_argument("--mode", choices=["morning", "pre_close"], default="morning")
    parser.add_argument("--always-notify", action="store_true", help="Send Discord summary even if no urgent alerts.")
    parser.add_argument("--ignore-holiday-check", action="store_true", help="Run even on weekends/holidays (for manual testing).")
    parser.add_argument("--dry-run", action="store_true", help="Save Discord JSON locally without posting.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    load_dotenv_file(".env")
    cfg = load_config(args.config)

    if not args.ignore_holiday_check:
        is_open, reason = is_tse_trading_day()
        if not is_open:
            logger.info("TSE closed today (%s). Skipping intraday monitor cleanly.", reason)
            return

    db_path = Path(args.db_path or cfg.phase3.db_path)
    if not db_path.exists():
        logger.info("Paper account DB not initialized yet (%s). Nothing to monitor.", db_path)
        return

    with PaperAccountLedger(db_path) as ledger:
        open_positions = ledger.get_open_positions()
        pending_orders = ledger.get_pending_orders()

    if not open_positions and (args.mode != "morning" or not pending_orders):
        logger.info("No active positions%s to monitor in mode=%s.", " or pending orders" if args.mode == "morning" else "", args.mode)
        return

    codes = [str(p["code"]) for p in open_positions]
    if args.mode == "morning":
        codes.extend(str(o["code"]) for o in pending_orders)

    snapshots = fetch_intraday_snapshots(codes)
    eval_res = evaluate_intraday_alerts(
        open_positions=open_positions,
        pending_orders=pending_orders if args.mode == "morning" else [],
        snapshots=snapshots,
        mode=args.mode,
        trailing_activation_pct=cfg.portfolio.trailing_activation_pct * 100.0,
        max_holding_days=cfg.portfolio.max_holding_days,
    )

    now_jst = datetime.now(JST)
    as_of_label = now_jst.strftime("%Y-%m-%d %H:%M JST")
    payload = build_intraday_discord_payload(eval_res, as_of_label=as_of_label)

    out_path = Path(cfg.phase3.export_dir) / "reports" / f"intraday_{args.mode}_{now_jst.strftime('%Y-%m-%d')}.json"

    # Morning mode: always notify when there are open positions or pending orders.
    # Pre-close mode: notify on urgent alerts OR when --always-notify is enabled.
    should_notify = (
        args.always_notify
        or eval_res["has_urgent_alerts"]
        or (args.mode == "morning" and (len(open_positions) > 0 or len(pending_orders) > 0))
    )

    if should_notify:
        send_intraday_discord_alert(payload, dry_run=args.dry_run, output_path=out_path)
        logger.info(
            "Intraday monitor (%s) completed | urgent_alerts=%d | open_pos=%d | pending=%d",
            args.mode,
            len(eval_res["urgent_alerts"]),
            len(open_positions),
            len(pending_orders),
        )
    else:
        logger.info(
            "Intraday monitor (%s) clean (0 urgent alerts across %d positions); skipping Discord ping.",
            args.mode,
            len(open_positions),
        )


if __name__ == "__main__":
    main()
