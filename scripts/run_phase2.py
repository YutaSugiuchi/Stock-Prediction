from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.verify_train_window import _fetch_or_load_10y_data
from src.swing.config import load_config
from src.swing.data.storage import cache_exists, load_dataframe
from src.swing.data.yfinance_provider import YFinanceMarketDataProvider
from src.swing.env import load_dotenv_file
from src.swing.notify.chart import render_3month_candlestick_chart
from src.swing.notify.discord import send_discord_candidate
from src.swing.pipeline.daily_candidates import extract_daily_candidates
from src.swing.veto.llm_veto import evaluate_candidate_veto
from src.swing.veto.news_fetcher import fetch_company_intel, fetch_jpx_upcoming_earnings_map

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase 2: Daily Top-K Screening -> TDnet/News -> LLM Hard Veto -> 3-Month Chart Discord Notification."
    )
    parser.add_argument("--config", default="config/default.yaml", help="Path to YAML config.")
    parser.add_argument("--as-of-date", default=None, help="Target signal date YYYY-MM-DD (default: latest cached date).")
    parser.add_argument("--account-equity", type=float, default=None, help="Current account equity JPY for S-kabu sizing.")
    parser.add_argument("--provider", default=None, choices=["gemini", "openai", "rule_only"], help="Override LLM provider.")
    parser.add_argument("--preview-top-n", type=int, default=None, help="If no stock crosses q=0.995, preview top-N eligible stocks.")
    parser.add_argument("--dry-run", action="store_true", help="Do not POST to Discord; save payloads & charts locally.")
    parser.add_argument("--skip-jpx-earnings", action="store_true", help="Skip live JPX upcoming earnings schedule fetch.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    load_dotenv_file(".env")
    cfg = load_config(args.config)

    # Load 10-year cached OHLCV & benchmarks + JPX stock master
    ohlcv_10y, bench_10y, hist_earnings = _fetch_or_load_10y_data(cfg, force_refresh=False)
    base_provider = YFinanceMarketDataProvider(cfg.data)
    jpx_master = (
        load_dataframe(base_provider.jpx_cache_path)
        if cache_exists(base_provider.jpx_cache_path)
        else None
    )

    as_of_ts = pd.Timestamp(args.as_of_date) if args.as_of_date else None
    candidates, panel_upto, meta = extract_daily_candidates(
        ohlcv_df=ohlcv_10y,
        bench_df=bench_10y,
        earnings_df=hist_earnings,
        jpx_master_df=jpx_master,
        cfg=cfg,
        as_of_date=as_of_ts,
        account_equity_jpy=args.account_equity,
        preview_top_n=args.preview_top_n,
    )

    logger.info(
        "Signal date=%s | Universe=%d | Eligible=%d | Passed(q=%.3f, th=%.4f)=%d | Mode=%s",
        meta["signal_date"],
        meta["universe_count"],
        meta["eligible_count"],
        cfg.dynamic_threshold.quantile,
        meta["dynamic_threshold"],
        meta["passed_count"],
        meta["selection_mode"],
    )

    run_dir = Path(cfg.phase2.output_dir) / meta["signal_date"]
    run_dir.mkdir(parents=True, exist_ok=True)

    if not candidates:
        logger.info("No buy candidates on %s. Nothing to notify.", meta["signal_date"])
        report = {"meta": meta, "candidates": [], "passed": [], "vetoed": []}
        (run_dir / "phase2_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return

    jpx_earnings_map = (
        {}
        if args.skip_jpx_earnings
        else fetch_jpx_upcoming_earnings_map(cfg.phase2.jpx_earnings_page_url)
    )

    passed_records: list[dict] = []
    vetoed_records: list[dict] = []
    is_preview = meta["selection_mode"].startswith("preview_")

    for cand in candidates:
        logger.info(
            "--- Screening %s (%s) | Score=%.4f (Th=%.4f) | Close=¥%s ---",
            cand.name,
            cand.code,
            cand.score,
            cand.dynamic_threshold,
            f"{cand.latest_close:,.1f}",
        )
        intel = fetch_company_intel(
            code=cand.code,
            name=cand.name,
            as_of_date=cand.signal_date,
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

        record = {
            "candidate": cand.to_dict(),
            "intel": intel.to_dict(),
            "veto_decision": decision.to_dict(),
        }

        if decision.veto:
            logger.info(
                "  [HARD VETO] %s (%s) rejected -> category=%s | reason=%s",
                cand.name,
                cand.code,
                decision.veto_category,
                decision.veto_reason,
            )
            vetoed_records.append(record)
            continue

        # Passed Hard Veto -> render 3-month candlestick chart & notify Discord
        ticker_ohlcv = panel_upto[panel_upto["code"].astype(str) == cand.code][
            ["date", "open", "high", "low", "close", "volume"]
        ]
        chart_path = render_3month_candlestick_chart(
            ohlcv_ticker_df=ticker_ohlcv,
            candidate=cand,
            output_path=run_dir / f"chart_{cand.code}_{cand.signal_date}.png",
            lookback_days=cfg.phase2.chart_lookback_days,
        )
        notify_res = send_discord_candidate(
            candidate=cand,
            veto=decision,
            intel=intel,
            chart_path=chart_path,
            dry_run=args.dry_run,
            output_dir=run_dir,
            is_preview=is_preview,
        )
        record["chart_path"] = str(chart_path)
        record["discord"] = {k: v for k, v in notify_res.items() if k != "payload"}
        passed_records.append(record)
        logger.info(
            "  [PASS] %s (%s) -> Entry≈¥%s | Stop=¥%s (%+.1f%%) | Shares=%d | Chart=%s",
            cand.name,
            cand.code,
            f"{cand.recommended_entry_price:,.1f}",
            f"{cand.stop_loss_price:,.1f}",
            cand.stop_loss_pct_from_entry,
            cand.recommended_shares,
            chart_path.name,
        )

    # Save structured JSON and Markdown summary for audit & Phase 3 integration
    report = {
        "meta": meta,
        "passed": passed_records,
        "vetoed": vetoed_records,
    }
    report_json = run_dir / "phase2_report.json"
    report_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    md_lines = [
        f"# Phase 2 日次スクリーニング ＆ Hard Veto レポート ({meta['signal_date']})",
        "",
        f"- モード: `{meta['selection_mode']}` | ユニバース: `{meta['universe_count']}`銘柄 | 通過候補: `{len(passed_records)}`件 | Veto却下: `{len(vetoed_records)}`件",
        "",
        "## 🟢 最終通過（Discord通知対象）",
        "",
    ]
    if passed_records:
        for rec in passed_records:
            c = rec["candidate"]
            v = rec["veto_decision"]
            md_lines.extend(
                [
                    f"### {c['name']} (`{c['code']}`) — {c['sector33']}",
                    f"- **スコア**: `{c['score']:.4f}` (動的閾値 `{c['dynamic_threshold']:.4f}`)",
                    f"- **発注プラン**: 推奨エントリー目安 `¥{c['recommended_entry_price']:,.1f}` / 逆指値 `¥{c['stop_loss_price']:,.1f}` ({c['stop_loss_pct_from_entry']:+.1f}%) / トレーリング発動 `¥{c['trailing_activation_price']:,.1f}` / 推奨株数 **`{c['recommended_shares']}株`** (概算 `¥{c['estimated_budget_jpy']:,.0f}`)",
                    f"- **材料要約**: {v['material_summary']}",
                    f"- **過熱感チェック**: `{'要注意' if v['overheat_check']['is_overheated'] else '正常'}` — {v['overheat_check']['comment']}",
                    f"- **チャート画像**: `{rec.get('chart_path', '')}`",
                    "",
                ]
            )
    else:
        md_lines.append("- 通過銘柄なし\n")

    md_lines.extend(["## 🚫 Hard Veto（強制却下）", ""])
    if vetoed_records:
        for rec in vetoed_records:
            c = rec["candidate"]
            v = rec["veto_decision"]
            md_lines.append(
                f"- **{c['name']} (`{c['code']}`)** [{v['veto_category']}]: {v['veto_reason']}"
            )
    else:
        md_lines.append("- Veto却下銘柄なし")

    (run_dir / "phase2_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    logger.info("Phase 2 complete. Saved report to %s", run_dir)


if __name__ == "__main__":
    main()
