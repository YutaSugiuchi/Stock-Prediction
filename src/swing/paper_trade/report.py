from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import requests

from src.swing.paper_trade.account import DayUpdateSummary

logger = logging.getLogger(__name__)


def build_daily_paper_report_payload(
    summary: DayUpdateSummary,
    pending_next_day: list[dict[str, Any]],
    *,
    max_holding_days: int = 20,
) -> dict[str, Any]:
    """Build a Discord Webhook Embed payload summarizing the daily virtual paper account."""
    color = 0x2ECC71 if summary.total_pnl_jpy >= 0 else 0xE74C3C

    account_val = (
        f"**総資産**: **¥{summary.equity_jpy:,.0f}**（初期比 **{summary.total_pnl_jpy:+,.0f}円 / {summary.total_pnl_pct:+.2f}%**）\n"
        f"現金残高: ¥{summary.cash_jpy:,.0f} | 株式評価額: ¥{summary.holdings_value_jpy:,.0f}\n"
        f"現在DD: `{summary.drawdown_pct:.2f}%` | 最大DD: `{summary.max_drawdown_pct:.2f}%`（上限 20.0%）\n"
        f"累計確定トレード: `{summary.total_closed_trades}回`（勝率 `{summary.win_rate_pct:.1f}%`）"
    )

    # Open positions
    if summary.open_positions:
        pos_lines: list[str] = []
        for p in summary.open_positions:
            tr_flag = " [トレール中]" if p.get("trailing_active") else ""
            pos_lines.append(
                f"• **{p['name']} (`{p['code']}`)** {int(p['shares'])}株 | "
                f"買¥{p['entry_price']:,.1f} → 現¥{p['last_close']:,.1f} "
                f"(**{p['unrealized_pnl_jpy']:+,.0f}円 / {p['unrealized_pnl_pct']:+.1f}%**) | "
                f"逆指値¥{p['stop_price']:,.1f}{tr_flag} | {int(p['holding_days'])}/{max_holding_days}日"
            )
        pos_val = "\n".join(pos_lines)
    else:
        pos_val = "現在保有中のポジションなし（フルキャッシュ待機）"

    # Today's executions & exits
    activity_lines: list[str] = []
    for o in summary.opened_today:
        activity_lines.append(
            f"🟢 新規約定: **{o['name']} (`{o['code']}`)** {int(o['shares'])}株 @ ¥{o['entry_price']:,.1f}（逆指値 ¥{o['stop_price']:,.1f}）"
        )
    for c in summary.closed_today:
        icon = "💰" if c["pnl_jpy"] >= 0 else "🔻"
        activity_lines.append(
            f"{icon} 決済({c['exit_reason']}): **{c['name']} (`{c['code']}`)** {int(c['shares'])}株 "
            f"@ ¥{c['exit_price']:,.1f} (**{c['pnl_jpy']:+,.0f}円 / {c['pnl_pct']:+.1f}%**, {int(c['holding_days'])}日)"
        )
    activity_val = "\n".join(activity_lines) if activity_lines else "本日の新規約定・決済なし"

    # Next trading day pending orders (Veto-passed today)
    if pending_next_day:
        pend_lines = [
            f"• **{o['name']} (`{o['code']}`)** スコア `{o['score']:.4f}` | 目安 ¥{o.get('recommended_entry_price') or 0:,.1f} / 逆指値 ¥{o.get('stop_loss_price') or 0:,.1f}"
            for o in pending_next_day
        ]
        pend_val = "\n".join(pend_lines)
    else:
        pend_val = "翌営業日の新規エントリー予定なし"

    embed: dict[str, Any] = {
        "title": f"📒 仮想口座 日次レポート ({summary.trading_date})",
        "description": f"ペーパートレード仮想口座（初期資金 ¥{summary.initial_capital_jpy:,.0f} / S株1株単位・往復コスト0.3%反映）",
        "color": color,
        "fields": [
            {"name": "💰 口座残高・損益サマリー", "value": account_val, "inline": False},
            {"name": f"📦 保有中ポジション ({len(summary.open_positions)}/3)", "value": pos_val[:1000], "inline": False},
            {"name": "⚡ 本日の約定・決済結果", "value": activity_val[:1000], "inline": False},
            {"name": "🗓️ 翌営業日 始値エントリー予定（Veto通過）", "value": pend_val[:1000], "inline": False},
        ],
        "footer": {"text": "JP Swing AI — Phase 3 Paper Trading Virtual Account (SQLite)"},
    }
    return {
        "username": "JP Swing AI Paper Account",
        "embeds": [embed],
    }


def send_daily_paper_report(
    summary: DayUpdateSummary,
    pending_next_day: list[dict[str, Any]],
    *,
    max_holding_days: int = 20,
    webhook_url: str | None = None,
    dry_run: bool = False,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    payload = build_daily_paper_report_payload(
        summary=summary,
        pending_next_day=pending_next_day,
        max_holding_days=max_holding_days,
    )

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / f"daily_report_{summary.trading_date}.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        # Also write human-readable Markdown daily log
        e = payload["embeds"][0]
        md = [f"# {e['title']}", "", e["description"], ""]
        for fld in e["fields"]:
            md.extend([f"## {fld['name']}", "", fld["value"], ""])
        (output_dir / f"daily_report_{summary.trading_date}.md").write_text("\n".join(md), encoding="utf-8")

    url = (webhook_url or os.environ.get("DISCORD_WEBHOOK_URL", "")).strip()
    if dry_run or not url:
        mode = "dry_run" if dry_run else "no_webhook_url"
        logger.info("Daily paper report Discord post skipped (%s); saved locally.", mode)
        return {"sent": False, "mode": mode, "payload": payload}

    for attempt in range(1, 4):
        try:
            resp = requests.post(url, json=payload, timeout=20)
            if resp.status_code == 429:
                retry_after = float(resp.json().get("retry_after", 2.0))
                time.sleep(min(retry_after, 10.0))
                continue
            resp.raise_for_status()
            logger.info("Daily paper report sent to Discord [HTTP %d]", resp.status_code)
            return {"sent": True, "status_code": resp.status_code}
        except Exception as exc:
            logger.warning("Daily report send failed (attempt %d): %s", attempt, exc)
            time.sleep(1.5 * attempt)

    return {"sent": False, "mode": "error"}
