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
    scan_meta: dict[str, Any] | None = None,
    has_pdf_attachment: bool = False,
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

    fields: list[dict[str, Any]] = [
        {"name": "💰 口座残高・損益サマリー", "value": account_val, "inline": False},
        {"name": f"📦 保有中ポジション ({len(summary.open_positions)}/3)", "value": pos_val[:1000], "inline": False},
        {"name": "⚡ 本日の約定・決済結果", "value": activity_val[:1000], "inline": False},
        {"name": "🗓️ 翌営業日 始値エントリー予定（Veto通過）", "value": pend_val[:1000], "inline": False},
    ]

    if scan_meta:
        u_cnt = int(scan_meta.get("universe_count", 0))
        e_cnt = int(scan_meta.get("eligible_count", 0))
        th = float(scan_meta.get("dynamic_threshold", 0.50))
        q = float(scan_meta.get("quantile", 0.995))
        nk_dev = scan_meta.get("nikkei_sma_dev_20_pct")
        nk_str = f" | 日経20日乖離: `{nk_dev:+.1f}%`" if nk_dev is not None else ""
        regime_blocked = bool(scan_meta.get("regime_blocked", False))
        regime_reason = str(scan_meta.get("regime_block_reason") or "").strip()
        min_nk = float(scan_meta.get("min_nikkei_sma_dev_20_pct", 0.0))

        header = f"対象: `{u_cnt}`銘柄（フィルター後 `{e_cnt}`） | 合格ライン(q={q:.3f}): `{th:.4f}`{nk_str}"
        top3 = scan_meta.get("top_ranked_preview") or []
        if top3:
            rank_lines = [header]
            if regime_blocked:
                reason_txt = regime_reason or f"日経20日乖離が基準({min_nk:+.1f}%)未満"
                rank_lines.append(f"⏸️ {reason_txt} のため新規見送り（以下はモデル生スコア参考TOP3）")
            for idx, item in enumerate(top3[:3], start=1):
                gap = float(item["gap_to_threshold"])
                is_ref = bool(item.get("reference_only", False)) or regime_blocked
                pf_skip = str(item.get("portfolio_skip_reason") or "").strip()
                if is_ref:
                    badge = f"参考:基準超 `{gap:+.4f}` / 見送り" if gap >= 0.0 else f"参考:ラインまで `{gap:+.4f}`"
                elif item.get("passed") and pf_skip:
                    badge = f"✅合格・スキップ:{pf_skip}"
                else:
                    badge = "✅合格" if item.get("passed") else f"ラインまで `{gap:+.4f}`"
                atr_val = item.get("atr_pct_14")
                atr_str = f" / ATR `{float(atr_val):.1f}%`" if atr_val is not None else ""
                rank_lines.append(
                    f"{idx}. **{item['name']} (`{item['code']}`)** `{item['score']:.4f}` ({badge} / 終値 ¥{item['latest_close']:,.0f}{atr_str})"
                )
            skipped_pf = scan_meta.get("skipped_portfolio_candidates") or []
            if skipped_pf:
                sk_summary = ", ".join(
                    f"{s['name']}({s['code']}:{s['skip_reason']})" for s in skipped_pf[:5]
                )
                if len(skipped_pf) > 5:
                    sk_summary += f" 他{len(skipped_pf) - 5}件"
                rank_lines.append(f"⏭️ 審査前スキップ: {sk_summary}")
            quarantined = scan_meta.get("quarantined_split_tickers") or []
            if quarantined:
                q_summary = ", ".join(
                    f"{q.get('name', q['code'])}({q['code']}: {float(q['jump_pct']):+.1f}%)"
                    for q in quarantined[:4]
                )
                if len(quarantined) > 4:
                    q_summary += f" 他{len(quarantined) - 4}件"
                rank_lines.append(f"⚠️ 分割未反映/価格異常により除外({len(quarantined)}銘柄): {q_summary}")
            rank_val = "\n".join(rank_lines)
        else:
            rank_val = f"{header}\n本日はフィルター通過対象なし（急落レジーム回避または該当なし）"
        fields.append({"name": "🔎 本日の定量ランキングTOP3（参考）", "value": rank_val[:1000], "inline": False})

    footer_text = "JP Swing AI — Phase 3 Paper Trading Virtual Account (SQLite)"
    if has_pdf_attachment:
        footer_text += " | 📎 詳細分析PDFを添付"

    embed: dict[str, Any] = {
        "title": f"📒 仮想口座 日次レポート ({summary.trading_date})",
        "description": f"ペーパートレード仮想口座（初期資金 ¥{summary.initial_capital_jpy:,.0f} / S株1株単位・往復コスト0.3%反映）",
        "color": color,
        "fields": fields,
        "footer": {"text": footer_text},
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
    scan_meta: dict[str, Any] | None = None,
    webhook_url: str | None = None,
    dry_run: bool = False,
    output_dir: Path | None = None,
    pdf_path: Path | None = None,
) -> dict[str, Any]:
    pdf_file = Path(pdf_path) if pdf_path is not None else None
    has_pdf = bool(pdf_file is not None and pdf_file.exists())

    payload = build_daily_paper_report_payload(
        summary=summary,
        pending_next_day=pending_next_day,
        max_holding_days=max_holding_days,
        scan_meta=scan_meta,
        has_pdf_attachment=has_pdf,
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
        return {
            "sent": False,
            "mode": mode,
            "payload": payload,
            "pdf_path": str(pdf_file) if has_pdf else None,
        }

    for attempt in range(1, 4):
        try:
            if has_pdf and pdf_file is not None:
                with pdf_file.open("rb") as fh:
                    resp = requests.post(
                        url,
                        data={"payload_json": json.dumps(payload, ensure_ascii=False)},
                        files={"file": (pdf_file.name, fh, "application/pdf")},
                        timeout=30,
                    )
            else:
                resp = requests.post(url, json=payload, timeout=20)
            if resp.status_code == 429:
                retry_after = float(resp.json().get("retry_after", 2.0))
                time.sleep(min(retry_after, 10.0))
                continue
            resp.raise_for_status()
            logger.info(
                "Daily paper report sent to Discord [HTTP %d]%s",
                resp.status_code,
                f" with PDF ({pdf_file.name})" if has_pdf and pdf_file is not None else "",
            )
            return {"sent": True, "status_code": resp.status_code, "pdf_attached": has_pdf}
        except Exception as exc:
            logger.warning("Daily report send failed (attempt %d): %s", attempt, exc)
            time.sleep(1.5 * attempt)

    return {"sent": False, "mode": "error", "pdf_attached": False}
