from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import requests

from src.swing.pipeline.daily_candidates import BuyCandidate
from src.swing.veto.llm_veto import VetoDecision
from src.swing.veto.news_fetcher import CompanyIntelBundle

logger = logging.getLogger(__name__)


def build_candidate_discord_payload(
    candidate: BuyCandidate,
    veto: VetoDecision,
    intel: CompanyIntelBundle,
    chart_filename: str | None = None,
    *,
    is_preview: bool = False,
) -> dict[str, Any]:
    """Construct a rich Discord Webhook Embed payload for a Veto-passed buy candidate."""
    if veto.veto:
        raise ValueError(f"Refusing to build buy notification for Veto-rejected stock: {candidate.code}")

    prefix = "[プレビュー確認] " if is_preview else ""
    has_caution = bool(getattr(veto, "caution_flags", None))
    color = 0xF39C12 if (veto.is_overheated or has_caution) else 0x2ECC71

    earnings_txt = (
        f"{intel.upcoming_earnings_date} ({intel.business_days_to_earnings:+d}営業日)"
        if intel.upcoming_earnings_date is not None and intel.business_days_to_earnings is not None
        else "直近予定なし/未取得"
    )

    # Top headlines (TDnet first, then news)
    headline_lines: list[str] = []
    for d in intel.disclosures[:3]:
        item_txt = f"• [TDnet {d.published_at[:10]}] {d.title[:65]}"
        if d.url:
            item_txt = f"• [TDnet {d.published_at[:10]}] [{d.title[:55]}]({d.url})"
        headline_lines.append(item_txt)
    for n in intel.news[: max(0, 4 - len(headline_lines))]:
        item_txt = f"• [News {n.published_at[:10]}] {n.title[:65]}"
        headline_lines.append(item_txt)
    headlines_val = "\n".join(headline_lines) if headline_lines else "直近14日以内の大きな開示・ニュースなし"

    order_val = (
        f"**推奨エントリー目安（翌始値想定）**: ¥{candidate.recommended_entry_price:,.1f}\n"
        f"**逆指値ライン（損切り）**: ¥{candidate.stop_loss_price:,.1f} ({candidate.stop_loss_pct_from_entry:+.1f}%)\n"
        f"**トレーリング発動（+8%）**: ¥{candidate.trailing_activation_price:,.1f}（以降 高値-6%）\n"
        f"**推奨株数（S株 1株単位）**: **{candidate.recommended_shares}株**（概算 ¥{candidate.estimated_budget_jpy:,.0f}）"
    )

    quant_val = (
        f"スコア: `{candidate.score:.4f}` / 動的閾値: `{candidate.dynamic_threshold:.4f}`\n"
        f"5日騰落: `{candidate.ret_5d_pct:+.1f}%` | 20日騰落: `{candidate.ret_20d_pct:+.1f}%`\n"
        f"20日線乖離: `{candidate.sma_dev_20_pct:+.1f}%` | RSI(14): `{candidate.rsi_14:.1f}` | ATR%: `{candidate.atr_pct_14:.2f}%`\n"
        f"20日平均売買代金: `{candidate.avg_turnover_20d_jpy/1e8:.1f}億円` | 決算予定: `{earnings_txt}`"
    )

    oh_badge = "⚠️ 過熱感に注意" if veto.is_overheated else "✅ 過熱感なし"
    provider_desc = f"`{veto.provider_used}`"
    fallback_reason = str(getattr(veto, "fallback_reason", "") or "").strip()
    if veto.provider_used == "rule_only" and fallback_reason:
        provider_desc += f" (⚠️ フォールバック理由: {fallback_reason[:140]})"

    fields: list[dict[str, Any]] = [
        {"name": "📌 発注・リスク管理プラン", "value": order_val, "inline": False},
        {"name": "📊 定量・テクニカル指標", "value": quant_val, "inline": False},
        {"name": "📰 材料・適時開示 要約", "value": veto.material_summary[:1000], "inline": False},
        {"name": f"🔥 過熱感チェック ({oh_badge})", "value": veto.overheat_comment[:1000], "inline": False},
    ]
    if has_caution:
        caution_val = "\n".join(f"• {c}" for c in veto.caution_flags[:5])
        fields.append({"name": "⚠️ 警戒事項（ニュース・需給リスク）", "value": caution_val[:1000], "inline": False})
    fields.append({"name": "🔗 主な直近開示・ニュース", "value": headlines_val[:1000], "inline": False})

    title_icon = "🟡" if has_caution else "🟢"
    embed: dict[str, Any] = {
        "title": f"{prefix}{title_icon} スイング買い候補通過: {candidate.name} ({candidate.code})",
        "description": f"業種: **{candidate.sector33}** | シグナル日: `{candidate.signal_date}` | 審査: {provider_desc}",
        "color": color,
        "fields": fields,
        "footer": {
            "text": "Phase 1 採用モデル (10年Expanding/半減期2.5年/動的q=0.995) + Phase 2 Hard Veto通過"
        },
    }
    if chart_filename:
        embed["image"] = {"url": f"attachment://{chart_filename}"}

    return {
        "username": "JP Swing AI Bot",
        "embeds": [embed],
    }


def send_discord_candidate(
    candidate: BuyCandidate,
    veto: VetoDecision,
    intel: CompanyIntelBundle,
    chart_path: Path | None,
    *,
    webhook_url: str | None = None,
    dry_run: bool = False,
    output_dir: Path | None = None,
    is_preview: bool = False,
) -> dict[str, Any]:
    """Send a Veto-passed candidate with its 3-month chart PNG to Discord Webhook,
    or save payload locally when `dry_run=True` or webhook URL is not configured.
    """
    url = (webhook_url or os.environ.get("DISCORD_WEBHOOK_URL", "")).strip()
    chart_name = chart_path.name if chart_path is not None else None
    payload = build_candidate_discord_payload(
        candidate=candidate,
        veto=veto,
        intel=intel,
        chart_filename=chart_name,
        is_preview=is_preview,
    )

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        payload_path = output_dir / f"discord_payload_{candidate.code}.json"
        payload_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    if dry_run or not url:
        mode = "dry_run" if dry_run else "no_webhook_url"
        logger.info(
            "Discord notification skipped (%s) for %s (%s); payload & chart saved locally.",
            mode,
            candidate.name,
            candidate.code,
        )
        return {"sent": False, "mode": mode, "code": candidate.code, "payload": payload}

    for attempt in range(1, 4):
        try:
            if chart_path is not None and chart_path.exists():
                with chart_path.open("rb") as f:
                    resp = requests.post(
                        url,
                        data={"payload_json": json.dumps(payload, ensure_ascii=False)},
                        files={"file": (chart_path.name, f, "image/png")},
                        timeout=20,
                    )
            else:
                resp = requests.post(url, json=payload, timeout=20)

            if resp.status_code == 429:
                retry_after = float(resp.json().get("retry_after", 2.0))
                time.sleep(min(retry_after, 10.0))
                continue
            resp.raise_for_status()
            logger.info("Discord notification sent for %s (%s) [HTTP %d]", candidate.name, candidate.code, resp.status_code)
            return {"sent": True, "status_code": resp.status_code, "code": candidate.code}
        except Exception as exc:
            logger.warning("Discord webhook send failed (attempt %d) for %s: %s", attempt, candidate.code, exc)
            time.sleep(1.5 * attempt)

    return {"sent": False, "mode": "error", "code": candidate.code}
