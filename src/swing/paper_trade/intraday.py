from __future__ import annotations

import json
import logging
import os
import time
import warnings
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import yfinance as yf

from src.swing.market_calendar import JST
from src.swing.paper_trade.account import PaperAccountLedger

logger = logging.getLogger(__name__)


@dataclass
class IntradaySnapshot:
    code: str
    prev_close: float
    open_price: float
    high_price: float
    low_price: float
    last_price: float
    gap_pct: float
    day_change_pct: float
    as_of_time: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def fetch_intraday_snapshots(codes: list[str]) -> dict[str, IntradaySnapshot]:
    """Fetch latest delayed intraday OHLC snapshot via yfinance for a small list
    of active codes (open positions + pending orders, typically <= 8 tickers).
    """
    if not codes:
        return {}

    out: dict[str, IntradaySnapshot] = {}
    unique_codes = sorted(set(str(c) for c in codes))

    for code in unique_codes:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                t = yf.Ticker(f"{code}.T")
                daily = t.history(period="5d", interval="1d", auto_adjust=True)
                intra = t.history(period="2d", interval="15m", auto_adjust=True)

            if daily is None or daily.empty:
                continue
            daily = daily.dropna(subset=["Close"])
            if daily.empty:
                continue

            # Determine previous close vs today's session OHLC
            today_jst = datetime.now(JST).date()
            daily_dates = [pd.Timestamp(idx).tz_convert(JST).date() if getattr(idx, "tzinfo", None) else pd.Timestamp(idx).date() for idx in daily.index]

            if daily_dates[-1] == today_jst and len(daily) >= 2:
                prev_close = float(daily["Close"].iloc[-2])
                o_px = float(daily["Open"].iloc[-1])
                h_px = float(daily["High"].iloc[-1])
                l_px = float(daily["Low"].iloc[-1])
                c_px = float(daily["Close"].iloc[-1])
            else:
                prev_close = float(daily["Close"].iloc[-1])
                o_px = float(daily["Open"].iloc[-1])
                h_px = float(daily["High"].iloc[-1])
                l_px = float(daily["Low"].iloc[-1])
                c_px = float(daily["Close"].iloc[-1])

            as_of_str = datetime.now(JST).strftime("%Y-%m-%d %H:%M JST")
            if intra is not None and not intra.empty:
                intra = intra.dropna(subset=["Close"])
                if not intra.empty:
                    intra_dates = [
                        pd.Timestamp(idx).tz_convert(JST).date() if getattr(idx, "tzinfo", None) else pd.Timestamp(idx).date()
                        for idx in intra.index
                    ]
                    today_intra = intra[[d == today_jst for d in intra_dates]]
                    if not today_intra.empty:
                        o_px = float(today_intra["Open"].iloc[0])
                        h_px = float(today_intra["High"].max())
                        l_px = float(today_intra["Low"].min())
                        c_px = float(today_intra["Close"].iloc[-1])
                        last_ts = pd.Timestamp(today_intra.index[-1])
                        if getattr(last_ts, "tzinfo", None):
                            last_ts = last_ts.tz_convert(JST)
                        as_of_str = last_ts.strftime("%Y-%m-%d %H:%M JST")

            if prev_close <= 0 or o_px <= 0:
                continue

            gap_pct = (o_px / prev_close - 1.0) * 100.0
            day_chg = (c_px / prev_close - 1.0) * 100.0
            out[code] = IntradaySnapshot(
                code=code,
                prev_close=prev_close,
                open_price=o_px,
                high_price=h_px,
                low_price=l_px,
                last_price=c_px,
                gap_pct=gap_pct,
                day_change_pct=day_chg,
                as_of_time=as_of_str,
            )
        except Exception as exc:
            logger.warning("Intraday fetch failed for %s: %s", code, exc)

    return out


def evaluate_intraday_alerts(
    open_positions: list[dict[str, Any]],
    pending_orders: list[dict[str, Any]],
    snapshots: dict[str, IntradaySnapshot],
    *,
    mode: str = "morning",
    max_gap_up_pct: float = 5.0,
    max_gap_down_pct: float = -4.0,
    sharp_drop_pct: float = -5.0,
    trailing_activation_pct: float = 8.0,
    max_holding_days: int = 20,
) -> dict[str, Any]:
    """Evaluate morning open gaps and intraday protective stop / sharp-move alerts."""
    urgent_alerts: list[str] = []
    position_lines: list[str] = []
    pending_lines: list[str] = []

    # 1) Check open positions for stop-loss breach, sharp drop, trailing activation, or time-stop day
    for pos in open_positions:
        code = str(pos["code"])
        name = str(pos["name"])
        entry_px = float(pos["entry_price"])
        stop_px = float(pos["stop_price"])
        hold_next = int(pos["holding_days"]) + 1
        tr_active = bool(pos.get("trailing_active"))
        snap = snapshots.get(code)
        if snap is None:
            position_lines.append(f"• **{name} (`{code}`)**: 日中価格取得待ち")
            continue

        pnl_pct = (snap.last_price / entry_px - 1.0) * 100.0
        flags: list[str] = []

        if snap.low_price <= stop_px or snap.last_price <= stop_px:
            tag = "トレーリングライン" if tr_active else "逆指値ライン"
            msg = (
                f"🚨 **[{tag}到達] {name} (`{code}`)** "
                f"現在 ¥{snap.last_price:,.1f} / 安値 ¥{snap.low_price:,.1f} ≦ 逆指値 ¥{stop_px:,.1f} "
                f"(含み {pnl_pct:+.1f}%) → 損切り/利確決済を確認してください"
            )
            urgent_alerts.append(msg)
            flags.append("🚨逆指値割れ")
        elif snap.day_change_pct <= sharp_drop_pct:
            msg = (
                f"⚠️ **[急落警戒] {name} (`{code}`)** "
                f"前日比 {snap.day_change_pct:+.1f}% (現在 ¥{snap.last_price:,.1f} / 逆指値 ¥{stop_px:,.1f})"
            )
            urgent_alerts.append(msg)
            flags.append("⚠️急落")

        if (not tr_active) and ((snap.high_price / entry_px - 1.0) * 100.0 >= trailing_activation_pct):
            msg = (
                f"🔥 **[トレール発動水準 +{trailing_activation_pct:.0f}%到達] {name} (`{code}`)** "
                f"高値 ¥{snap.high_price:,.1f} (現在 {pnl_pct:+.1f}%) → 大引け後より建値以上トレール発動予定"
            )
            urgent_alerts.append(msg)
            flags.append("🔥トレール水準")

        if hold_next >= max_holding_days:
            msg = f"⏰ **[タイムストップ最終日 {hold_next}/{max_holding_days}日] {name} (`{code}`)** 本日大引けで期限決済予定"
            urgent_alerts.append(msg)
            flags.append("⏰期限最終日")

        flag_txt = f" [{' / '.join(flags)}]" if flags else ""
        position_lines.append(
            f"• **{name} (`{code}`)** 現¥{snap.last_price:,.1f} (前日比 {snap.day_change_pct:+.1f}% / 買値比 **{pnl_pct:+.1f}%**) | "
            f"逆指値¥{stop_px:,.1f} | {hold_next}/{max_holding_days}日{flag_txt}"
        )

    # 2) Morning mode: check pending orders' actual open gap vs previous close
    if mode == "morning":
        for order in pending_orders:
            code = str(order["code"])
            name = str(order["name"])
            snap = snapshots.get(code)
            if snap is None:
                pending_lines.append(f"• **{name} (`{code}`)**: 寄り付きデータ未取得")
                continue

            if snap.gap_pct >= max_gap_up_pct:
                msg = (
                    f"⚠️ **[異常ギャップアップ警戒] {name} (`{code}`)** "
                    f"始値 ¥{snap.open_price:,.1f} (前日比 **{snap.gap_pct:+.1f}%** ≧ +{max_gap_up_pct:.0f}%) → 高値飛びつき注意"
                )
                urgent_alerts.append(msg)
                status = "⚠️高値ギャップ注意"
            elif snap.gap_pct <= max_gap_down_pct:
                msg = (
                    f"🚨 **[異常ギャップダウン警戒] {name} (`{code}`)** "
                    f"始値 ¥{snap.open_price:,.1f} (前日比 **{snap.gap_pct:+.1f}%** ≦ {max_gap_down_pct:.0f}%) → 悪材料・見送り検討"
                )
                urgent_alerts.append(msg)
                status = "🚨急落ギャップ注意"
            else:
                status = "✅正常寄り付き"

            pending_lines.append(
                f"• **{name} (`{code}`)** 始値¥{snap.open_price:,.1f} (前日比 {snap.gap_pct:+.1f}%) / "
                f"現在¥{snap.last_price:,.1f} [{status}]"
            )

    return {
        "mode": mode,
        "has_urgent_alerts": len(urgent_alerts) > 0,
        "urgent_alerts": urgent_alerts,
        "position_lines": position_lines,
        "pending_lines": pending_lines,
    }


def build_intraday_discord_payload(eval_res: dict[str, Any], as_of_label: str) -> dict[str, Any]:
    mode = eval_res["mode"]
    has_urgent = bool(eval_res["has_urgent_alerts"])
    if mode == "morning":
        title = "🌅 朝イチ寄り付き ＆ 急変チェック (09:25)"
        desc = "寄り付き異常ギャップ確認・保有銘柄の逆指値監視（S株の後場始値締切は 10:30）"
    else:
        title = "🕒 大引け前 急変・逆指値チェック (15:00)"
        desc = "大引け(15:30)前の保有ポジション監視（逆指値割れ・急変・タイムストップ最終日）"

    color = 0xE74C3C if has_urgent else 0x3498DB
    fields: list[dict[str, Any]] = []

    if eval_res["urgent_alerts"]:
        fields.append(
            {
                "name": "🚨 緊急アラート（要確認）",
                "value": "\n".join(eval_res["urgent_alerts"])[:1000],
                "inline": False,
            }
        )
    if eval_res["pending_lines"]:
        fields.append(
            {
                "name": "📌 本日の新規買い候補（実始値・ギャップ確認）",
                "value": "\n".join(eval_res["pending_lines"])[:1000],
                "inline": False,
            }
        )
    if eval_res["position_lines"]:
        fields.append(
            {
                "name": "📦 保有中ポジション リアルタイム状況（約15-20分遅延）",
                "value": "\n".join(eval_res["position_lines"])[:1000],
                "inline": False,
            }
        )

    if not fields:
        fields.append(
            {
                "name": "✅ 異常なし",
                "value": "保有銘柄・新規候補ともに特段の異常は検知されませんでした。",
                "inline": False,
            }
        )

    return {
        "username": "JP Swing AI Intraday Monitor",
        "embeds": [
            {
                "title": f"{title} [{as_of_label}]",
                "description": desc,
                "color": color,
                "fields": fields,
                "footer": {"text": "JP Swing AI — Intraday Risk Monitor (yfinance ~15-20min delay)"},
            }
        ],
    }


def send_intraday_discord_alert(
    payload: dict[str, Any],
    *,
    webhook_url: str | None = None,
    dry_run: bool = False,
    output_path: Path | None = None,
) -> dict[str, Any]:
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    url = (webhook_url or os.environ.get("DISCORD_WEBHOOK_URL", "")).strip()
    if dry_run or not url:
        mode = "dry_run" if dry_run else "no_webhook_url"
        logger.info("Intraday Discord notification skipped (%s).", mode)
        return {"sent": False, "mode": mode}

    for attempt in range(1, 4):
        try:
            resp = requests.post(url, json=payload, timeout=20)
            if resp.status_code == 429:
                time.sleep(min(float(resp.json().get("retry_after", 2.0)), 10.0))
                continue
            resp.raise_for_status()
            logger.info("Intraday Discord alert sent [HTTP %d]", resp.status_code)
            return {"sent": True, "status_code": resp.status_code}
        except Exception as exc:
            logger.warning("Intraday Discord post failed (attempt %d): %s", attempt, exc)
            time.sleep(1.5 * attempt)

    return {"sent": False, "mode": "error"}
