from __future__ import annotations

from datetime import date

from src.swing.market_calendar import is_tse_trading_day
from src.swing.paper_trade.intraday import (
    IntradaySnapshot,
    build_intraday_discord_payload,
    evaluate_intraday_alerts,
)


def test_tse_trading_day_blocks_weekends_new_year_and_jp_holidays() -> None:
    # Weekend (Saturday & Sunday)
    ok, reason = is_tse_trading_day(date(2026, 12, 12))
    assert not ok and reason == "weekend"
    ok, reason = is_tse_trading_day(date(2026, 12, 13))
    assert not ok and reason == "weekend"

    # Normal Monday (2026-12-14)
    ok, reason = is_tse_trading_day(date(2026, 12, 14))
    assert ok and reason == "trading_day"

    # Year-end / New Year TSE closure (weekday Dec 31 / Jan 1 -> tse_new_year_closure; Jan 2/3 2027 are weekend)
    for d in (date(2026, 12, 31), date(2027, 1, 1)):
        ok, reason = is_tse_trading_day(d)
        assert not ok and reason == "tse_new_year_closure"
    for d in (date(2027, 1, 2), date(2027, 1, 3)):
        ok, reason = is_tse_trading_day(d)
        assert not ok and reason in ("tse_new_year_closure", "weekend")

    # Japanese public holidays (Coming of Age Day 2027-01-11, National Foundation Day 2027-02-11)
    ok, reason = is_tse_trading_day(date(2027, 1, 11))
    assert not ok and reason == "jp_public_holiday"
    ok, reason = is_tse_trading_day(date(2027, 2, 11))
    assert not ok and reason == "jp_public_holiday"


def test_intraday_alerts_detect_stop_breach_and_abnormal_morning_gaps() -> None:
    open_positions = [
        {
            "code": "7203",
            "name": "トヨタ自動車",
            "entry_price": 2000.0,
            "stop_price": 1840.0,
            "holding_days": 3,
            "trailing_active": 0,
        },
        {
            "code": "6758",
            "name": "ソニーG",
            "entry_price": 3000.0,
            "stop_price": 2760.0,
            "holding_days": 5,
            "trailing_active": 0,
        },
    ]
    pending_orders = [
        {"code": "6407", "name": "ＣＫＤ"},
        {"code": "7729", "name": "東京精密"},
    ]
    snapshots = {
        # 7203 breached stop_price (1840) intraday!
        "7203": IntradaySnapshot("7203", 1900.0, 1860.0, 1870.0, 1820.0, 1830.0, -2.1, -3.7, "2026-12-14 09:25 JST"),
        # 6758 surged +9% -> hits +8% trailing activation level!
        "6758": IntradaySnapshot("6758", 3150.0, 3200.0, 3280.0, 3190.0, 3270.0, 1.6, 3.8, "2026-12-14 09:25 JST"),
        # 6407 gapped up +6.5% -> abnormal high gap warning!
        "6407": IntradaySnapshot("6407", 3800.0, 4047.0, 4060.0, 4000.0, 4020.0, 6.5, 5.8, "2026-12-14 09:25 JST"),
        # 7729 opened cleanly (+0.8%) -> normal open
        "7729": IntradaySnapshot("7729", 12000.0, 12096.0, 12150.0, 12050.0, 12110.0, 0.8, 0.9, "2026-12-14 09:25 JST"),
    }

    res = evaluate_intraday_alerts(
        open_positions=open_positions,
        pending_orders=pending_orders,
        snapshots=snapshots,
        mode="morning",
    )
    assert res["has_urgent_alerts"] is True
    assert any("逆指値ライン到達" in a and "7203" in a for a in res["urgent_alerts"])
    assert any("トレール発動水準" in a and "6758" in a for a in res["urgent_alerts"])
    assert any("異常ギャップアップ警戒" in a and "6407" in a for a in res["urgent_alerts"])
    assert any("正常寄り付き" in line and "7729" in line for line in res["pending_lines"])

    payload = build_intraday_discord_payload(res, "2026-12-14 09:25 JST")
    assert payload["embeds"][0]["color"] == 0xE74C3C  # Red for urgent alerts
    assert "朝イチ寄り付き" in payload["embeds"][0]["title"]
