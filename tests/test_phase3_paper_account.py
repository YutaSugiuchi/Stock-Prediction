from __future__ import annotations

import math
from pathlib import Path

import pytest

from src.swing.config import PortfolioConfig
from src.swing.paper_trade.account import PaperAccountLedger
from src.swing.paper_trade.report import build_daily_paper_report_payload, send_daily_paper_report


def _cfg(cap: float = 500_000.0) -> PortfolioConfig:
    return PortfolioConfig(
        initial_capital_jpy=cap,
        max_positions=3,
        max_position_pct=0.30,
        lot_size=1,
        round_trip_cost_pct=0.003,
        stop_loss_mode="fixed_pct",
        stop_loss_pct=0.08,
        take_profit_pct=None,
        enable_trailing_stop=True,
        trailing_activation_pct=0.08,
        trailing_stop_pct=0.06,
        max_holding_days=5,
        min_score_threshold=0.50,
    )


def test_paper_account_next_open_fill_trailing_stop_and_idempotency(tmp_path: Path) -> None:
    db_path = tmp_path / "paper.sqlite3"
    cfg = _cfg(500_000.0)

    with PaperAccountLedger(db_path) as ledger:
        ledger.initialize(500_000.0)

        # Day 0 close: queue Veto-passed candidate
        n = ledger.queue_pending_orders(
            "2026-12-01",
            [
                {
                    "code": "7203",
                    "name": "トヨタ自動車",
                    "sector33": "輸送用機器",
                    "score": 0.52,
                    "atr_14": 50.0,
                    "recommended_entry_price": 2000.0,
                    "stop_loss_price": 1840.0,
                }
            ],
        )
        assert n == 1

        # Day 1: fills strictly at Day 1 OPEN (2050, NOT Day 0 close 2000) + 0.15% cost
        s1 = ledger.process_trading_day(
            "2026-12-02",
            {"7203": {"open": 2050.0, "high": 2250.0, "low": 2040.0, "close": 2220.0, "atr_14": 55.0}},
            cfg,
        )
        assert s1.already_processed is False
        assert len(s1.opened_today) == 1
        assert len(s1.closed_today) == 0
        expected_entry = 2050.0 * 1.0015
        expected_shares = math.floor((500_000.0 * 0.30) / expected_entry)
        assert s1.opened_today[0]["entry_price"] == pytest.approx(expected_entry)
        assert s1.opened_today[0]["shares"] == expected_shares

        # Idempotency check: running same trading date twice must NOT double-fill or alter cash
        cash_after_day1 = s1.cash_jpy
        s1_dup = ledger.process_trading_day(
            "2026-12-02",
            {"7203": {"open": 2050.0, "high": 2250.0, "low": 2040.0, "close": 2220.0, "atr_14": 55.0}},
            cfg,
        )
        assert s1_dup.already_processed is True
        assert s1_dup.cash_jpy == pytest.approx(cash_after_day1)

        # After Day 1 (high=2250 -> +9.6% >= +8%), trailing stop should now be active for Day 2 at 2250 * 0.94 = 2115
        pos = ledger.get_open_positions()[0]
        assert pos["trailing_active"] == 1
        assert pos["stop_price"] == pytest.approx(2250.0 * 0.94)

        # Day 2: intraday low dips below 2115 -> trailing stop triggers and locks profit!
        s2 = ledger.process_trading_day(
            "2026-12-03",
            {"7203": {"open": 2200.0, "high": 2210.0, "low": 2090.0, "close": 2150.0, "atr_14": 55.0}},
            cfg,
        )
        assert len(s2.closed_today) == 1
        closed = s2.closed_today[0]
        assert closed["exit_reason"] == "trailing_stop"
        assert closed["exit_price"] == pytest.approx(2250.0 * 0.94 * (1.0 - 0.0015))
        assert closed["pnl_jpy"] > 0
        assert len(s2.open_positions) == 0
        assert s2.equity_jpy > 500_000.0
        assert s2.total_closed_trades == 1
        assert s2.win_rate_pct == pytest.approx(100.0)

        # CSV export & Discord daily report payload check
        csvs = ledger.export_csv_snapshots(tmp_path / "csv")
        assert csvs["trades"].exists() and csvs["daily_snapshots"].exists()

        rep = send_daily_paper_report(s2, pending_next_day=[], dry_run=True, output_dir=tmp_path / "rep")
        assert rep["sent"] is False
        assert (tmp_path / "rep" / "daily_report_2026-12-03.md").exists()
        assert "仮想口座 日次レポート" in rep["payload"]["embeds"][0]["title"]


def test_paper_account_gap_stop_loss_and_time_stop_and_3_position_cap(tmp_path: Path) -> None:
    db_path = tmp_path / "paper_cap.sqlite3"
    cfg = _cfg(300_000.0)
    cfg.max_holding_days = 2

    with PaperAccountLedger(db_path) as ledger:
        ledger.initialize(300_000.0)
        ledger.queue_pending_orders(
            "2026-12-01",
            [
                {"code": "1001", "name": "A社", "score": 0.90, "atr_14": 10.0},
                {"code": "1002", "name": "B社", "score": 0.85, "atr_14": 10.0},
                {"code": "1003", "name": "C社", "score": 0.80, "atr_14": 10.0},
                {"code": "1004", "name": "D社", "score": 0.75, "atr_14": 10.0},
            ],
        )

        # Day 1: only top 3 fill (max_positions=3); 4th expires
        bars_d1 = {
            c: {"open": 1000.0, "high": 1010.0, "low": 990.0, "close": 1005.0, "atr_14": 10.0}
            for c in ("1001", "1002", "1003", "1004")
        }
        s1 = ledger.process_trading_day("2026-12-02", bars_d1, cfg)
        assert len(s1.opened_today) == 3
        assert {o["code"] for o in s1.opened_today} == {"1001", "1002", "1003"}
        assert len(ledger.get_pending_orders()) == 0

        # Day 2: 1001 gaps down below -8% stop (open=850); 1002 & 1003 hit max_holding_days=2 time_stop
        bars_d2 = {
            "1001": {"open": 850.0, "high": 870.0, "low": 840.0, "close": 860.0, "atr_14": 10.0},
            "1002": {"open": 1010.0, "high": 1020.0, "low": 1000.0, "close": 1015.0, "atr_14": 10.0},
            "1003": {"open": 1010.0, "high": 1020.0, "low": 1000.0, "close": 1020.0, "atr_14": 10.0},
        }
        s2 = ledger.process_trading_day("2026-12-03", bars_d2, cfg)
        reasons = {c["code"]: c["exit_reason"] for c in s2.closed_today}
        assert reasons["1001"] == "stop_loss_gap"
        assert reasons["1002"] == "time_stop"
        assert reasons["1003"] == "time_stop"
        assert len(s2.open_positions) == 0

        payload = build_daily_paper_report_payload(
            s2,
            pending_next_day=[],
            scan_meta={
                "universe_count": 350,
                "eligible_count": 310,
                "dynamic_threshold": 0.5090,
                "quantile": 0.995,
                "nikkei_sma_dev_20_pct": -1.2,
                "top_ranked_preview": [
                    {
                        "code": "6407",
                        "name": "ＣＫＤ",
                        "score": 0.5065,
                        "gap_to_threshold": -0.0025,
                        "passed": False,
                        "latest_close": 3884.0,
                    }
                ],
            },
        )
        assert "stop_loss_gap" in payload["embeds"][0]["fields"][2]["value"]
        assert "本日の定量ランキングTOP3" in payload["embeds"][0]["fields"][4]["name"]
        assert "ＣＫＤ" in payload["embeds"][0]["fields"][4]["value"]


def test_paper_account_enforces_max_positions_per_sector(tmp_path: Path) -> None:
    db_path = tmp_path / "paper_sec.sqlite3"
    cfg = _cfg(500_000.0)
    cfg.max_positions_per_sector = 1

    with PaperAccountLedger(db_path) as ledger:
        ledger.initialize(500_000.0)
        ledger.queue_pending_orders(
            "2026-12-01",
            [
                {"code": "6526", "name": "ソシオネクスト", "sector33": "電気機器", "score": 0.90, "atr_14": 20.0},
                {"code": "6920", "name": "レーザーテック", "sector33": "電気機器", "score": 0.85, "atr_14": 20.0},
                {"code": "7203", "name": "トヨタ", "sector33": "輸送用機器", "score": 0.80, "atr_14": 20.0},
            ],
        )
        bars = {
            c: {"open": 1000.0, "high": 1010.0, "low": 990.0, "close": 1005.0, "atr_14": 20.0}
            for c in ("6526", "6920", "7203")
        }
        s1 = ledger.process_trading_day("2026-12-02", bars, cfg)
        assert {o["code"] for o in s1.opened_today} == {"6526", "7203"}
        skipped = ledger.conn.execute(
            "SELECT code, status, status_note FROM pending_orders WHERE code = '6920'"
        ).fetchone()
        assert skipped["status"] == "skipped"
        assert skipped["status_note"] == "sector_limit_reached"


def test_same_day_rerun_suppresses_duplicate_discord_notifications(tmp_path: Path) -> None:
    """Running twice on the same trading date must neither double-fill nor resend Discord notifications."""
    from scripts.run_daily_paper import should_skip_duplicate_notifications

    db_path = tmp_path / "paper_idem.sqlite3"
    cfg = _cfg(500_000.0)
    with PaperAccountLedger(db_path) as ledger:
        ledger.initialize(500_000.0)
        bars = {"7203": {"open": 2000.0, "high": 2050.0, "low": 1990.0, "close": 2020.0, "atr_14": 40.0}}

        s_first = ledger.process_trading_day("2026-12-15", bars, cfg)
        assert s_first.already_processed is False
        assert should_skip_duplicate_notifications(s_first.already_processed) is False

        # Second invocation on the same trading date
        s_second = ledger.process_trading_day("2026-12-15", bars, cfg)
        assert s_second.already_processed is True
        assert should_skip_duplicate_notifications(s_second.already_processed) is True
        assert should_skip_duplicate_notifications(s_second.already_processed, force_notify=True) is False
