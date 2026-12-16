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


def test_always_on_top3_preview_when_regime_blocked(tmp_path: Path) -> None:
    """Even when Nikkei regime blocks new entries (eligible_count=0), TOP3 raw scores must be shown."""
    db_path = tmp_path / "paper_regime.sqlite3"
    cfg = _cfg(500_000.0)
    with PaperAccountLedger(db_path) as ledger:
        ledger.initialize(500_000.0)
        s = ledger.process_trading_day(
            "2026-12-16",
            {"7203": {"open": 2000.0, "high": 2010.0, "low": 1990.0, "close": 2005.0, "atr_14": 40.0}},
            cfg,
        )
    scan_meta = {
        "universe_count": 350,
        "eligible_count": 0,
        "passed_count": 0,
        "dynamic_threshold": 0.5060,
        "quantile": 0.995,
        "nikkei_sma_dev_20_pct": -1.7,
        "min_nikkei_sma_dev_20_pct": 0.0,
        "regime_blocked": True,
        "regime_block_reason": "日経20日乖離 -1.70% < 基準 +0.0%",
        "top_ranked_preview": [
            {
                "code": "6407",
                "name": "ＣＫＤ",
                "sector33": "機械",
                "score": 0.5112,
                "gap_to_threshold": 0.0052,
                "passed": False,
                "reference_only": True,
                "filter_status": "日経見送り",
                "latest_close": 3884.0,
                "atr_pct_14": 3.4,
            },
            {
                "code": "7203",
                "name": "トヨタ自動車",
                "sector33": "輸送用機器",
                "score": 0.5045,
                "gap_to_threshold": -0.0015,
                "passed": False,
                "reference_only": True,
                "filter_status": "日経見送り",
                "latest_close": 2950.0,
                "atr_pct_14": 2.1,
            },
            {
                "code": "8035",
                "name": "東京エレクトロン",
                "sector33": "電気機器",
                "score": 0.5031,
                "gap_to_threshold": -0.0029,
                "passed": False,
                "reference_only": True,
                "filter_status": "日経見送り",
                "latest_close": 24100.0,
                "atr_pct_14": 3.8,
            },
        ],
    }
    payload = build_daily_paper_report_payload(s, pending_next_day=[], scan_meta=scan_meta, has_pdf_attachment=True)
    rank_field = payload["embeds"][0]["fields"][4]
    assert "新規見送り" in rank_field["value"]
    assert "ＣＫＤ" in rank_field["value"]
    assert "トヨタ自動車" in rank_field["value"]
    assert "東京エレクトロン" in rank_field["value"]
    assert "参考:基準超" in rank_field["value"]
    assert "詳細分析PDFを添付" in payload["embeds"][0]["footer"]["text"]


def test_render_daily_pdf_report_and_discord_multipart_attachment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Daily PDF report must render cleanly to a valid multi-page PDF and attach as multipart/form-data."""
    import pandas as pd
    import src.swing.paper_trade.report as report_mod
    from src.swing.paper_trade.pdf_report import render_daily_pdf_report

    db_path = tmp_path / "paper_pdf.sqlite3"
    cfg = _cfg(500_000.0)
    with PaperAccountLedger(db_path) as ledger:
        ledger.initialize(500_000.0)
        ledger.queue_pending_orders(
            "2026-12-15",
            [{"code": "7203", "name": "トヨタ自動車", "sector33": "輸送用機器", "score": 0.52, "atr_14": 50.0}],
        )
        s = ledger.process_trading_day(
            "2026-12-16",
            {"7203": {"open": 2000.0, "high": 2060.0, "low": 1990.0, "close": 2040.0, "atr_14": 50.0}},
            cfg,
        )
        snapshots_df = pd.read_sql_query("SELECT * FROM daily_snapshots ORDER BY date", ledger.conn)

    scan_meta = {
        "universe_count": 340,
        "eligible_count": 0,
        "passed_count": 0,
        "dynamic_threshold": 0.5060,
        "quantile": 0.995,
        "nikkei_sma_dev_20_pct": -1.7,
        "min_nikkei_sma_dev_20_pct": 0.0,
        "regime_blocked": True,
        "regime_block_reason": "日経20日乖離 -1.70% < 基準 +0.0%",
        "top_ranked_top10": [
            {
                "code": f"{1000 + i}",
                "name": f"テスト銘柄{i}",
                "sector33": "電気機器",
                "score": round(0.512 - i * 0.002, 4),
                "gap_to_threshold": round(0.006 - i * 0.002, 4),
                "passed": False,
                "reference_only": True,
                "filter_status": "日経見送り" if i < 7 else "ATR上限超",
                "latest_close": 2500.0 + i * 100.0,
                "atr_pct_14": 3.2 + i * 0.3,
                "sma_dev_20_pct": 1.5 - i * 0.4,
                "rsi_14": 55.0 + i,
            }
            for i in range(10)
        ],
        "score_distribution": {
            "count": 340,
            "stock_filter_pass_count": 290,
            "above_threshold_count": 3,
            "min": 0.451,
            "median": 0.492,
            "p95": 0.504,
            "max": 0.512,
            "scores": [0.47 + (i % 40) * 0.001 for i in range(340)],
        },
        "market_snapshot": {
            "nikkei_close": 38850.5,
            "nikkei_ret_1d_pct": -1.15,
            "nikkei_ret_5d_pct": -1.85,
            "nikkei_ret_20d_pct": -0.95,
            "nikkei_sma_dev_20_pct": -1.70,
            "topix_etf_close": 2740.0,
            "topix_ret_5d_pct": -1.20,
            "topix_ret_20d_pct": -0.50,
            "usdjpy_close": 153.40,
            "usdjpy_ret_5d_pct": 0.85,
            "usdjpy_ret_20d_pct": 1.40,
            "vix_level": 16.4,
            "vix_ret_5d_pct": 8.2,
            "us10y_level": 4.32,
            "us10y_diff_5d": 0.08,
            "advancers_count": 110,
            "decliners_count": 220,
            "unchanged_count": 10,
            "median_ret_1d_pct": -0.65,
            "mean_atr_pct_14": 3.12,
            "pct_above_sma20": 42.5,
            "sector_top3": [{"sector": "銀行業", "ret_1d_pct": 0.95, "count": 12}],
            "sector_bottom3": [{"sector": "電気機器", "ret_1d_pct": -1.85, "count": 45}],
        },
    }
    veto_records = [
        {
            "code": "5805",
            "name": "ＳＷＣＣ",
            "score": 0.512,
            "veto": True,
            "veto_category": "analyst_downgrade",
            "veto_reason": "大和証券が目標株価引き下げ",
            "material_summary": "直近3営業日以内の目標株価引き下げを検知",
            "caution_flags": ["目標株価引き下げ"],
            "provider_used": "gemini",
            "fallback_reason": None,
        }
    ]

    pdf_file = render_daily_pdf_report(
        summary=s,
        pending_next_day=[],
        output_path=tmp_path / "daily_report_2026-12-16.pdf",
        scan_meta=scan_meta,
        snapshots_df=snapshots_df,
        veto_records=veto_records,
    )
    assert pdf_file.exists()
    raw_bytes = pdf_file.read_bytes()
    assert raw_bytes.startswith(b"%PDF-")
    assert len(raw_bytes) > 10_000

    captured: dict = {}

    class _DummyResp:
        status_code = 200

        def raise_for_status(self) -> None:
            return None

    def _fake_post(url, data=None, files=None, json=None, timeout=None):
        captured["url"] = url
        captured["data"] = data
        captured["files_meta"] = {k: (v[0], v[2], len(v[1].read())) for k, v in (files or {}).items()}
        captured["json"] = json
        return _DummyResp()

    monkeypatch.setattr(report_mod.requests, "post", _fake_post)
    res = send_daily_paper_report(
        s,
        pending_next_day=[],
        scan_meta=scan_meta,
        webhook_url="https://discord.example/api/webhooks/test",
        dry_run=False,
        output_dir=tmp_path / "reports",
        pdf_path=pdf_file,
    )
    assert res["sent"] is True
    assert res["pdf_attached"] is True
    assert captured["json"] is None
    assert "payload_json" in captured["data"]
    assert captured["files_meta"]["file"][0] == "daily_report_2026-12-16.pdf"
    assert captured["files_meta"]["file"][1] == "application/pdf"
    assert captured["files_meta"]["file"][2] == len(raw_bytes)
