from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from src.swing.config import EarningsFilterConfig, Phase2Config, load_config
from src.swing.notify.chart import render_3month_candlestick_chart
from src.swing.notify.discord import build_candidate_discord_payload, send_discord_candidate
from src.swing.pipeline.daily_candidates import BuyCandidate, compute_order_plan
from src.swing.veto.llm_veto import evaluate_candidate_veto, evaluate_rule_based_veto
from src.swing.veto.news_fetcher import CompanyIntelBundle, DisclosureItem, NewsItem


def _sample_candidate() -> BuyCandidate:
    return BuyCandidate(
        signal_date="2026-12-11",
        code="7203",
        name="トヨタ自動車",
        sector33="輸送用機器",
        score=0.5182,
        dynamic_threshold=0.5120,
        passed_threshold=True,
        latest_close=2800.0,
        recommended_entry_price=2800.0,
        stop_loss_price=2580.0,
        stop_loss_pct_from_entry=-8.0,
        trailing_activation_price=3028.5,
        recommended_shares=53,
        estimated_budget_jpy=148_622.0,
        atr_14=65.0,
        atr_pct_14=2.32,
        ret_5d_pct=2.1,
        ret_20d_pct=5.4,
        sma_dev_20_pct=2.8,
        rsi_14=58.5,
        avg_turnover_20d_jpy=50_000_000_000.0,
        nikkei_sma_dev_20_pct=1.2,
    )


def test_rule_hard_veto_catches_dilution_downgrade_scandal_and_earnings() -> None:
    cfg = EarningsFilterConfig(exclude_days_before=2, exclude_days_after=2)

    # 1) Dilution (MS warrants / third-party allotment)
    b_dil = CompanyIntelBundle(
        code="1234",
        name="テスト社",
        as_of_date="2026-12-11",
        disclosures=[DisclosureItem("2026-12-10 15:00", "第三者割当による行使価額修正条項付新株予約権の発行に関するお知らせ")],
    )
    v, cat, _ = evaluate_rule_based_veto(b_dil, cfg)
    assert v is True and cat == "dilution"

    # 2) Downgrade
    b_down = CompanyIntelBundle(
        code="1234",
        name="テスト社",
        as_of_date="2026-12-11",
        disclosures=[DisclosureItem("2026-12-10 15:30", "通期業績予想の下方修正および減配に関するお知らせ")],
    )
    v, cat, _ = evaluate_rule_based_veto(b_down, cfg)
    assert v is True and cat == "downgrade"

    # 3) Scandal
    b_scan = CompanyIntelBundle(
        code="1234",
        name="テスト社",
        as_of_date="2026-12-11",
        news=[NewsItem("2026-12-09 12:00", "金融庁、テスト社に対し業務改善命令の行政処分")],
    )
    v, cat, _ = evaluate_rule_based_veto(b_scan, cfg)
    assert v is True and cat == "scandal"

    # 4) Earnings announcement within +-2 business days
    b_earn = CompanyIntelBundle(
        code="1234",
        name="テスト社",
        as_of_date="2026-12-11",
        upcoming_earnings_date="2026-12-14",
        business_days_to_earnings=1,
    )
    v, cat, _ = evaluate_rule_based_veto(b_earn, cfg)
    assert v is True and cat == "earnings_blackout"

    # 5) Clean positive catalyst must NOT trigger false veto
    b_clean = CompanyIntelBundle(
        code="7203",
        name="トヨタ自動車",
        as_of_date="2026-12-11",
        upcoming_earnings_date="2027-02-05",
        business_days_to_earnings=38,
        disclosures=[DisclosureItem("2026-12-08 15:00", "自己株式の取得状況および取得終了に関するお知らせ")],
        news=[NewsItem("2026-12-10 09:00", "トヨタ、次世代EV向け電池の新規投資を発表")],
    )
    v, cat, _ = evaluate_rule_based_veto(b_clean, cfg)
    assert v is False and cat == "none"


def test_rule_hard_veto_overrides_permissive_llm_response() -> None:
    """Fail-safe guarantee: even if mocked LLM mistakenly returns veto=False,
    a clear dilution disclosure MUST still be Hard-Vetoed.
    """
    cand = _sample_candidate()
    intel = CompanyIntelBundle(
        code=cand.code,
        name=cand.name,
        as_of_date=cand.signal_date,
        disclosures=[DisclosureItem("2026-12-10 15:00", "公募増資および新株予約権発行に関するお知らせ")],
    )
    mock_llm_json = {
        "veto": False,
        "veto_category": "none",
        "veto_reason": "",
        "material_summary": "資金調達を発表",
        "overheat_check": {"is_overheated": False, "comment": "問題なし"},
        "confidence": "medium",
    }
    with patch.dict("os.environ", {"GEMINI_API_KEY": "dummy-key"}):
        with patch("src.swing.veto.llm_veto._call_gemini_json", return_value=mock_llm_json):
            dec = evaluate_candidate_veto(cand, intel, Phase2Config(llm_provider="gemini"))

    assert dec.veto is True
    assert dec.veto_category == "dilution"
    assert dec.rule_veto_triggered is True


def test_chart_render_and_discord_payload_refuses_vetoed_stock(tmp_path: Path) -> None:
    cand = _sample_candidate()
    dates = pd.bdate_range("2026-08-01", periods=80)
    rng = np.random.default_rng(1)
    closes = 2600.0 + np.cumsum(rng.normal(2.0, 25.0, size=len(dates)))
    ohlcv = pd.DataFrame(
        {
            "date": dates,
            "open": closes * 0.995,
            "high": closes * 1.015,
            "low": closes * 0.985,
            "close": closes,
            "volume": rng.integers(500_000, 2_000_000, size=len(dates)),
        }
    )

    chart_file = render_3month_candlestick_chart(ohlcv, cand, tmp_path / "chart.png", lookback_days=65)
    assert chart_file.exists() and chart_file.stat().st_size > 10_000

    clean_intel = CompanyIntelBundle(code=cand.code, name=cand.name, as_of_date=cand.signal_date)
    pass_dec = evaluate_candidate_veto(cand, clean_intel, Phase2Config(llm_provider="rule_only"))
    assert pass_dec.veto is False

    res = send_discord_candidate(
        cand,
        pass_dec,
        clean_intel,
        chart_file,
        dry_run=True,
        output_dir=tmp_path,
    )
    assert res["sent"] is False
    assert (tmp_path / f"discord_payload_{cand.code}.json").exists()
    assert res["payload"]["embeds"][0]["image"]["url"] == "attachment://chart.png"

    # Vetoed candidate MUST raise if someone tries to build a buy notification
    bad_intel = CompanyIntelBundle(
        code=cand.code,
        name=cand.name,
        as_of_date=cand.signal_date,
        disclosures=[DisclosureItem("2026-12-10", "業績予想の下方修正に関するお知らせ")],
    )
    bad_dec = evaluate_candidate_veto(cand, bad_intel, Phase2Config(llm_provider="rule_only"))
    assert bad_dec.veto is True
    with pytest.raises(ValueError):
        build_candidate_discord_payload(cand, bad_dec, bad_intel)


def test_order_plan_respects_30pct_cap_and_skabu_lot() -> None:
    cfg = load_config("config/default.yaml")
    plan = compute_order_plan(latest_close=2800.0, atr_14=60.0, cfg=cfg, account_equity_jpy=500_000.0)
    assert plan["estimated_budget_jpy"] <= 500_000.0 * 0.30 + 1e-6
    assert plan["recommended_shares"] >= 1
    assert plan["stop_loss_price"] < plan["recommended_entry_price"]
    assert plan["trailing_activation_price"] > plan["recommended_entry_price"]
