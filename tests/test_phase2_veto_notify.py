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


def test_news_static_noise_filter_and_alias_expansion() -> None:
    from src.swing.veto.news_fetcher import (
        _build_search_aliases,
        _is_relevant_to_company,
        _news_priority_score,
        is_static_noise_news,
    )

    assert is_static_noise_news("リガク・ホールディングス(株)【268A】：企業情報（決算時期・代表者名など） - Yahoo!ファイナンス") is True
    assert is_static_noise_news("ＳＷＣＣ(株)【5805】：株主優待 - Yahoo!ファイナンス") is True
    assert is_static_noise_news("第一工業製薬(株)【4461】：今の株価の理由は？値動きの背景をAIが解説 - Yahoo!ファイナンス") is True
    assert is_static_noise_news("SWCC－大和が目標株価引き下げ 国内電力インフラを中心とした安定成長に期待 - Yahoo!ファイナンス") is False
    assert is_static_noise_news("株式会社みずほ銀行が第一工業製薬株式の変更報告書を提出（保有減少） - ｄメニューニュース") is False

    aliases = _build_search_aliases("268A", "リガク・ホールディングス")
    assert "リガクHD" in aliases
    assert "リガク" in aliases
    assert "SWCC" in _build_search_aliases("5805", "ＳＷＣＣ")
    assert "日東紡" in _build_search_aliases("3110", "日東紡績")

    # Relevance filter must drop unrelated companies and coincidental price numbers like "3110円"
    assert _is_relevant_to_company("リガクHD－野村が目標株価引き下げ", "268A", aliases) is True
    assert _is_relevant_to_company("セレンディップ・ホールディングス＜7318＞株式の変更報告書を提出", "268A", aliases) is False
    assert _is_relevant_to_company("宅配ピザ1枚、福井市が3110円で最高", "3110", _build_search_aliases("3110", "日東紡績")) is False
    assert _is_relevant_to_company("【アナリスト評価】デクセリアルズ、目標株価1,600円に引下げ", "4461", _build_search_aliases("4461", "第一工業製薬")) is False

    assert _news_priority_score("SWCC－大和が目標株価引き下げ") > _news_priority_score("SWCCが新工場を建設")
    assert _news_priority_score("変更報告書を提出（保有減少）") > _news_priority_score("SWCCが新工場を建設")


def test_analyst_downgrade_veto_and_major_holder_reduction_rules() -> None:
    p2_cfg = Phase2Config(llm_provider="rule_only")
    base_cand = _sample_candidate()

    # 1) Same-day target price cut (<= 3 business days) -> Hard Veto
    intel_swcc = CompanyIntelBundle(
        code="5805",
        name="ＳＷＣＣ",
        as_of_date="2026-12-15",
        news=[NewsItem("2026-12-15 01:18", "SWCC－大和が目標株価引き下げ 国内電力インフラを中心とした安定成長に期待")],
    )
    dec_swcc = evaluate_candidate_veto(base_cand, intel_swcc, p2_cfg)
    assert dec_swcc.veto is True
    assert dec_swcc.veto_category == "analyst_downgrade"

    # 1b) Numeric arrow target price cut (TradingView style: 4900円→3400円) -> Hard Veto,
    #     while arrow target price raise (14600円→16000円) -> Pass
    intel_tv_cut = CompanyIntelBundle(
        code="6752",
        name="パナソニックHD",
        as_of_date="2026-12-15",
        news=[NewsItem("2026-12-13 23:00", "＊パナソニックH－JPMが投資判断を「Neutral」継続、目標株価4900円→3400円 - TradingView")],
    )
    dec_tv_cut = evaluate_candidate_veto(base_cand, intel_tv_cut, p2_cfg)
    assert dec_tv_cut.veto is True
    assert dec_tv_cut.veto_category == "analyst_downgrade"

    intel_tv_raise = CompanyIntelBundle(
        code="6532",
        name="ベイカレント",
        as_of_date="2026-12-15",
        news=[NewsItem("2026-12-14 07:50", "＊ベイカレント－GSが投資判断を「買い」継続、目標株価14600円→16000円 - TradingView")],
    )
    dec_tv_raise = evaluate_candidate_veto(base_cand, intel_tv_raise, p2_cfg)
    assert dec_tv_raise.veto is False

    # 2) Older (> 3 business days) target price cut -> Pass with caution flag
    intel_old_cut = CompanyIntelBundle(
        code="6407",
        name="ＣＫＤ",
        as_of_date="2026-12-15",
        news=[NewsItem("2026-12-01 12:00", "【アナリスト評価】ＣＫＤ、目標株価7,210円に引下げ（欧州系大手証券）")],
    )
    dec_old = evaluate_candidate_veto(base_cand, intel_old_cut, p2_cfg)
    assert dec_old.veto is False
    assert any("目標株価引下げ" in c for c in dec_old.caution_flags)

    # 3) Major holder reduction in normal zone -> Pass with caution flag
    intel_hold = CompanyIntelBundle(
        code="4461",
        name="第一工業製薬",
        as_of_date="2026-12-15",
        news=[NewsItem("2026-12-07 05:50", "みずほ銀行とアセットマネジメントOneが第一工業製薬株式の変更報告書を提出（保有減少）")],
    )
    dec_hold_normal = evaluate_candidate_veto(base_cand, intel_hold, p2_cfg)
    assert dec_hold_normal.veto is False
    assert any("保有減少" in c for c in dec_hold_normal.caution_flags)

    # 4) Major holder reduction in overextended/high zone -> Hard Veto
    high_cand = _sample_candidate()
    high_cand.sma_dev_20_pct = 6.5
    high_cand.rsi_14 = 68.0
    dec_hold_high = evaluate_candidate_veto(high_cand, intel_hold, p2_cfg)
    assert dec_hold_high.veto is True
    assert dec_hold_high.veto_category == "major_holder_reduction"


def test_gemini_fallback_model_retry_and_discord_fallback_reason() -> None:
    cand = _sample_candidate()
    intel = CompanyIntelBundle(code=cand.code, name=cand.name, as_of_date=cand.signal_date)
    p2_cfg = Phase2Config(
        llm_provider="gemini",
        gemini_model="gemini-primary-404",
        gemini_fallback_models=["gemini-fallback-ok"],
    )
    ok_resp = {
        "veto": False,
        "veto_category": "none",
        "veto_reason": "",
        "material_summary": "特段の悪材料なし",
        "overheat_check": {"is_overheated": False, "comment": "落ち着いている"},
        "caution_flags": ["出来高減少に留意"],
        "confidence": "high",
    }

    def side_effect(prompt: str, api_key: str, model: str, timeout: int):
        if model == "gemini-primary-404":
            raise RuntimeError("HTTP 404 Not Found: model retired")
        return ok_resp

    with patch.dict("os.environ", {"GEMINI_API_KEY": "dummy-key"}):
        with patch("src.swing.veto.llm_veto._call_gemini_json", side_effect=side_effect):
            dec = evaluate_candidate_veto(cand, intel, p2_cfg)

    assert dec.veto is False
    assert dec.provider_used == "gemini:gemini-fallback-ok"
    assert dec.fallback_reason == ""
    assert "出来高減少に留意" in dec.caution_flags

    # All Gemini models fail -> rule_only with explicit fallback_reason in Discord embed
    with patch.dict("os.environ", {"GEMINI_API_KEY": "dummy-key"}):
        with patch("src.swing.veto.llm_veto._call_gemini_json", side_effect=RuntimeError("HTTP 404 Not Found")):
            dec_fail = evaluate_candidate_veto(cand, intel, p2_cfg)

    assert dec_fail.provider_used == "rule_only"
    assert "404" in dec_fail.fallback_reason
    payload = build_candidate_discord_payload(cand, dec_fail, intel)
    assert "フォールバック理由" in payload["embeds"][0]["description"]
    assert "404" in payload["embeds"][0]["description"]


def test_analyst_downgrade_boundary_3bd_veto_4bd_pass_and_stale_llm_guardrail() -> None:
    """Step 3 regression test:
    - Analyst downgrade at 3 business days -> VETO (rule & LLM)
    - Analyst downgrade at 4 business days -> PASS (caution only)
    - Stale analyst downgrade (5bd / 8bd) -> PASS even if LLM miscounts and outputs veto=True!
    - Structural adverse event (dilution/downgrade) at 8bd (<=12bd) -> VETO, at 15bd (>12bd) -> PASS
    """
    from src.swing.veto.llm_veto import _build_veto_prompt, _business_days_since

    as_of = "2026-12-29"
    # Verify exact TSE business-day counts relative to 2026-12-29 (Tue)
    assert _business_days_since("2026-12-24", as_of) == 3  # Thu -> Fri(1), Mon(2), Tue(3)
    assert _business_days_since("2026-12-23", as_of) == 4  # Wed -> Thu(1), Fri(2), Mon(3), Tue(4)
    assert _business_days_since("2026-12-22", as_of) == 5  # SCREEN case
    assert _business_days_since("2026-12-17", as_of) == 8  # Fujikura case

    p2_rule = Phase2Config(
        llm_provider="rule_only",
        analyst_downgrade_lookback_business_days=3,
        structural_veto_lookback_business_days=12,
    )
    cand = _sample_candidate()
    cand.signal_date = as_of

    # 1) Exact boundary: 3 business days ago (2026-12-24) -> Hard Veto
    intel_3bd = CompanyIntelBundle(
        code="7735",
        name="ＳＣＲＥＥＮ",
        as_of_date=as_of,
        news=[NewsItem("2026-12-24 09:00", "SCREEN－みずほが目標株価引き下げ")],
    )
    dec_3bd = evaluate_candidate_veto(cand, intel_3bd, p2_rule)
    assert dec_3bd.veto is True
    assert dec_3bd.veto_category == "analyst_downgrade"

    # 2) Exact boundary: 4 business days ago (2026-12-23) -> Pass with caution flag only
    intel_4bd = CompanyIntelBundle(
        code="7735",
        name="ＳＣＲＥＥＮ",
        as_of_date=as_of,
        news=[NewsItem("2026-12-23 09:00", "SCREEN－みずほが目標株価引き下げ")],
    )
    dec_4bd = evaluate_candidate_veto(cand, intel_4bd, p2_rule)
    assert dec_4bd.veto is False
    assert any("4営業日前" in c for c in dec_4bd.caution_flags)

    # 3) Stale 5bd (2026-12-22) & 8bd (2026-12-17) downgrades with hallucinating LLM -> post-LLM guardrail MUST pass!
    intel_5bd = CompanyIntelBundle(
        code="7735",
        name="ＳＣＲＥＥＮ",
        as_of_date=as_of,
        news=[NewsItem("2026-12-22 10:00", "SCREEN－みずほ証券が目標株価引き下げ")],
    )
    prompt_5bd = _build_veto_prompt(cand, intel_5bd, p2_rule)
    assert "5営業日前" in prompt_5bd

    p2_gemini = Phase2Config(
        llm_provider="gemini",
        gemini_model="gemini-3.5-flash-lite",
        analyst_downgrade_lookback_business_days=3,
        structural_veto_lookback_business_days=12,
    )
    hallucinated_llm_veto = {
        "veto": True,
        "veto_category": "analyst_downgrade",
        "veto_reason": "直近3営業日以内の2026年12月22日にみずほ証券による目標株価引き下げ",
        "material_summary": "目標株価引き下げ報道あり",
        "overheat_check": {"is_overheated": False, "comment": "通常"},
        "caution_flags": [],
        "confidence": "high",
    }
    with patch.dict("os.environ", {"GEMINI_API_KEY": "dummy-key"}):
        with patch("src.swing.veto.llm_veto._call_gemini_json", return_value=hallucinated_llm_veto):
            dec_5bd_llm = evaluate_candidate_veto(cand, intel_5bd, p2_gemini)
    assert dec_5bd_llm.veto is False
    assert dec_5bd_llm.veto_category == "none"
    assert any("期限超過" in c or "5営業日前" in c for c in dec_5bd_llm.caution_flags)

    # 4) Structural adverse material (dilution / 下方修正): 8bd (<=12bd) -> VETO; 15bd (>12bd) -> PASS
    intel_struct_8bd = CompanyIntelBundle(
        code="9999",
        name="テスト社",
        as_of_date=as_of,
        disclosures=[DisclosureItem("2026-12-17 15:00", "通期業績予想の下方修正に関するお知らせ")],
    )
    dec_struct_8bd = evaluate_candidate_veto(cand, intel_struct_8bd, p2_rule)
    assert dec_struct_8bd.veto is True
    assert dec_struct_8bd.veto_category == "downgrade"

    intel_struct_15bd = CompanyIntelBundle(
        code="9999",
        name="テスト社",
        as_of_date=as_of,
        disclosures=[DisclosureItem("2026-12-08 15:00", "通期業績予想の下方修正に関するお知らせ")],
    )
    dec_struct_15bd = evaluate_candidate_veto(cand, intel_struct_15bd, p2_rule)
    assert dec_struct_15bd.veto is False


