from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import requests

from src.swing.config import EarningsFilterConfig, Phase2Config
from src.swing.pipeline.daily_candidates import BuyCandidate
from src.swing.veto.news_fetcher import CompanyIntelBundle

logger = logging.getLogger(__name__)


# Deterministic safety-net regex patterns for Hard Veto categories
HARD_VETO_PATTERNS: dict[str, list[str]] = {
    "dilution": [
        r"新株予約権",
        r"第三者割当",
        r"公募増資",
        r"MSワラント",
        r"行使価額修正条項付",
        r"転換社債型新株予約権付社債",
        r"希薄化",
        r"株式の売出し",
    ],
    "downgrade": [
        r"下方修正",
        r"減配",
        r"無配",
        r"赤字転落",
        r"最終赤字",
        r"債務超過",
        r"継続企業の前提に関する注記",
        r"継続企業の前提に関する重要事象",
        r"特別損失の計上",
        r"減損損失",
    ],
    "scandal": [
        r"行政処分",
        r"業務停止命令",
        r"業務改善命令",
        r"不正会計",
        r"不適切会計",
        r"粉飾",
        r"課徴金納付命令",
        r"不祥事",
        r"提訴",
        r"訴訟の提起",
        r"ランサムウェア",
        r"個人情報漏洩",
        r"不正アクセス",
        r"大規模リコール",
        r"品質不正",
    ],
    "speculative": [
        r"監理銘柄",
        r"整理銘柄",
        r"特設注意市場銘柄",
        r"日々公表銘柄",
        r"増担保規制",
        r"信用取引に関する臨時措置",
        r"仕手化",
        r"マネーゲーム",
    ],
}

ANALYST_DOWNGRADE_PATTERNS: tuple[str, ...] = (
    r"目標株価.{0,20}(引き?下げ|下方修正|減額)",
    r"(レーティング|投資判断|格付け?).{0,20}(引き?下げ|格下げ|弱気|売り|アンダーパフォーム|アンダーウェイト)",
    r"(目標株価|レーティング|投資判断).{0,10}(下げ|引き?下げ|格下げ)",
)

_TARGET_PRICE_ARROW_RE = re.compile(
    r"目標株価[^\d]{0,12}([\d,]+(?:\.\d+)?)\s*円?\s*[→⇒]\s*([\d,]+(?:\.\d+)?)\s*円?"
)


def _is_analyst_downgrade_headline(title: str) -> bool:
    if any(re.search(pat, title) for pat in ANALYST_DOWNGRADE_PATTERNS):
        return True
    m = _TARGET_PRICE_ARROW_RE.search(title)
    if m:
        try:
            old_tp = float(m.group(1).replace(",", ""))
            new_tp = float(m.group(2).replace(",", ""))
            return new_tp < old_tp
        except ValueError:
            return False
    return False


MAJOR_HOLDER_REDUCTION_PATTERNS: tuple[str, ...] = (
    r"(変更報告書|大量保有).{0,30}(保有減少|減少|売却)",
    r"(保有割合|保有比率).{0,12}(減少|低下)",
    r"[（\(]保有減少[）\)]",
)

VALID_VETO_CATEGORIES = (
    "dilution",
    "downgrade",
    "scandal",
    "speculative",
    "earnings_blackout",
    "analyst_downgrade",
    "major_holder_reduction",
    "none",
)


from datetime import timedelta
from src.swing.market_calendar import is_tse_trading_day


def _business_days_since(published_at: str, as_of_date: str) -> int | None:
    """Return TSE business days elapsed from `published_at` to `as_of_date`
    (excluding weekends, Japanese public holidays, and TSE year-end closures).
    """
    try:
        pub_dt = pd.to_datetime(str(published_at)[:10], errors="coerce")
        ref_dt = pd.to_datetime(str(as_of_date)[:10], errors="coerce")
        if pd.isna(pub_dt) or pd.isna(ref_dt):
            return None
        d0 = pub_dt.date()
        d1 = ref_dt.date()
        if d0 == d1:
            return 0
        if d0 < d1:
            cnt = 0
            cur = d0 + timedelta(days=1)
            while cur <= d1:
                if is_tse_trading_day(cur)[0]:
                    cnt += 1
                cur += timedelta(days=1)
            return cnt
        # Future-dated article relative to as_of_date
        cnt = 0
        cur = d1 + timedelta(days=1)
        while cur <= d0:
            if is_tse_trading_day(cur)[0]:
                cnt += 1
            cur += timedelta(days=1)
        return -cnt
    except Exception:
        return None


_ANALYST_CONTEXT_KEYWORDS: tuple[str, ...] = (
    "目標株価",
    "レーティング",
    "投資判断",
    "格下げ",
    "格付け",
    "アナリスト",
    "証券",
    "UBS",
    "みずほ",
    "大和",
    "野村",
    "モルガン",
    "ゴールドマン",
    "JPモルガン",
    "シティ",
    "BofA",
    "target price",
    "downgrade",
    "rating",
)


def _has_recent_analyst_downgrade_evidence(
    intel: CompanyIntelBundle,
    max_bdays: int,
) -> bool:
    """Return True only if at least one news/disclosure item within `0..max_bdays`
    business days (or undated) matches an analyst rating / target-price context.
    Prevents LLM date-counting errors from issuing stale analyst_downgrade VETOs.
    """
    items: list[tuple[str, str]] = [
        (n.published_at, n.title) for n in intel.news
    ] + [(d.published_at, d.title) for d in intel.disclosures]
    for pub, title in items:
        bdays = _business_days_since(pub, intel.as_of_date)
        if bdays is not None and not (0 <= bdays <= max_bdays):
            continue
        t_low = title.lower()
        if _is_analyst_downgrade_headline(title) or any(k.lower() in t_low for k in _ANALYST_CONTEXT_KEYWORDS):
            return True
    return False


def _has_recent_structural_evidence(
    intel: CompanyIntelBundle,
    max_bdays: int,
) -> bool:
    """Return True if at least one disclosure/news item exists within `0..max_bdays`
    business days (or undated). Returns False only when dated items exist and ALL
    of them are strictly older than `max_bdays`.
    """
    items: list[str] = [d.published_at for d in intel.disclosures] + [n.published_at for n in intel.news]
    if not items:
        return True
    for pub in items:
        bdays = _business_days_since(pub, intel.as_of_date)
        if bdays is None or (0 <= bdays <= max_bdays):
            return True
    return False


def _mask_secrets(msg: str) -> str:
    return re.sub(r"(key=)[^&\s\"']+", r"\1***", str(msg))


@dataclass
class VetoDecision:
    code: str
    name: str
    signal_date: str
    veto: bool
    veto_category: str
    veto_reason: str
    material_summary: str
    is_overheated: bool
    overheat_comment: str
    confidence: str
    rule_veto_triggered: bool = False
    rule_veto_matches: list[str] = field(default_factory=list)
    provider_used: str = "rule_only"
    fallback_reason: str = ""
    caution_flags: list[str] = field(default_factory=list)
    raw_llm_json: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "name": self.name,
            "signal_date": self.signal_date,
            "veto": self.veto,
            "veto_category": self.veto_category,
            "veto_reason": self.veto_reason,
            "material_summary": self.material_summary,
            "overheat_check": {
                "is_overheated": self.is_overheated,
                "comment": self.overheat_comment,
            },
            "confidence": self.confidence,
            "rule_veto_triggered": self.rule_veto_triggered,
            "rule_veto_matches": list(self.rule_veto_matches),
            "provider_used": self.provider_used,
            "fallback_reason": self.fallback_reason,
            "caution_flags": list(self.caution_flags),
        }


def evaluate_rule_based_veto(
    intel: CompanyIntelBundle,
    earnings_cfg: EarningsFilterConfig | None = None,
    *,
    analyst_downgrade_lookback_bdays: int = 3,
    structural_veto_lookback_bdays: int = 12,
) -> tuple[bool, str, list[str]]:
    """Deterministic Hard Veto check with separated freshness windows:
    1. Earnings blackout (+-2 business days)
    2. Structural adverse corporate events (`dilution`, `downgrade`, `scandal`, `speculative`)
       within `structural_veto_lookback_bdays` (default 12 business days)
    3. Brokerage target-price cuts or rating downgrades (`analyst_downgrade`)
       strictly within `analyst_downgrade_lookback_bdays` (default 3 business days)
    """
    before = earnings_cfg.exclude_days_before if earnings_cfg else 2
    after = earnings_cfg.exclude_days_after if earnings_cfg else 2
    matches: list[str] = []

    # 1) Earnings announcement blackout (+-2 business days)
    if intel.business_days_to_earnings is not None:
        dist = intel.business_days_to_earnings
        if -after <= dist <= before:
            matches.append(
                f"決算発表予定日({intel.upcoming_earnings_date})が前後2営業日以内 (dist={dist:+d}営業日)"
            )
            return True, "earnings_blackout", matches

    # 2) Structural adverse events on TDnet disclosures and recent news titles (<= structural_veto_lookback_bdays)
    texts: list[tuple[str, str, str]] = []
    for d in intel.disclosures:
        texts.append(("TDnet", d.published_at, d.title))
    for n in intel.news:
        texts.append(("News", n.published_at, n.title))

    first_category = "none"
    for cat, patterns in HARD_VETO_PATTERNS.items():
        for src, pub, text in texts:
            bdays = _business_days_since(pub, intel.as_of_date)
            if bdays is not None and not (0 <= bdays <= structural_veto_lookback_bdays):
                continue
            for pat in patterns:
                if re.search(pat, text):
                    if first_category == "none":
                        first_category = cat
                    day_txt = f"{bdays}営業日前" if bdays is not None else "直近"
                    matches.append(f"[{cat}/{src} ({day_txt})] '{pat}' in {text[:60]}")
                    break

    # 3) Recent (<=3 business days) brokerage target-price cut or rating downgrade
    for n in intel.news:
        if _is_analyst_downgrade_headline(n.title):
            bdays = _business_days_since(n.published_at, intel.as_of_date)
            if bdays is None or (0 <= bdays <= analyst_downgrade_lookback_bdays):
                if first_category == "none":
                    first_category = "analyst_downgrade"
                day_txt = f"{bdays}営業日前" if bdays is not None else "直近"
                matches.append(
                    f"[analyst_downgrade/News ({day_txt})] {n.title[:70]}"
                )

    if matches:
        return True, first_category, matches[:5]
    return False, "none", []


def evaluate_rule_cautions(
    intel: CompanyIntelBundle,
    candidate: BuyCandidate | None = None,
    phase2_cfg: Phase2Config | None = None,
) -> tuple[bool, str, list[str], list[str]]:
    """Detect non-fatal caution events (older analyst downgrades, major institutional
    holder reductions) and escalate major holder reduction to Hard Veto when combined
    with an overextended/high-price technical zone.
    """
    downgrade_bdays = phase2_cfg.analyst_downgrade_lookback_business_days if phase2_cfg else 3
    high_sma = phase2_cfg.major_holder_reduce_high_sma_dev_pct if phase2_cfg else 5.0
    high_rsi = phase2_cfg.major_holder_reduce_high_rsi if phase2_cfg else 65.0

    cautions: list[str] = []
    veto_matches: list[str] = []
    escalated_veto = False
    escalated_cat = "none"

    is_high_zone = False
    if candidate is not None:
        is_high_zone = (candidate.sma_dev_20_pct >= high_sma) or (candidate.rsi_14 >= high_rsi)

    all_items: list[tuple[str, str, str]] = [
        ("TDnet", d.published_at, d.title) for d in intel.disclosures
    ] + [("News", n.published_at, n.title) for n in intel.news]

    for src, pub, title in all_items:
        # Older (>3 business days) analyst target-price cut / downgrade -> caution flag only
        if src == "News" and _is_analyst_downgrade_headline(title):
            bdays = _business_days_since(pub, intel.as_of_date)
            if bdays is not None and bdays > downgrade_bdays:
                cautions.append(f"参考警戒: アナリスト目標株価引下げ/格下げ({bdays}営業日前・Veto対象外): {title[:65]}")

        # Large institutional shareholder reduction (大量保有変更報告書・保有減少)
        if any(re.search(pat, title) for pat in MAJOR_HOLDER_REDUCTION_PATTERNS):
            cautions.append(f"大口機関投資家の保有減少（変更報告書）: {title[:65]}")
            if is_high_zone and candidate is not None:
                escalated_veto = True
                escalated_cat = "major_holder_reduction"
                veto_matches.append(
                    f"[major_holder_reduction/{src}] 保有減少×高値圏(20日乖離 {candidate.sma_dev_20_pct:+.1f}%, RSI {candidate.rsi_14:.1f}): {title[:65]}"
                )

    return escalated_veto, escalated_cat, veto_matches[:3], cautions[:5]


def _format_age_tag(published_at: str, as_of_date: str) -> str:
    bdays = _business_days_since(published_at, as_of_date)
    if bdays is None:
        return f"{published_at} / 経過営業日不明"
    return f"{published_at} / {bdays}営業日前"


def _build_veto_prompt(
    candidate: BuyCandidate,
    intel: CompanyIntelBundle,
    phase2_cfg: Phase2Config | None = None,
) -> str:
    downgrade_bdays = phase2_cfg.analyst_downgrade_lookback_business_days if phase2_cfg else 3
    structural_bdays = phase2_cfg.structural_veto_lookback_business_days if phase2_cfg else 12
    high_sma = phase2_cfg.major_holder_reduce_high_sma_dev_pct if phase2_cfg else 5.0
    high_rsi = phase2_cfg.major_holder_reduce_high_rsi if phase2_cfg else 65.0

    disc_lines = [
        f"- [{_format_age_tag(d.published_at, intel.as_of_date)}] {d.title}" for d in intel.disclosures
    ] or ["- (直近14日以内のTDnet適時開示なし)"]
    news_lines = [
        f"- [{_format_age_tag(n.published_at, intel.as_of_date)}] ({n.source}) {n.title}" for n in intel.news
    ] or ["- (直近14日以内の関連ニュースなし)"]

    earnings_info = (
        f"{intel.upcoming_earnings_date} (現在から {intel.business_days_to_earnings:+d} 営業日)"
        if intel.upcoming_earnings_date is not None and intel.business_days_to_earnings is not None
        else "予定日情報なし"
    )

    return f"""あなたは日本株スイングトレード（保有期間数日〜数週間）のリスク管理審査官です。
定量AIモデルが抽出した買い候補銘柄に対し、悪材料による「Hard Veto（強制却下）」審査と「材料要約・過熱感・需給警戒チェック」を行ってください。

## 対象銘柄・定量テクニカル指標（{candidate.signal_date} 大引け時点）
- 銘柄: {candidate.name} ({candidate.code}) / 業種: {candidate.sector33}
- 直近終値: {candidate.latest_close:,.1f}円 / 20日平均売買代金: {candidate.avg_turnover_20d_jpy/1e8:.1f}億円
- 5日騰落率: {candidate.ret_5d_pct:+.2f}% / 20日騰落率: {candidate.ret_20d_pct:+.2f}%
- 20日移動平均乖離率: {candidate.sma_dev_20_pct:+.2f}% / RSI(14): {candidate.rsi_14:.1f} / ATR%: {candidate.atr_pct_14:.2f}%
- 決算発表予定日: {earnings_info}

## 直近のTDnet適時開示（※各行の「X営業日前」はシステム計算済みの正確な東証営業日数です）
{chr(10).join(disc_lines)}

## 直近の関連ニュース（※各行の「X営業日前」はシステム計算済みの正確な東証営業日数です）
{chr(10).join(news_lines)}

## Hard Veto（強制却下）基準 — 以下の鮮度基準を厳格に守ること
### A. 構造的悪材料（直近 0〜{structural_bdays}営業日前 の開示・ニュースのみ Veto対象）
1. dilution: 増資・第三者割当・新株予約権・MSワラント・大規模売出しなど株式希薄化材料
2. downgrade: 業績下方修正・減配・無配転落・赤字転落・特別損失計上
3. scandal: 不祥事・粉飾/不正会計・行政処分・業務停止・重大訴訟・大規模リコール・重大情報漏洩・不正アクセス
4. speculative: 根拠のない仕手化・マネーゲーム・東証の監理/整理/信用規制
5. earnings_blackout: 決算発表が前後2営業日以内に迫っている（決算跨ぎリスク）

### B. 短期需給・アナリスト材料（直近 0〜{downgrade_bdays}営業日前 のみ Veto対象）
6. analyst_downgrade: **0〜{downgrade_bdays}営業日前（最大{downgrade_bdays}営業日前まで）** の証券会社・アナリストによる目標株価引き下げ、またはレーティング格下げのみ veto=true にすること。
   **【厳守】{downgrade_bdays + 1}営業日以上前（例: 4営業日前・5営業日前・8営業日前）の格下げ・目標株価引き下げは、すでに織り込み済みのため絶対に veto=true にしないこと（veto=false とし caution_flags のみに参考警戒として記載する）。**
7. major_holder_reduction: 大口機関投資家・主要株主による大量保有変更報告書（保有減少）が直近にあり、かつ株価が高値圏（20日線乖離 >= +{high_sma:.1f}% または RSI >= {high_rsi:.0f}）と重なっている場合は見送り（veto=true）

## 警戒事項（caution_flags）基準 — veto=false であっても以下に該当すれば必ず配列に明記すること
- {downgrade_bdays + 1}営業日以上前の目標株価引き下げ・レーティング格下げがある場合（Vetoせず参考警戒として記載）
- 大口機関投資家の保有減少（変更報告書）がある場合（高値圏でない場合も含む）
- 短期的な需給悪化・業績懸念・セクター逆風など注意すべきニュースがある場合

## 出力形式
必ず以下のJSONオブジェクトのみを出力してください（マークダウン装飾不要）：
{{
  "veto": true または false,
  "veto_category": "dilution" | "downgrade" | "scandal" | "speculative" | "earnings_blackout" | "analyst_downgrade" | "major_holder_reduction" | "none",
  "veto_reason": "veto=trueの場合の簡潔な理由（falseなら空文字）",
  "material_summary": "直近の適時開示やニュースの要点要約（日本語で2〜3文。特段の材料がなければ『直近に大きな適時開示・悪材料はなく、需給・テクニカル主導の推移』等と記載）",
  "overheat_check": {{
    "is_overheated": true または false,
    "comment": "5日/20日騰落率・20日乖離・RSI・直近ニュースを踏まえた過熱感評価（日本語1〜2文）"
  }},
  "caution_flags": ["警戒事項があれば簡潔に列挙（なければ空配列）"],
  "confidence": "high" | "medium" | "low"
}}
"""


def _extract_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"No JSON object found in LLM response: {text[:200]}")
    return json.loads(cleaned[start : end + 1])


def _extract_http_error_detail(resp: requests.Response) -> str:
    detail = ""
    try:
        j = resp.json()
        if isinstance(j, dict) and isinstance(j.get("error"), dict):
            detail = str(j["error"].get("message", "")).strip()
    except Exception:
        detail = resp.text[:200].strip()
    base = f"HTTP {resp.status_code} {resp.reason}"
    return _mask_secrets(f"{base}: {detail[:180]}" if detail else base)


def _call_gemini_json(prompt: str, api_key: str, model: str, timeout: int) -> dict[str, Any]:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    schema = {
        "type": "OBJECT",
        "properties": {
            "veto": {"type": "BOOLEAN"},
            "veto_category": {
                "type": "STRING",
                "enum": list(VALID_VETO_CATEGORIES),
            },
            "veto_reason": {"type": "STRING"},
            "material_summary": {"type": "STRING"},
            "overheat_check": {
                "type": "OBJECT",
                "properties": {
                    "is_overheated": {"type": "BOOLEAN"},
                    "comment": {"type": "STRING"},
                },
                "required": ["is_overheated", "comment"],
            },
            "caution_flags": {
                "type": "ARRAY",
                "items": {"type": "STRING"},
            },
            "confidence": {"type": "STRING", "enum": ["high", "medium", "low"]},
        },
        "required": [
            "veto",
            "veto_category",
            "veto_reason",
            "material_summary",
            "overheat_check",
            "caution_flags",
            "confidence",
        ],
    }

    # Newer Gemini 3.6+/4 models omit sampling params like `temperature`;
    # try without `temperature` first for maximum cross-generation compatibility.
    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "responseMimeType": "application/json",
            "responseSchema": schema,
        },
    }
    resp = requests.post(url, json=body, timeout=timeout)
    if not resp.ok:
        raise RuntimeError(_extract_http_error_detail(resp))
    data = resp.json()
    parts = data["candidates"][0]["content"]["parts"]
    text = ""
    for part in reversed(parts):
        if isinstance(part, dict) and part.get("text"):
            text = str(part["text"])
            break
    if not text:
        raise ValueError("Empty text in Gemini API response")
    return _extract_json_object(text)


def _call_openai_json(prompt: str, api_key: str, model: str, timeout: int) -> dict[str, Any]:
    url = "https://api.openai.com/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    body = {
        "model": model,
        "temperature": 0.1,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": "You are a strict Japanese equity risk-management reviewer. Respond only with valid JSON."},
            {"role": "user", "content": prompt},
        ],
    }
    resp = requests.post(url, headers=headers, json=body, timeout=timeout)
    if not resp.ok:
        raise RuntimeError(_extract_http_error_detail(resp))
    data = resp.json()
    text = data["choices"][0]["message"]["content"]
    return _extract_json_object(text)


def _default_rule_summary(candidate: BuyCandidate, intel: CompanyIntelBundle) -> tuple[str, bool, str]:
    if intel.disclosures:
        top_t = " / ".join(d.title for d in intel.disclosures[:2])
        summary = f"直近TDnet開示: {top_t}"
    elif intel.news:
        top_n = " / ".join(n.title for n in intel.news[:2])
        summary = f"直近関連ニュース: {top_n}"
    else:
        summary = "直近14日以内に特段の適時開示・大きなニュースは見当たらず、定量スコアおよびテクニカル主導の候補です。"

    is_overheated = (candidate.ret_5d_pct >= 12.0) or (candidate.sma_dev_20_pct >= 8.0) or (candidate.rsi_14 >= 72.0)
    if is_overheated:
        oh_comment = (
            f"短期過熱感に注意（5日騰落率 {candidate.ret_5d_pct:+.1f}%、20日乖離 {candidate.sma_dev_20_pct:+.1f}%、RSI {candidate.rsi_14:.1f}）。"
        )
    else:
        oh_comment = (
            f"過度な急騰過熱は見られず落ち着いた水準（5日騰落率 {candidate.ret_5d_pct:+.1f}%、20日乖離 {candidate.sma_dev_20_pct:+.1f}%、RSI {candidate.rsi_14:.1f}）。"
        )
    return summary, is_overheated, oh_comment


def evaluate_candidate_veto(
    candidate: BuyCandidate,
    intel: CompanyIntelBundle,
    phase2_cfg: Phase2Config,
    earnings_cfg: EarningsFilterConfig | None = None,
    *,
    provider_override: str | None = None,
) -> VetoDecision:
    """Run two-stage Hard Veto screening:
    1. Deterministic rule-based check (earnings blackout +-2d, adverse keywords,
       <=3bd analyst target-price cuts/downgrades, and major holder reductions).
    2. Structured JSON LLM review (Gemini with fallback models, or OpenAI) when API key is configured.

    Fail-safe rule: If the deterministic rule triggers Hard Veto, the final decision
    is ALWAYS `veto=True` even if the LLM responds `veto=False`.
    Whenever LLM review falls back to `rule_only`, `fallback_reason` records the exact cause.
    """
    rule_veto, rule_cat, rule_matches = evaluate_rule_based_veto(
        intel,
        earnings_cfg,
        analyst_downgrade_lookback_bdays=phase2_cfg.analyst_downgrade_lookback_business_days,
        structural_veto_lookback_bdays=phase2_cfg.structural_veto_lookback_business_days,
    )
    caution_veto, caution_cat, caution_veto_matches, rule_cautions = evaluate_rule_cautions(
        intel,
        candidate=candidate,
        phase2_cfg=phase2_cfg,
    )
    if caution_veto:
        if not rule_veto:
            rule_veto = True
            rule_cat = caution_cat
        rule_matches = (rule_matches + caution_veto_matches)[:5]

    provider = (provider_override or os.environ.get("LLM_PROVIDER") or phase2_cfg.llm_provider).strip().lower()

    llm_data: dict[str, Any] = {}
    used_provider = "rule_only"
    fallback_reason = ""
    prompt = _build_veto_prompt(candidate, intel, phase2_cfg)

    if provider == "gemini":
        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if api_key:
            model_candidates: list[str] = []
            for m in [phase2_cfg.gemini_model, *(phase2_cfg.gemini_fallback_models or [])]:
                m_clean = str(m).strip()
                if m_clean and m_clean not in model_candidates:
                    model_candidates.append(m_clean)
            errors: list[str] = []
            for m_name in model_candidates:
                try:
                    llm_data = _call_gemini_json(
                        prompt,
                        api_key=api_key,
                        model=m_name,
                        timeout=phase2_cfg.llm_timeout_seconds,
                    )
                    used_provider = f"gemini:{m_name}"
                    break
                except Exception as exc:
                    err_txt = _mask_secrets(str(exc))
                    errors.append(f"{m_name}: {err_txt}")
                    logger.warning("Gemini API call failed (%s) for %s: %s", m_name, candidate.code, err_txt)
            if not llm_data:
                fallback_reason = f"Gemini API呼び出し失敗 ({' / '.join(errors[:2])})"
                logger.warning("All Gemini models failed for %s; falling back to rule_only: %s", candidate.code, fallback_reason)
        else:
            fallback_reason = "GEMINI_API_KEY未設定"
            logger.warning("GEMINI_API_KEY not set; using rule_only fallback for %s", candidate.code)
    elif provider == "openai":
        api_key = os.environ.get("OPENAI_API_KEY", "").strip()
        if api_key:
            try:
                llm_data = _call_openai_json(
                    prompt,
                    api_key=api_key,
                    model=phase2_cfg.openai_model,
                    timeout=phase2_cfg.llm_timeout_seconds,
                )
                used_provider = f"openai:{phase2_cfg.openai_model}"
            except Exception as exc:
                err_txt = _mask_secrets(str(exc))
                fallback_reason = f"OpenAI API呼び出し失敗 ({phase2_cfg.openai_model}: {err_txt})"
                logger.warning("OpenAI API call failed for %s; falling back to rule_only: %s", candidate.code, err_txt)
        else:
            fallback_reason = "OPENAI_API_KEY未設定"
            logger.warning("OPENAI_API_KEY not set; using rule_only fallback for %s", candidate.code)
    else:
        fallback_reason = f"設定によりrule_only指定 (provider={provider})"

    fallback_summary, fallback_oh, fallback_oh_comment = _default_rule_summary(candidate, intel)

    llm_veto = bool(llm_data.get("veto", False)) if llm_data else False
    llm_cat = str(llm_data.get("veto_category", "none")) if llm_data else "none"
    if llm_cat not in VALID_VETO_CATEGORIES:
        llm_cat = "none"
    llm_reason = str(llm_data.get("veto_reason", "")).strip() if llm_data else ""
    material_summary = str(llm_data.get("material_summary", "")).strip() or fallback_summary
    oh_obj = llm_data.get("overheat_check", {}) if isinstance(llm_data.get("overheat_check"), dict) else {}
    is_overheated = bool(oh_obj.get("is_overheated", fallback_oh))
    overheat_comment = str(oh_obj.get("comment", "")).strip() or fallback_oh_comment
    confidence = str(llm_data.get("confidence", "medium" if llm_data else "low"))
    if confidence not in ("high", "medium", "low"):
        confidence = "medium"

    raw_llm_cautions = llm_data.get("caution_flags", []) if isinstance(llm_data.get("caution_flags"), list) else []
    merged_cautions: list[str] = []
    for c in [*rule_cautions, *(str(x).strip() for x in raw_llm_cautions)]:
        if c and c not in merged_cautions:
            merged_cautions.append(c)

    # Deterministic post-LLM freshness guardrail: prevent LLM date-counting errors from
    # triggering stale analyst_downgrade (>3bd) or stale structural (>12bd) VETOs.
    if not rule_veto and llm_veto:
        if llm_cat == "analyst_downgrade" and not _has_recent_analyst_downgrade_evidence(
            intel, phase2_cfg.analyst_downgrade_lookback_business_days
        ):
            logger.info(
                "Downgrading stale LLM analyst_downgrade VETO for %s (%s) to caution_only "
                "(no qualifying item within <=%d business days): %s",
                candidate.name,
                candidate.code,
                phase2_cfg.analyst_downgrade_lookback_business_days,
                llm_reason,
            )
            llm_veto = False
            note = f"参考警戒(格下げ期限超過によりVeto対象外): {llm_reason[:80]}" if llm_reason else "参考警戒(格下げ期限超過によりVeto対象外)"
            if note not in merged_cautions:
                merged_cautions.append(note)
        elif llm_cat in ("dilution", "downgrade", "scandal", "speculative") and not _has_recent_structural_evidence(
            intel, phase2_cfg.structural_veto_lookback_business_days
        ):
            logger.info(
                "Downgrading stale LLM %s VETO for %s (%s) to caution_only (all items >%d business days).",
                llm_cat,
                candidate.name,
                candidate.code,
                phase2_cfg.structural_veto_lookback_business_days,
            )
            llm_veto = False
            note = f"参考警戒(悪材料期限超過によりVeto対象外): {llm_reason[:80]}" if llm_reason else "参考警戒(悪材料期限超過によりVeto対象外)"
            if note not in merged_cautions:
                merged_cautions.append(note)

    # Conservative fail-safe union: rule Hard Veto overrides LLM pass
    final_veto = rule_veto or llm_veto
    if rule_veto:
        final_cat = rule_cat
        final_reason = f"[Rule Hard Veto] {'; '.join(rule_matches)}"
        if llm_veto and llm_reason:
            final_reason += f" | [LLM] {llm_reason}"
    elif llm_veto:
        final_cat = llm_cat if llm_cat != "none" else "scandal"
        final_reason = f"[LLM Hard Veto] {llm_reason or 'LLM flagged material adverse risk'}"
    else:
        final_cat = "none"
        final_reason = ""

    return VetoDecision(
        code=candidate.code,
        name=candidate.name,
        signal_date=candidate.signal_date,
        veto=final_veto,
        veto_category=final_cat,
        veto_reason=final_reason,
        material_summary=material_summary,
        is_overheated=is_overheated,
        overheat_comment=overheat_comment,
        confidence=confidence,
        rule_veto_triggered=rule_veto,
        rule_veto_matches=rule_matches,
        provider_used=used_provider,
        fallback_reason=fallback_reason,
        caution_flags=merged_cautions,
        raw_llm_json=llm_data,
    )
