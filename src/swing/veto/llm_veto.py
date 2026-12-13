from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import asdict, dataclass, field
from typing import Any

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

VALID_VETO_CATEGORIES = (
    "dilution",
    "downgrade",
    "scandal",
    "speculative",
    "earnings_blackout",
    "none",
)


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
        }


def evaluate_rule_based_veto(
    intel: CompanyIntelBundle,
    earnings_cfg: EarningsFilterConfig | None = None,
) -> tuple[bool, str, list[str]]:
    """Deterministic Hard Veto check covering earnings blackout (+-2 business days)
    and unmistakable adverse corporate events in TDnet disclosures / news headlines.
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

    # 2) Keyword matching on TDnet disclosures and recent news titles
    texts: list[tuple[str, str]] = []
    for d in intel.disclosures:
        texts.append(("TDnet", d.title))
    for n in intel.news:
        texts.append(("News", n.title))

    first_category = "none"
    for cat, patterns in HARD_VETO_PATTERNS.items():
        for src, text in texts:
            for pat in patterns:
                if re.search(pat, text):
                    if first_category == "none":
                        first_category = cat
                    matches.append(f"[{cat}/{src}] '{pat}' in {text[:60]}")
                    break

    if matches:
        return True, first_category, matches[:5]
    return False, "none", []


def _build_veto_prompt(candidate: BuyCandidate, intel: CompanyIntelBundle) -> str:
    disc_lines = [
        f"- [{d.published_at}] {d.title}" for d in intel.disclosures
    ] or ["- (直近14日以内のTDnet適時開示なし)"]
    news_lines = [
        f"- [{n.published_at}] ({n.source}) {n.title}" for n in intel.news
    ] or ["- (直近14日以内の関連ニュースなし)"]

    earnings_info = (
        f"{intel.upcoming_earnings_date} (現在から {intel.business_days_to_earnings:+d} 営業日)"
        if intel.upcoming_earnings_date is not None and intel.business_days_to_earnings is not None
        else "予定日情報なし"
    )

    return f"""あなたは日本株スイングトレード（保有期間数日〜数週間）のリスク管理審査官です。
定量AIモデルが抽出した買い候補銘柄に対し、悪材料による「Hard Veto（強制却下）」審査と「材料要約・過熱感チェック」を行ってください。

## 対象銘柄・定量テクニカル指標（{candidate.signal_date} 大引け時点）
- 銘柄: {candidate.name} ({candidate.code}) / 業種: {candidate.sector33}
- 直近終値: {candidate.latest_close:,.1f}円 / 20日平均売買代金: {candidate.avg_turnover_20d_jpy/1e8:.1f}億円
- 5日騰落率: {candidate.ret_5d_pct:+.2f}% / 20日騰落率: {candidate.ret_20d_pct:+.2f}%
- 20日移動平均乖離率: {candidate.sma_dev_20_pct:+.2f}% / RSI(14): {candidate.rsi_14:.1f} / ATR%: {candidate.atr_pct_14:.2f}%
- 決算発表予定日: {earnings_info}

## 直近のTDnet適時開示
{chr(10).join(disc_lines)}

## 直近の関連ニュース
{chr(10).join(news_lines)}

## Hard Veto（強制却下）基準 — 以下のいずれかに明確に該当する場合は必ず veto=true にすること
1. dilution: 増資・第三者割当・新株予約権・MSワラント・大規模売出しなど株式希薄化材料
2. downgrade: 業績下方修正・減配・無配転落・赤字転落・特別損失計上
3. scandal: 不祥事・粉飾/不正会計・行政処分・業務停止・重大訴訟・大規模リコール・重大情報漏洩
4. speculative: 根拠のない仕手化・マネーゲーム・東証の監理/整理/信用規制
5. earnings_blackout: 決算発表が前後2営業日以内に迫っている（決算跨ぎリスク）

## 出力形式
必ず以下のJSONオブジェクトのみを出力してください（マークダウン装飾不要）：
{{
  "veto": true または false,
  "veto_category": "dilution" | "downgrade" | "scandal" | "speculative" | "earnings_blackout" | "none",
  "veto_reason": "veto=trueの場合の簡潔な理由（falseなら空文字）",
  "material_summary": "直近の適時開示やニュースの要点要約（日本語で2〜3文。特段の材料がなければ『直近に大きな適時開示・悪材料はなく、需給・テクニカル主導の推移』等と記載）",
  "overheat_check": {{
    "is_overheated": true または false,
    "comment": "5日/20日騰落率・20日乖離・RSI・直近ニュースを踏まえた過熱感評価（日本語1〜2文）"
  }},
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
            "confidence": {"type": "STRING", "enum": ["high", "medium", "low"]},
        },
        "required": [
            "veto",
            "veto_category",
            "veto_reason",
            "material_summary",
            "overheat_check",
            "confidence",
        ],
    }
    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.1,
            "responseMimeType": "application/json",
            "responseSchema": schema,
        },
    }
    resp = requests.post(url, json=body, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    text = data["candidates"][0]["content"]["parts"][0]["text"]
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
    resp.raise_for_status()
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
    1. Deterministic rule-based check (earnings blackout +-2d & adverse keywords).
    2. Structured JSON LLM review (Gemini or OpenAI) when API key is configured.

    Fail-safe rule: If the deterministic rule triggers Hard Veto, the final decision
    is ALWAYS `veto=True` even if the LLM responds `veto=False`.
    """
    rule_veto, rule_cat, rule_matches = evaluate_rule_based_veto(intel, earnings_cfg)
    provider = (provider_override or os.environ.get("LLM_PROVIDER") or phase2_cfg.llm_provider).strip().lower()

    llm_data: dict[str, Any] = {}
    used_provider = "rule_only"
    prompt = _build_veto_prompt(candidate, intel)

    if provider == "gemini":
        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if api_key:
            try:
                llm_data = _call_gemini_json(
                    prompt,
                    api_key=api_key,
                    model=phase2_cfg.gemini_model,
                    timeout=phase2_cfg.llm_timeout_seconds,
                )
                used_provider = f"gemini:{phase2_cfg.gemini_model}"
            except Exception as exc:
                logger.warning("Gemini API call failed for %s; falling back to rule_only: %s", candidate.code, exc)
        else:
            logger.info("GEMINI_API_KEY not set; using rule_only fallback for %s", candidate.code)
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
                logger.warning("OpenAI API call failed for %s; falling back to rule_only: %s", candidate.code, exc)
        else:
            logger.info("OPENAI_API_KEY not set; using rule_only fallback for %s", candidate.code)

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
        raw_llm_json=llm_data,
    )
