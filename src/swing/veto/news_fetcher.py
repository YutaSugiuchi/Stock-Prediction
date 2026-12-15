from __future__ import annotations

import io
import logging
import re
import time
import warnings
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import quote, urljoin

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from bs4 import BeautifulSoup

from src.swing.config import Phase2Config

logger = logging.getLogger(__name__)

DEFAULT_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
}


@dataclass
class DisclosureItem:
    published_at: str
    title: str
    url: str = ""
    source: str = "tdnet"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class NewsItem:
    published_at: str
    title: str
    url: str = ""
    source: str = "google_news"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class CompanyIntelBundle:
    code: str
    name: str
    as_of_date: str
    upcoming_earnings_date: str | None = None
    business_days_to_earnings: int | None = None
    disclosures: list[DisclosureItem] = field(default_factory=list)
    news: list[NewsItem] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "code": self.code,
            "name": self.name,
            "as_of_date": self.as_of_date,
            "upcoming_earnings_date": self.upcoming_earnings_date,
            "business_days_to_earnings": self.business_days_to_earnings,
            "disclosures": [d.to_dict() for d in self.disclosures],
            "news": [n.to_dict() for n in self.news],
            "warnings": list(self.warnings),
        }


def compute_business_day_distance(as_of_date: str | pd.Timestamp, target_date: str | pd.Timestamp) -> int:
    """Return signed weekday distance (target - as_of) in business days."""
    d0 = pd.Timestamp(as_of_date).date()
    d1 = pd.Timestamp(target_date).date()
    return int(np.busday_count(d0, d1))


def fetch_jpx_upcoming_earnings_map(
    jpx_page_url: str,
    cache_path: Path = Path("data/raw/jpx_upcoming_earnings.csv"),
    cache_max_age_hours: float = 12.0,
) -> dict[str, list[str]]:
    """Fetch JPX official upcoming earnings announcement schedule Excel files and
    return `{code: [YYYY-MM-DD, ...]}`. Gracefully returns `{}` on network/format error.
    """
    if cache_path.exists():
        age_h = (time.time() - cache_path.stat().st_mtime) / 3600.0
        if age_h <= cache_max_age_hours:
            try:
                cdf = pd.read_csv(cache_path, dtype=str)
                out: dict[str, list[str]] = {}
                for row in cdf.itertuples(index=False):
                    out.setdefault(str(row.code), []).append(str(row.earnings_date))
                return out
            except Exception:
                pass

    records: list[dict[str, str]] = []
    try:
        resp = requests.get(jpx_page_url, timeout=20, headers=DEFAULT_HEADERS)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        excel_urls: list[str] = []
        for a in soup.find_all("a", href=True):
            href = str(a["href"])
            if href.lower().endswith((".xlsx", ".xls")):
                full = urljoin(jpx_page_url, href)
                if full not in excel_urls:
                    excel_urls.append(full)

        # Download at most 3 recent schedule files
        for url in excel_urls[:3]:
            try:
                r = requests.get(url, timeout=20, headers=DEFAULT_HEADERS)
                r.raise_for_status()
                df = pd.read_excel(io.BytesIO(r.content), header=None)
                # Locate header row containing 'コード' and '発表予定日' or '決算'
                header_idx: int | None = None
                for i in range(min(15, len(df))):
                    row_str = " ".join(str(v) for v in df.iloc[i].tolist())
                    if "コード" in row_str and ("予定日" in row_str or "発表" in row_str):
                        header_idx = i
                        break
                if header_idx is None:
                    continue
                df.columns = [str(v).strip() for v in df.iloc[header_idx].tolist()]
                df = df.iloc[header_idx + 1 :].copy()
                code_col = next((c for c in df.columns if "コード" in c), None)
                date_col = next((c for c in df.columns if "予定日" in c or "発表日" in c), None)
                if not code_col or not date_col:
                    continue
                for _, row in df[[code_col, date_col]].dropna().iterrows():
                    code = re.sub(r"\.0$", "", str(row[code_col]).strip()).upper()
                    if not re.match(r"^[0-9A-Z]{4}$", code):
                        continue
                    dt = pd.to_datetime(row[date_col], errors="coerce")
                    if pd.notna(dt):
                        records.append({"code": code, "earnings_date": dt.strftime("%Y-%m-%d")})
            except Exception as exc:
                logger.debug("Skipping JPX earnings excel %s: %s", url, exc)
    except Exception as exc:
        logger.warning("JPX upcoming earnings schedule fetch skipped: %s", exc)
        return {}

    if records:
        res_df = pd.DataFrame(records).drop_duplicates().sort_values(["code", "earnings_date"])
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        res_df.to_csv(cache_path, index=False)
        out_map: dict[str, list[str]] = {}
        for row in res_df.itertuples(index=False):
            out_map.setdefault(str(row.code), []).append(str(row.earnings_date))
        return out_map
    return {}


def fetch_yfinance_next_earnings_date(code: str) -> str | None:
    """Best-effort check of yfinance Ticker.calendar for upcoming earnings date."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cal = yf.Ticker(f"{code}.T").calendar
        if isinstance(cal, dict):
            ed = cal.get("Earnings Date")
            if isinstance(ed, (list, tuple)) and ed:
                dt = pd.to_datetime(ed[0], errors="coerce")
                if pd.notna(dt):
                    return dt.strftime("%Y-%m-%d")
            elif ed is not None:
                dt = pd.to_datetime(ed, errors="coerce")
                if pd.notna(dt):
                    return dt.strftime("%Y-%m-%d")
    except Exception:
        pass
    return None


def fetch_tdnet_disclosures(
    code: str,
    *,
    api_base: str = "https://webapi.yanoshin.jp/webapi/tdnet/list",
    lookback_days: int = 14,
    max_items: int = 10,
    as_of_date: str | None = None,
) -> tuple[list[DisclosureItem], list[str]]:
    """Fetch recent TDnet timely disclosures for a TSE ticker via Yanoshin TDnet Web API."""
    warnings_list: list[str] = []
    ref_dt = pd.Timestamp(as_of_date) if as_of_date else pd.Timestamp.now()
    cutoff = ref_dt - timedelta(days=lookback_days)

    url = f"{api_base.rstrip('/')}/{code}.json?limit={max(20, max_items * 2)}"
    try:
        resp = requests.get(url, timeout=15, headers=DEFAULT_HEADERS)
        resp.raise_for_status()
        payload = resp.json()
    except Exception as exc:
        warnings_list.append(f"TDnet API fetch failed ({exc})")
        return [], warnings_list

    raw_items = payload.get("items", []) if isinstance(payload, dict) else []
    results: list[DisclosureItem] = []

    for entry in raw_items:
        td = entry.get("Tdnet", entry) if isinstance(entry, dict) else {}
        if not isinstance(td, dict):
            continue
        title = str(td.get("title", "")).strip()
        pub_raw = str(td.get("pubdate", "")).strip()
        doc_url = str(td.get("document_url", "")).strip()
        if not title:
            continue
        pub_dt = pd.to_datetime(pub_raw, errors="coerce")
        if pd.notna(pub_dt):
            if pub_dt.tzinfo is not None:
                pub_dt = pub_dt.tz_localize(None)
            if pub_dt < cutoff:
                continue
            pub_str = pub_dt.strftime("%Y-%m-%d %H:%M")
        else:
            pub_str = pub_raw
        results.append(DisclosureItem(published_at=pub_str, title=title, url=doc_url, source="tdnet"))
        if len(results) >= max_items:
            break

    return results, warnings_list


STATIC_NOISE_PATTERNS: tuple[str, ...] = (
    r"[：:]\s*企業情報",
    r"[：:]\s*株主優待",
    r"[：:]\s*決算情報",
    r"[：:]\s*株価[・･]株式情報",
    r"[：:]\s*株価予想",
    r"[：:]\s*配当",
    r"[：:]\s*掲示板",
    r"[：:]\s*時系列",
    r"[：:]\s*チャート",
    r"[：:]\s*プロフィール",
    r"[：:]\s*信用残",
    r"[：:]\s*業績",
    r"[：:]\s*現物信用売買内訳",
    r"[：:]\s*ニュース\s*[-－]",
    r"今の株価の理由は[？?]",
    r"値動きの背景をAIが解説",
    r"の株価[・･]株式\s*[-－]\s*QUICK",
    r"の株価[・･]株主優待など",
    r"株価動向とリアルタイム相場",
)

PRIORITY_EVENT_PATTERNS: tuple[tuple[int, str], ...] = (
    (100, r"目標株価.{0,18}(引き?下げ|下方|引き?上げ|変更)|レーティング|投資判断|格下げ|格上げ|アナリスト評価"),
    (90, r"大量保有|変更報告書|保有減少|保有増加|保有割合"),
    (80, r"下方修正|上方修正|業績予想|減配|増配|自社株買い|自己株式|公募増資|新株予約権|第三者割当|特別損失|不祥事|行政処分|不正アクセス"),
    (60, r"決算|営業利益|経常利益|最終利益|株式分割|TOB|M&A|提携"),
)


def is_static_noise_news(title: str, source: str = "") -> bool:
    """Return True if a headline represents a static company profile/reference page
    rather than a genuine news event (e.g. Yahoo! Finance static profile/shareholder perks).
    """
    norm = re.sub(r"\s+", " ", title).strip()
    if not norm:
        return True
    for pat in STATIC_NOISE_PATTERNS:
        if re.search(pat, norm, flags=re.IGNORECASE):
            return True
    return False


def _news_priority_score(title: str) -> int:
    """Assign higher priority scores to analyst ratings, target-price revisions,
    large-shareholding reports, and corporate disclosures.
    """
    best = 10
    for weight, pat in PRIORITY_EVENT_PATTERNS:
        if re.search(pat, title, flags=re.IGNORECASE):
            best = max(best, weight)
    return best


def _build_search_aliases(code: str, name: str) -> list[str]:
    """Generate clean search aliases from JPX master names (e.g. full-width -> half-width,
    'リガク・ホールディングス' -> ['リガク・ホールディングス', 'リガクHD', 'リガク'],
    '日東紡績' -> ['日東紡績', '日東紡']).
    """
    import unicodedata

    raw = unicodedata.normalize("NFKC", str(name or "")).strip()
    clean = re.sub(r"[（(].*?[)）]", "", raw).strip()
    clean = re.sub(r"^(株式会社|\(株\))|(株式会社|\(株\))$", "", clean).strip()

    aliases: list[str] = []
    if clean and clean != code:
        aliases.append(clean)

    # Expand common Japanese corporate suffixes used in analyst headlines
    if "ホールディングス" in clean:
        base = re.sub(r"[・･\s]*ホールディングス$", "", clean).strip()
        if base:
            aliases.append(f"{base}HD")
            if len(base) >= 3:
                aliases.append(base)
    elif "グループ" in clean:
        base = re.sub(r"[・･\s]*グループ$", "", clean).strip()
        if len(base) >= 3:
            aliases.append(base)
    else:
        # Common short stem (e.g. 日東紡績 -> 日東紡)
        for suffix in ("紡績", "製作所", "工業", "製薬", "銀行", "証券", "電機", "重工業", "化学"):
            if clean.endswith(suffix) and len(clean) > len(suffix):
                stem = clean[: -len(suffix)]
                if len(stem) >= 2 and suffix == "紡績":
                    aliases.append(f"{stem}紡")
                elif len(stem) >= 3:
                    aliases.append(stem)

    # Deduplicate preserving order
    deduped: list[str] = []
    for a in aliases:
        if a and a not in deduped:
            deduped.append(a)
    return deduped


def _is_relevant_to_company(title: str, code: str, aliases: list[str]) -> bool:
    """Ensure the headline actually refers to the target company rather than an unrelated
    company or coincidental number match (e.g. '3110円' matching ticker '3110').
    """
    import unicodedata

    norm = unicodedata.normalize("NFKC", title).strip()
    norm_lower = norm.lower()
    code_norm = unicodedata.normalize("NFKC", str(code)).strip().upper()

    # Check if any company alias appears in the title
    has_alias = any(a.lower() in norm_lower for a in aliases if len(a) >= 2)

    # Check explicit ticker code mention (not followed by price/quantity units like 円/人/台/%)
    code_match = bool(
        re.search(
            rf"(?<![0-9A-Za-z]){re.escape(code_norm)}(?![0-9A-Za-z]|円|万|億|兆|%|％|人|名|社|台|個|件|日|月|年|時|分)",
            norm.upper(),
        )
    )

    if not has_alias and not code_match:
        return False

    # If the title explicitly cites another 4-char TSE code in brackets (e.g. <7318>, 【7318】)
    # without mentioning our own alias or code, reject it as another company's filing.
    bracket_codes = re.findall(r"[【<＜\(]([0-9]{3}[0-9A-Z])[】>＞\)]", norm.upper())
    if bracket_codes and code_norm not in bracket_codes and not has_alias:
        return False

    return True


def _canonical_title_key(title: str) -> str:
    """Normalize headline text for cross-source deduplication."""
    import unicodedata

    t = unicodedata.normalize("NFKC", title).strip()
    # Strip trailing " - MediaName" suffix commonly appended by Google News RSS
    t = re.sub(r"\s*[-－]\s*[^-－]{2,30}$", "", t)
    t = re.sub(r"[〔\[【\(].*?[〕\]】\)]", "", t)
    t = re.sub(r"[\s　・･、。,.!?！？「」『』\"']+", "", t).lower()
    return t[:45]


def _fetch_single_google_rss(
    query: str,
    *,
    timeout: int = 15,
    max_retries: int = 2,
) -> tuple[list[tuple[str, str, str, str]], str | None]:
    rss_url = f"https://news.google.com/rss/search?q={quote(query)}&hl=ja&gl=JP&ceid=JP:ja"
    last_err: str | None = None
    for attempt in range(max_retries + 1):
        try:
            resp = requests.get(rss_url, timeout=timeout, headers=DEFAULT_HEADERS)
            if resp.status_code == 429:
                last_err = f"HTTP 429 Too Many Requests for query={query[:40]}"
                if attempt < max_retries:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                return [], last_err
            resp.raise_for_status()
            root = ET.fromstring(resp.content)
            rows: list[tuple[str, str, str, str]] = []
            for item in root.findall("./channel/item"):
                title = (item.findtext("title") or "").strip()
                link = (item.findtext("link") or "").strip()
                pub_raw = (item.findtext("pubDate") or "").strip()
                source_el = item.find("source")
                src_name = (
                    source_el.text.strip()
                    if (source_el is not None and source_el.text)
                    else "google_news"
                )
                if title:
                    rows.append((title, link, pub_raw, src_name))
            return rows, None
        except Exception as exc:
            last_err = str(exc)
            if attempt < max_retries:
                time.sleep(1.0 * (attempt + 1))
    return [], last_err


def fetch_google_news_rss(
    code: str,
    name: str,
    *,
    lookback_days: int = 14,
    max_items: int = 8,
    as_of_date: str | None = None,
) -> tuple[list[NewsItem], list[str]]:
    """Fetch recent Japanese stock news headlines via Google News RSS with:
    - Company alias expansion (e.g. full-width -> half-width, ホールディングス -> HD),
    - Two-pass search prioritizing analyst ratings/target-price revisions & large-holder reports,
    - Static profile/reference page filtering (Yahoo! Finance 企業情報/株主優待 etc.),
    - Strict date-window gating (no future leakage relative to `as_of_date`) and deduplication.
    """
    warnings_list: list[str] = []
    ref_dt = pd.Timestamp(as_of_date) if as_of_date else pd.Timestamp.now()
    ref_end = ref_dt.normalize() + timedelta(days=1) - timedelta(seconds=1)
    cutoff = ref_dt.normalize() - timedelta(days=lookback_days)

    aliases = _build_search_aliases(code, name)
    entity_terms = [f'"{a}"' for a in aliases[:3]] + [str(code)]
    entity_expr = "(" + " OR ".join(entity_terms) + ")"
    when_clause = f"when:{max(lookback_days, 7)}d"

    # Pass 1: High-signal analyst ratings, target-price revisions, large-holder filings, earnings
    priority_query = (
        f"{entity_expr} "
        "(目標株価 OR レーティング OR 格下げ OR 格上げ OR アナリスト OR 大量保有 OR 変更報告書 OR 下方修正 OR 増資) "
        f"{when_clause}"
    )
    # Pass 2: General stock news within lookback window
    general_query = f"{entity_expr} 株 {when_clause}"

    raw_rows: list[tuple[str, str, str, str]] = []
    for q_idx, query in enumerate((priority_query, general_query)):
        if q_idx > 0:
            time.sleep(0.6)
        rows, err = _fetch_single_google_rss(query)
        if err:
            warnings_list.append(f"Google News RSS pass{q_idx + 1} warning ({err})")
        raw_rows.extend(rows)

    scored_items: list[tuple[int, float, NewsItem]] = []
    seen_keys: set[str] = set()

    for title, link, pub_raw, src_name in raw_rows:
        if is_static_noise_news(title, src_name):
            continue
        if not _is_relevant_to_company(title, code, aliases):
            continue

        norm_title = re.sub(r"\s+", " ", title).strip()
        canon_key = _canonical_title_key(norm_title)
        if canon_key in seen_keys or norm_title in seen_keys:
            continue

        pub_str = pub_raw
        pub_ts_val = 0.0
        try:
            dt = parsedate_to_datetime(pub_raw)
            if dt.tzinfo is not None:
                dt = dt.replace(tzinfo=None)
            ts = pd.Timestamp(dt)
            if ts < cutoff or (as_of_date is not None and ts > ref_end):
                continue
            pub_str = dt.strftime("%Y-%m-%d %H:%M")
            pub_ts_val = ts.timestamp()
        except Exception:
            pass

        seen_keys.add(canon_key)
        seen_keys.add(norm_title)
        prio = _news_priority_score(norm_title)
        scored_items.append(
            (
                prio,
                pub_ts_val,
                NewsItem(published_at=pub_str, title=norm_title, url=link, source=src_name),
            )
        )

    # Sort by priority (analyst ratings / holder filings first), then most recent timestamp
    scored_items.sort(key=lambda x: (x[0], x[1]), reverse=True)
    items = [item for _, _, item in scored_items[:max_items]]
    return items, warnings_list


def fetch_company_intel(
    code: str,
    name: str,
    as_of_date: str,
    cfg: Phase2Config,
    jpx_earnings_map: dict[str, list[str]] | None = None,
) -> CompanyIntelBundle:
    """Gather TDnet disclosures, Google News headlines, and nearest upcoming earnings date
    for a single Phase 1 top candidate stock.
    """
    bundle = CompanyIntelBundle(code=code, name=name, as_of_date=as_of_date)

    # 1) Nearest earnings date from JPX schedule or yfinance calendar
    candidate_dates: list[str] = []
    if jpx_earnings_map and code in jpx_earnings_map:
        candidate_dates.extend(jpx_earnings_map[code])
    yf_ed = fetch_yfinance_next_earnings_date(code)
    if yf_ed:
        candidate_dates.append(yf_ed)

    if candidate_dates:
        best_dt = min(
            set(candidate_dates),
            key=lambda d: abs(compute_business_day_distance(as_of_date, d)),
        )
        bundle.upcoming_earnings_date = best_dt
        bundle.business_days_to_earnings = compute_business_day_distance(as_of_date, best_dt)

    # 2) TDnet timely disclosures
    disclosures, td_warn = fetch_tdnet_disclosures(
        code,
        api_base=cfg.tdnet_api_base,
        lookback_days=cfg.news_lookback_days,
        max_items=cfg.max_disclosures,
        as_of_date=as_of_date,
    )
    bundle.disclosures = disclosures
    bundle.warnings.extend(td_warn)

    # 3) Google News RSS
    news, news_warn = fetch_google_news_rss(
        code,
        name,
        lookback_days=cfg.news_lookback_days,
        max_items=cfg.max_news_items,
        as_of_date=as_of_date,
    )
    bundle.news = news
    bundle.warnings.extend(news_warn)

    return bundle
