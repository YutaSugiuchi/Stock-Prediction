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


def fetch_google_news_rss(
    code: str,
    name: str,
    *,
    lookback_days: int = 14,
    max_items: int = 8,
    as_of_date: str | None = None,
) -> tuple[list[NewsItem], list[str]]:
    """Fetch recent Japanese stock news headlines via Google News RSS."""
    warnings_list: list[str] = []
    ref_dt = pd.Timestamp(as_of_date) if as_of_date else pd.Timestamp.now()
    cutoff = ref_dt - timedelta(days=lookback_days)

    clean_name = re.sub(r"[（(].*?[)）]", "", name).strip()
    query = f'"{clean_name}" OR {code} 株' if clean_name and clean_name != code else f"{code} 株"
    rss_url = f"https://news.google.com/rss/search?q={quote(query)}&hl=ja&gl=JP&ceid=JP:ja"

    try:
        resp = requests.get(rss_url, timeout=15, headers=DEFAULT_HEADERS)
        resp.raise_for_status()
        root = ET.fromstring(resp.content)
    except Exception as exc:
        warnings_list.append(f"Google News RSS fetch failed ({exc})")
        return [], warnings_list

    items: list[NewsItem] = []
    seen_titles: set[str] = set()
    for item in root.findall("./channel/item"):
        title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        pub_raw = (item.findtext("pubDate") or "").strip()
        source_el = item.find("source")
        src_name = source_el.text.strip() if (source_el is not None and source_el.text) else "google_news"
        if not title:
            continue
        norm_title = re.sub(r"\s+", " ", title)
        if norm_title in seen_titles:
            continue

        pub_str = pub_raw
        try:
            dt = parsedate_to_datetime(pub_raw)
            if dt.tzinfo is not None:
                dt = dt.replace(tzinfo=None)
            if pd.Timestamp(dt) < cutoff:
                continue
            pub_str = dt.strftime("%Y-%m-%d %H:%M")
        except Exception:
            pass

        seen_titles.add(norm_title)
        items.append(NewsItem(published_at=pub_str, title=title, url=link, source=src_name))
        if len(items) >= max_items:
            break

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
