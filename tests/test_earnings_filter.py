from __future__ import annotations

import pandas as pd

from src.swing.config import EarningsFilterConfig
from src.swing.data.earnings import apply_earnings_and_volatility_filter


def test_earnings_blackout_excludes_plus_minus_two_business_days() -> None:
    dates = pd.bdate_range("2025-05-01", periods=15)
    df = pd.DataFrame(
        [
            {"date": d, "code": "7203", "open": 2500.0, "high": 2520.0, "low": 2480.0, "close": 2500.0, "volume": 1_000_000.0}
            for d in dates
        ]
    )
    # Earnings on dates[7] (a trading day)
    earnings = pd.DataFrame([{"code": "7203", "earnings_date": dates[7], "source": "test"}])
    cfg = EarningsFilterConfig(
        exclude_days_before=2,
        exclude_days_after=2,
        enable_volatility_fallback=False,
    )
    out = apply_earnings_and_volatility_filter(df, earnings, cfg)
    blocked = set(out.loc[out["is_earnings_blackout"], "date"])
    expected_blocked = {dates[5], dates[6], dates[7], dates[8], dates[9]}
    assert blocked == expected_blocked
    assert out.loc[out["date"] == dates[4], "entry_allowed_by_event"].iloc[0]
    assert out.loc[out["date"] == dates[10], "entry_allowed_by_event"].iloc[0]


def test_volatility_fallback_blocks_abnormal_gap_when_earnings_missing() -> None:
    dates = pd.bdate_range("2025-06-02", periods=30)
    rows = []
    for i, d in enumerate(dates):
        if i == 25:
            # Simulate an unannounced/missing earnings +12% overnight gap shock
            rows.append(
                {"date": d, "code": "8035", "open": 1120.0, "high": 1140.0, "low": 1100.0, "close": 1130.0, "volume": 2_000_000.0}
            )
        elif i > 25:
            rows.append(
                {"date": d, "code": "8035", "open": 1130.0, "high": 1140.0, "low": 1120.0, "close": 1130.0, "volume": 1_000_000.0}
            )
        else:
            rows.append(
                {"date": d, "code": "8035", "open": 1000.0, "high": 1010.0, "low": 990.0, "close": 1000.0, "volume": 1_000_000.0}
            )
    df = pd.DataFrame(rows)
    cfg = EarningsFilterConfig(
        enable_volatility_fallback=True,
        fallback_max_abs_gap_pct=0.08,
    )
    out = apply_earnings_and_volatility_filter(df, earnings_df=None, cfg=cfg)
    # Day 25 (shock day) and Day 26 (day after shock) must be blocked by fallback
    assert not out.loc[out["date"] == dates[25], "entry_allowed_by_event"].iloc[0]
    assert not out.loc[out["date"] == dates[26], "entry_allowed_by_event"].iloc[0]
    # Normal pre-shock day 20 must remain allowed
    assert out.loc[out["date"] == dates[20], "entry_allowed_by_event"].iloc[0]
