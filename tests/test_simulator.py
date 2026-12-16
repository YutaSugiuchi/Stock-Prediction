from __future__ import annotations

import math

import pandas as pd
import pytest

from src.swing.backtest.metrics import compute_backtest_metrics, evaluate_acceptance
from src.swing.backtest.simulator import run_portfolio_simulation
from src.swing.config import AcceptanceCriteriaConfig, PortfolioConfig
from src.swing.data.sanitizer import sanitize_ohlcv


def test_next_day_open_execution_and_round_trip_cost() -> None:
    """Signal at close of day 0 MUST execute at day 1's OPEN (not day 0's close)
    with >= 0.3% round-trip slippage/cost applied adversely.
    """
    dates = pd.bdate_range("2025-01-06", periods=5)
    market = pd.DataFrame(
        [
            {"date": dates[0], "code": "7203", "open": 1000, "high": 1010, "low": 990, "close": 1000, "in_universe": True, "entry_allowed_by_event": True},
            {"date": dates[1], "code": "7203", "open": 1050, "high": 1060, "low": 1040, "close": 1055, "in_universe": True, "entry_allowed_by_event": True},
            {"date": dates[2], "code": "7203", "open": 1055, "high": 1070, "low": 1045, "close": 1060, "in_universe": True, "entry_allowed_by_event": True},
            {"date": dates[3], "code": "7203", "open": 1060, "high": 1070, "low": 1050, "close": 1065, "in_universe": True, "entry_allowed_by_event": True},
            {"date": dates[4], "code": "7203", "open": 1065, "high": 1075, "low": 1055, "close": 1070, "in_universe": True, "entry_allowed_by_event": True},
        ]
    )
    signals = pd.DataFrame([{"date": dates[0], "code": "7203", "score": 0.90}])

    cfg = PortfolioConfig(
        initial_capital_jpy=500_000.0,
        max_positions=3,
        max_position_pct=0.32,
        lot_size=1,
        round_trip_cost_pct=0.004,  # 0.2% each way
        stop_loss_mode="fixed_pct",
        stop_loss_pct=0.08,
        take_profit_pct=0.20,
        max_holding_days=3,
        min_score_threshold=0.50,
    )
    sim = run_portfolio_simulation(market, signals, cfg)
    assert len(sim.trades) == 1
    tr = sim.trades.iloc[0]

    # Executed at day 1 open (1050), NOT day 0 close (1000)
    assert tr["signal_date"] == dates[0]
    assert tr["entry_date"] == dates[1]
    assert tr["entry_price"] == pytest.approx(1050.0 * 1.002)

    # S-kabu 1-share unit, capped at 32% of 500,000 = 160,000 JPY
    expected_shares = math.floor(160_000.0 / (1050.0 * 1.002))
    assert tr["shares"] == expected_shares
    assert tr["gross_entry_value"] <= 500_000.0 * 0.32 + 1e-6

    # Time-stop on 3rd holding day (dates[3], close=1065) with adverse 0.2% exit cost
    assert tr["exit_date"] == dates[3]
    assert tr["exit_reason"] == "time_stop"
    assert tr["exit_price"] == pytest.approx(1065.0 * 0.998)


def test_intraday_low_stop_loss_and_conservative_same_bar_tiebreak() -> None:
    """Stop loss triggers on intraday low even if close recovers; if both stop and
    take-profit are touched in the same bar, stop-loss wins conservatively.
    """
    dates = pd.bdate_range("2025-02-03", periods=4)
    market = pd.DataFrame(
        [
            {"date": dates[0], "code": "6758", "open": 2000, "high": 2010, "low": 1990, "close": 2000, "in_universe": True, "entry_allowed_by_event": True},
            # Entry at open=2000 -> exec_entry = 2000 * 1.0015 = 2003 -> stop = 2003 * 0.92 = 1842.76
            {"date": dates[1], "code": "6758", "open": 2000, "high": 2020, "low": 1980, "close": 2010, "in_universe": True, "entry_allowed_by_event": True},
            # Day 2: intraday low hits 1800 (< 1842.76) AND high hits 2300 (> TP 2243.36) AND close recovers to 2100
            {"date": dates[2], "code": "6758", "open": 1950, "high": 2300, "low": 1800, "close": 2100, "in_universe": True, "entry_allowed_by_event": True},
            {"date": dates[3], "code": "6758", "open": 2100, "high": 2150, "low": 2090, "close": 2120, "in_universe": True, "entry_allowed_by_event": True},
        ]
    )
    signals = pd.DataFrame([{"date": dates[0], "code": "6758", "score": 0.85}])
    cfg = PortfolioConfig(
        initial_capital_jpy=300_000.0,  # Verify configurable capital (300k JPY)
        max_positions=3,
        max_position_pct=0.33,
        round_trip_cost_pct=0.003,
        stop_loss_mode="fixed_pct",
        stop_loss_pct=0.08,
        take_profit_pct=0.12,
        max_holding_days=10,
        min_score_threshold=0.50,
    )
    sim = run_portfolio_simulation(market, signals, cfg)
    assert len(sim.trades) == 1
    tr = sim.trades.iloc[0]
    assert tr["exit_date"] == dates[2]
    assert tr["exit_reason"] == "stop_loss"
    expected_stop = 2000.0 * 1.0015 * 0.92
    assert tr["exit_price"] == pytest.approx(expected_stop * (1.0 - 0.0015))


def test_gap_down_through_stop_fills_at_open() -> None:
    """If the next morning opens BELOW stop-loss, fill must be at the worse open price."""
    dates = pd.bdate_range("2025-03-03", periods=3)
    market = pd.DataFrame(
        [
            {"date": dates[0], "code": "9984", "open": 5000, "high": 5050, "low": 4950, "close": 5000, "in_universe": True, "entry_allowed_by_event": True},
            {"date": dates[1], "code": "9984", "open": 5000, "high": 5050, "low": 4950, "close": 5010, "in_universe": True, "entry_allowed_by_event": True},
            # Gap down to 4000 (far below -8% stop ~4607)
            {"date": dates[2], "code": "9984", "open": 4000, "high": 4100, "low": 3950, "close": 4050, "in_universe": True, "entry_allowed_by_event": True},
        ]
    )
    signals = pd.DataFrame([{"date": dates[0], "code": "9984", "score": 0.95}])
    cfg = PortfolioConfig(initial_capital_jpy=500_000.0, stop_loss_pct=0.08, round_trip_cost_pct=0.003)
    sim = run_portfolio_simulation(market, signals, cfg)
    tr = sim.trades.iloc[0]
    assert tr["exit_reason"] == "stop_loss_gap"
    assert tr["exit_price"] == pytest.approx(4000.0 * (1.0 - 0.0015))


def test_max_3_positions_and_pit_gating() -> None:
    """Simultaneous holdings never exceed 3 and non-universe / event-blocked stocks are skipped."""
    dates = pd.bdate_range("2025-04-01", periods=4)
    rows = []
    for code_i in range(5):
        code = f"{2000 + code_i}"
        for dt in dates:
            rows.append(
                {
                    "date": dt,
                    "code": code,
                    "open": 1000.0,
                    "high": 1020.0,
                    "low": 990.0,
                    "close": 1010.0,
                    # Code 2000 is blocked by earnings/vol filter; code 2001 is out of universe
                    "in_universe": code != "2001",
                    "entry_allowed_by_event": code != "2000",
                }
            )
    market = pd.DataFrame(rows)
    signals = pd.DataFrame(
        [
            {"date": dates[0], "code": "2000", "score": 0.99},  # event-blocked -> skip
            {"date": dates[0], "code": "2001", "score": 0.98},  # out-of-universe -> skip
            {"date": dates[0], "code": "2002", "score": 0.95},
            {"date": dates[0], "code": "2003", "score": 0.94},
            {"date": dates[0], "code": "2004", "score": 0.93},
        ]
    )
    cfg = PortfolioConfig(max_positions=3, max_position_pct=0.32, min_score_threshold=0.50)
    sim = run_portfolio_simulation(market, signals, cfg)
    traded_codes = set(sim.trades["code"].unique())
    assert "2000" not in traded_codes
    assert "2001" not in traded_codes
    assert traded_codes == {"2002", "2003", "2004"}
    assert sim.equity_curve["n_positions"].max() <= 3


def test_sanitizer_drops_corrupt_splits_and_bad_ticks() -> None:
    dates = pd.bdate_range("2024-01-04", periods=70)
    rows = [
        {"date": d, "code": "8306", "open": 1000.0, "high": 1010.0, "low": 990.0, "close": 1000.0, "volume": 100_000}
        for d in dates
    ]
    df = pd.DataFrame(rows)
    # Inject bad tick: unadjusted 1-to-2 split drop (-50% in one day) and negative price
    df.loc[20, ["open", "high", "low", "close"]] = [500.0, 510.0, 490.0, 500.0]
    df.loc[30, "close"] = -10.0
    clean = sanitize_ohlcv(df, max_abs_daily_return=0.35, min_valid_history_days=60)
    assert dates[20] not in set(clean["date"])
    assert dates[30] not in set(clean["date"])
    assert (clean["close"] > 0).all()


def test_acceptance_criteria_enforces_all_four_rules() -> None:
    dates = pd.bdate_range("2025-01-06", periods=5)
    market = pd.DataFrame(
        [
            {"date": d, "code": "7203", "open": 1000, "high": 1050, "low": 990, "close": 1040, "in_universe": True, "entry_allowed_by_event": True}
            for d in dates
        ]
    )
    signals = pd.DataFrame([{"date": dates[0], "code": "7203", "score": 0.9}])
    sim = run_portfolio_simulation(market, signals, PortfolioConfig(max_holding_days=2))
    metrics = compute_backtest_metrics(sim)
    decision = evaluate_acceptance(metrics, AcceptanceCriteriaConfig(min_trades=30))
    # Only 1 trade -> must be rejected even if profitable
    assert not decision.accepted
    assert any("Total trades" in r for r in decision.reasons)


def test_trailing_stop_activates_causally_next_day_and_locks_profit() -> None:
    """Trailing stop MUST only update end-of-day for the NEXT bar (no same-bar
    high->low order leakage), lock at least breakeven, and let winners run past +15%.
    """
    dates = pd.bdate_range("2025-07-01", periods=6)
    market = pd.DataFrame(
        [
            {"date": dates[0], "code": "5803", "open": 1000, "high": 1010, "low": 990, "close": 1000, "in_universe": True, "entry_allowed_by_event": True},
            # Day 1 entry at open=1000 (exec ~1001.5); surges to high=1200 (+20%) and low=1020 on same bar.
            # Same-bar low (1020) must NOT be stopped by a trailing stop raised from Day 1's own high (1200*0.94=1128)!
            {"date": dates[1], "code": "5803", "open": 1000, "high": 1200, "low": 1020, "close": 1180, "in_universe": True, "entry_allowed_by_event": True},
            # Day 2: trailing stop is now active at 1200 * 0.94 = 1128. Price climbs further to 1300!
            {"date": dates[2], "code": "5803", "open": 1180, "high": 1300, "low": 1150, "close": 1280, "in_universe": True, "entry_allowed_by_event": True},
            # Day 3: trailing stop raised to 1300 * 0.94 = 1222. Intraday low dips to 1200 -> fills at 1222!
            {"date": dates[3], "code": "5803", "open": 1270, "high": 1280, "low": 1200, "close": 1210, "in_universe": True, "entry_allowed_by_event": True},
            {"date": dates[4], "code": "5803", "open": 1210, "high": 1220, "low": 1190, "close": 1200, "in_universe": True, "entry_allowed_by_event": True},
            {"date": dates[5], "code": "5803", "open": 1200, "high": 1210, "low": 1180, "close": 1190, "in_universe": True, "entry_allowed_by_event": True},
        ]
    )
    signals = pd.DataFrame([{"date": dates[0], "code": "5803", "score": 0.90}])
    cfg = PortfolioConfig(
        initial_capital_jpy=500_000.0,
        round_trip_cost_pct=0.003,
        stop_loss_mode="fixed_pct",
        stop_loss_pct=0.08,
        take_profit_pct=None,  # Uncapped winner with trailing stop
        enable_trailing_stop=True,
        trailing_activation_pct=0.08,
        trailing_stop_pct=0.06,
        max_holding_days=15,
        min_score_threshold=0.50,
    )
    sim = run_portfolio_simulation(market, signals, cfg)
    assert len(sim.trades) == 1
    tr = sim.trades.iloc[0]
    assert tr["entry_date"] == dates[1]
    assert tr["exit_date"] == dates[3]
    assert tr["exit_reason"] == "trailing_stop"
    assert tr["exit_price"] == pytest.approx(1300.0 * 0.94 * (1.0 - 0.0015))
    assert tr["pnl_pct"] > 0.20  # Captured > +20% runner beyond old +15% cap


def test_atr_wide_stop_and_volatility_adjusted_position_sizing() -> None:
    """atr_wide mode uses clamp(max(stop_loss_pct, ATR%*k), stop_loss_max_pct), and
    max_risk_per_trade_pct scales shares down on wider stops so 1-trade max loss <= budget.
    """
    from src.swing.backtest.simulator import _compute_stop_and_target, compute_position_shares

    cfg = PortfolioConfig(
        initial_capital_jpy=500_000.0,
        max_positions=3,
        max_position_pct=0.30,
        lot_size=1,
        round_trip_cost_pct=0.003,
        stop_loss_mode="atr_wide",
        stop_loss_pct=0.08,
        stop_loss_max_pct=0.14,
        atr_stop_mult=1.8,
        max_risk_per_trade_pct=0.025,  # max 12,500 JPY loss per trade
    )
    entry = 1000.0
    # Low ATR% (2.0% -> 1.8*2%=3.6% < 8% floor) => stop at -8% (920)
    stop_low, _ = _compute_stop_and_target(entry, atr_14=20.0, cfg=cfg)
    assert stop_low == pytest.approx(920.0)

    # Medium-high ATR% (6.0% -> 1.8*6%=10.8% between 8% and 14%) => stop at -10.8% (892)
    stop_mid, _ = _compute_stop_and_target(entry, atr_14=60.0, cfg=cfg)
    assert stop_mid == pytest.approx(892.0)

    # Extreme ATR% (9.0% -> 1.8*9%=16.2% > 14% cap) => capped at -14% (860)
    stop_high, _ = _compute_stop_and_target(entry, atr_14=90.0, cfg=cfg)
    assert stop_high == pytest.approx(860.0)

    # Volatility-adjusted position sizing: wider stop -> fewer shares; max loss <= 2.5% of equity
    sh_low = compute_position_shares(equity_jpy=500_000.0, cash_jpy=500_000.0, exec_buy_px=entry, stop_px=stop_low, cfg=cfg)
    sh_mid = compute_position_shares(equity_jpy=500_000.0, cash_jpy=500_000.0, exec_buy_px=entry, stop_px=stop_mid, cfg=cfg)
    sh_high = compute_position_shares(equity_jpy=500_000.0, cash_jpy=500_000.0, exec_buy_px=entry, stop_px=stop_high, cfg=cfg)
    assert sh_low >= sh_mid > sh_high > 0
    for sh, st in ((sh_low, stop_low), (sh_mid, stop_mid), (sh_high, stop_high)):
        est_loss = sh * (entry - st * (1.0 - 0.0015))
        assert est_loss <= 500_000.0 * 0.025 + 1e-6
        assert sh * entry <= 500_000.0 * 0.30 + 1e-6


def test_max_positions_per_sector_prevents_sector_concentration() -> None:
    """max_positions_per_sector=1 allows only 1 stock per JPX 33-sector concurrently
    and fills the next highest-scoring stock from a different sector instead.
    """
    dates = pd.bdate_range("2025-01-06", periods=5)
    rows = []
    sectors = {"6526": "電気機器", "6920": "電気機器", "7203": "輸送用機器"}
    for dt in dates:
        for code, sec in sectors.items():
            rows.append(
                {
                    "date": dt,
                    "code": code,
                    "open": 1000.0,
                    "high": 1020.0,
                    "low": 990.0,
                    "close": 1010.0,
                    "atr_14": 25.0,
                    "in_universe": True,
                    "entry_allowed_by_event": True,
                    "sector33": sec,
                }
            )
    market = pd.DataFrame(rows)
    signals = pd.DataFrame(
        [
            {"date": dates[0], "code": "6526", "score": 0.90},
            {"date": dates[0], "code": "6920", "score": 0.85},
            {"date": dates[0], "code": "7203", "score": 0.80},
        ]
    )
    cfg = PortfolioConfig(
        initial_capital_jpy=500_000.0,
        max_positions=3,
        max_position_pct=0.30,
        max_positions_per_sector=1,
        lot_size=1,
        round_trip_cost_pct=0.003,
        stop_loss_mode="fixed_pct",
        stop_loss_pct=0.08,
        take_profit_pct=0.20,
        max_holding_days=3,
        min_score_threshold=0.50,
    )
    sim = run_portfolio_simulation(market, signals, cfg)
    filled_codes = set(sim.trades["code"].astype(str).tolist())
    assert filled_codes == {"6526", "7203"}


def test_benchmark_sanitizer_drops_1306_split_glitch_causally() -> None:
    """Temporary 10:1 ETF split glitches (like 1306.T on 2026-03-30/31) are removed causally
    and forward-filled from the last clean close, while legitimate VIX crisis spikes are preserved.
    """
    from src.swing.data.sanitizer import sanitize_benchmark_series
    from src.swing.data.yfinance_provider import align_benchmarks_to_jp_calendar

    dates = pd.DatetimeIndex(["2026-03-26", "2026-03-27", "2026-03-30", "2026-03-31", "2026-04-01"])
    topix_dirty = pd.Series([382.6, 382.7, 37.64, 37.14, 389.2], index=dates)
    vix_crisis = pd.Series([20.0, 22.0, 45.0, 42.0, 35.0], index=pd.DatetimeIndex(["2026-03-25", "2026-03-26", "2026-03-27", "2026-03-30", "2026-03-31"]))

    cleaned = sanitize_benchmark_series(topix_dirty, max_abs_daily_return=0.35)
    assert list(cleaned.index) == [pd.Timestamp("2026-03-26"), pd.Timestamp("2026-03-27"), pd.Timestamp("2026-04-01")]

    aligned = align_benchmarks_to_jp_calendar(
        raw_series={"topix_etf": topix_dirty, "vix": vix_crisis},
        jp_trading_dates=dates,
        us_shifted_keys=["vix"],
    )
    # 03-30 and 03-31 carry forward 382.7 (zero look-ahead) instead of 37.64/37.14
    assert aligned.loc[pd.Timestamp("2026-03-30"), "topix_etf_close"] == pytest.approx(382.7)
    assert aligned.loc[pd.Timestamp("2026-03-31"), "topix_etf_close"] == pytest.approx(382.7)
    assert aligned.loc[pd.Timestamp("2026-04-01"), "topix_etf_close"] == pytest.approx(389.2)
    # VIX +104% crisis spike (22 -> 45) is NOT dropped
    assert aligned.loc[pd.Timestamp("2026-03-30"), "vix_close"] == pytest.approx(45.0)


def test_close_to_next_open_skabu_exit_mode() -> None:
    """In close_to_next_open (SBI S-kabu) mode:
    - An intraday low dip below stop_price that recovers above stop_price at close does NOT exit.
    - When close_px <= stop_price on day T, the exit executes at day T+1's OPEN - half_cost.
    """
    dates = pd.bdate_range("2025-02-03", periods=5)
    market = pd.DataFrame(
        [
            {"date": dates[0], "code": "7203", "open": 1000, "high": 1010, "low": 990, "close": 1000, "in_universe": True, "entry_allowed_by_event": True},
            # Day 1: entry at open=1000 -> stop ~921.38. Low dips to 900 intraday, but close recovers to 960 -> HOLD
            {"date": dates[1], "code": "7203", "open": 1000, "high": 1005, "low": 900, "close": 960, "in_universe": True, "entry_allowed_by_event": True},
            # Day 2: close drops to 910 <= stop -> queued for Day 3 open
            {"date": dates[2], "code": "7203", "open": 950, "high": 955, "low": 905, "close": 910, "in_universe": True, "entry_allowed_by_event": True},
            # Day 3: opens lower at 880 (overnight gap!) -> must fill at 880 * (1 - 0.0015)
            {"date": dates[3], "code": "7203", "open": 880, "high": 920, "low": 875, "close": 915, "in_universe": True, "entry_allowed_by_event": True},
            {"date": dates[4], "code": "7203", "open": 920, "high": 930, "low": 910, "close": 925, "in_universe": True, "entry_allowed_by_event": True},
        ]
    )
    signals = pd.DataFrame([{"date": dates[0], "code": "7203", "score": 0.90}])
    cfg = PortfolioConfig(
        initial_capital_jpy=500_000.0,
        max_positions=3,
        max_position_pct=0.25,
        lot_size=1,
        round_trip_cost_pct=0.003,
        stop_loss_mode="fixed_pct",
        stop_loss_pct=0.08,
        take_profit_pct=None,
        enable_trailing_stop=False,
        max_holding_days=10,
        min_score_threshold=0.50,
        exit_execution_mode="close_to_next_open",
    )
    sim = run_portfolio_simulation(market, signals, cfg)
    assert len(sim.trades) == 1
    tr = sim.trades.iloc[0]
    assert tr["entry_date"] == dates[1]
    assert tr["exit_date"] == dates[3]
    assert tr["exit_reason"] == "stop_loss_next_open"
    assert tr["exit_price"] == pytest.approx(880.0 * (1.0 - 0.0015))


