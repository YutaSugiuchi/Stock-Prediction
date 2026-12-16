from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.swing.config import PortfolioConfig


@dataclass
class Position:
    code: str
    signal_date: pd.Timestamp
    entry_date: pd.Timestamp
    signal_score: float
    shares: int
    raw_entry_open: float
    entry_price: float        # Includes adverse buy-side slippage/cost
    stop_price: float         # Hard stop-loss trigger price (may trail upward end-of-day)
    take_profit_price: float | None
    peak_price: float = 0.0
    trailing_active: bool = False
    entry_atr: float | None = None
    holding_days: int = 0
    sector33: str = ""
    pending_exit_reason: str | None = None


@dataclass
class TradeRecord:
    code: str
    signal_date: pd.Timestamp
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    signal_score: float
    shares: int
    entry_price: float
    exit_price: float
    stop_price: float
    take_profit_price: float | None
    gross_entry_value: float
    net_exit_value: float
    pnl_jpy: float
    pnl_pct: float
    holding_days: int
    exit_reason: str


@dataclass
class SimulationResult:
    equity_curve: pd.DataFrame
    trades: pd.DataFrame
    final_equity_jpy: float
    initial_capital_jpy: float


def _compute_stop_and_target(
    entry_price: float,
    atr_14: float | None,
    cfg: PortfolioConfig,
) -> tuple[float, float | None]:
    fixed_stop = entry_price * (1.0 - cfg.stop_loss_pct)
    has_atr = atr_14 is not None and np.isfinite(atr_14) and atr_14 > 0

    if cfg.stop_loss_mode == "fixed_pct" or not has_atr:
        stop_price = fixed_stop
    elif cfg.stop_loss_mode == "atr":
        atr_stop = entry_price - cfg.atr_stop_mult * float(atr_14)
        # Never allow negative or absurdly wide stop beyond 20%
        stop_price = max(entry_price * 0.80, min(entry_price * 0.985, atr_stop))
    elif cfg.stop_loss_mode == "hybrid":
        atr_stop = entry_price - cfg.atr_stop_mult * float(atr_14)
        stop_price = max(fixed_stop, min(entry_price * 0.985, atr_stop))
    elif cfg.stop_loss_mode == "atr_wide":
        # Volatility-adaptive wider stop: clamp(max(stop_loss_pct, ATR% * k), stop_loss_max_pct)
        atr_stop_pct = (cfg.atr_stop_mult * float(atr_14)) / max(entry_price, 1e-9)
        max_cap = max(cfg.stop_loss_pct, min(0.20, float(cfg.stop_loss_max_pct)))
        eff_stop_pct = min(max_cap, max(float(cfg.stop_loss_pct), atr_stop_pct))
        stop_price = entry_price * (1.0 - eff_stop_pct)
    else:
        raise ValueError(f"Unknown stop_loss_mode: {cfg.stop_loss_mode}")

    tp_price: float | None = None
    if cfg.atr_take_profit_mult is not None and has_atr:
        tp_price = entry_price + cfg.atr_take_profit_mult * float(atr_14)
    elif cfg.take_profit_pct is not None and cfg.take_profit_pct > 0:
        tp_price = entry_price * (1.0 + cfg.take_profit_pct)

    return float(stop_price), (float(tp_price) if tp_price is not None else None)


def compute_position_shares(
    *,
    equity_jpy: float,
    cash_jpy: float,
    exec_buy_px: float,
    stop_px: float,
    cfg: PortfolioConfig,
) -> int:
    """Compute S-kabu share count respecting both max_position_pct and optional
    per-trade risk budget (`max_risk_per_trade_pct`, volatility-adjusted sizing).
    """
    if exec_buy_px <= 0 or cash_jpy <= 0 or equity_jpy <= 0:
        return 0

    max_budget = min(float(cash_jpy), float(equity_jpy) * float(cfg.max_position_pct))
    if cfg.max_risk_per_trade_pct is not None and cfg.max_risk_per_trade_pct > 0:
        half_cost = float(cfg.round_trip_cost_pct) / 2.0
        est_stop_exit = float(stop_px) * (1.0 - half_cost)
        risk_per_share = max(float(exec_buy_px) - est_stop_exit, float(exec_buy_px) * 0.01)
        max_risk_jpy = float(equity_jpy) * float(cfg.max_risk_per_trade_pct)
        risk_shares = int(math.floor(max_risk_jpy / risk_per_share))
        max_budget = min(max_budget, risk_shares * float(exec_buy_px))

    shares = int(math.floor(max_budget / float(exec_buy_px)))
    shares = (shares // cfg.lot_size) * cfg.lot_size
    if shares * float(exec_buy_px) > float(cash_jpy) + 1e-9:
        shares = int(math.floor(float(cash_jpy) / float(exec_buy_px)))
        shares = (shares // cfg.lot_size) * cfg.lot_size
    return max(0, shares)


def run_portfolio_simulation(
    market_df: pd.DataFrame,
    signals_df: pd.DataFrame,
    cfg: PortfolioConfig,
    start_date: pd.Timestamp | None = None,
    end_date: pd.Timestamp | None = None,
) -> SimulationResult:
    """Simulate a realistic Japanese S-kabu (1-share) swing trading virtual account.

    Strict constraints enforced:
    - Initial capital configurable (default 500,000 JPY).
    - 1-share purchase unit (SBI S-kabu).
    - Max simultaneous positions <= 3; per-position budget <= max_position_pct (<= 33%).
    - Round-trip transaction cost >= 0.3% (half applied adversely to entry, half to exit).
    - Signal at close of day `t` executes ONLY at `open[t+1]` (never `close[t]`).
    - Point-in-time entry gating: `in_universe == True` and `entry_allowed_by_event == True`
      as of signal day `t`.
    - Intraday stop-loss check using `low` (and gap-down open fill if `open <= stop_price`).
    - Conservative tie-breaker: if stop-loss and take-profit both touch on the same bar,
      stop-loss is filled first.
    - Mandatory time-stop exit at `close` when `holding_days >= max_holding_days`.
    """
    if cfg.max_position_pct > 0.33 + 1e-9:
        raise ValueError("max_position_pct exceeds 33% project constraint")
    if cfg.round_trip_cost_pct < 0.003 - 1e-12:
        raise ValueError("round_trip_cost_pct is below 0.3% project constraint")
    if cfg.max_positions > 3:
        raise ValueError("max_positions exceeds 3 project constraint")

    mdf = market_df.copy()
    mdf["date"] = pd.to_datetime(mdf["date"]).dt.tz_localize(None).dt.normalize()
    sdf = signals_df.copy()
    if not sdf.empty:
        sdf["date"] = pd.to_datetime(sdf["date"]).dt.tz_localize(None).dt.normalize()

    if start_date is None and not sdf.empty:
        start_date = sdf["date"].min()
    if end_date is None:
        end_date = mdf["date"].max()

    all_dates = np.sort(mdf["date"].unique())
    if start_date is not None:
        all_dates = all_dates[all_dates >= pd.Timestamp(start_date)]
    if end_date is not None:
        # Include 1 extra day after last signal date if present so final signal can execute
        # or keep strictly within end_date if caller specified end_date
        all_dates = all_dates[all_dates <= pd.Timestamp(end_date)]

    if len(all_dates) == 0:
        return SimulationResult(
            equity_curve=pd.DataFrame(columns=["date", "cash", "holdings_value", "equity", "n_positions", "drawdown"]),
            trades=pd.DataFrame(),
            final_equity_jpy=cfg.initial_capital_jpy,
            initial_capital_jpy=cfg.initial_capital_jpy,
        )

    # Index market data by date for fast O(1) daily lookups
    mdf_sub = mdf[(mdf["date"] >= all_dates[0]) & (mdf["date"] <= all_dates[-1])]
    daily_market: dict[pd.Timestamp, dict[str, dict]] = {}
    required_cols = ["code", "open", "high", "low", "close"]
    optional_cols = [
        c
        for c in ("atr_14", "in_universe", "entry_allowed_by_event", "avg_turnover_20d", "sector33")
        if c in mdf_sub.columns
    ]
    cols_to_extract = required_cols + optional_cols

    for dt, grp in mdf_sub.groupby("date", sort=True):
        day_dict: dict[str, dict] = {}
        for rec in grp[cols_to_extract].to_dict(orient="records"):
            day_dict[str(rec["code"])] = rec
        daily_market[pd.Timestamp(dt)] = day_dict

    # Index signals by date (deterministic tie-break: score DESC, liquidity DESC if available, code ASC)
    daily_signals: dict[pd.Timestamp, list[dict]] = {}
    if not sdf.empty:
        sdf_sub = sdf[(sdf["date"] >= all_dates[0]) & (sdf["date"] <= all_dates[-1])].copy()
        if "avg_turnover_20d" not in sdf_sub.columns and "avg_turnover_20d" in mdf_sub.columns:
            sdf_sub = sdf_sub.merge(
                mdf_sub[["date", "code", "avg_turnover_20d"]],
                on=["date", "code"],
                how="left",
            )
        for dt, grp in sdf_sub.groupby("date", sort=True):
            if "avg_turnover_20d" in grp.columns:
                ordered = grp.sort_values(
                    ["score", "avg_turnover_20d", "code"],
                    ascending=[False, False, True],
                )
            else:
                ordered = grp.sort_values(["score", "code"], ascending=[False, True])
            daily_signals[pd.Timestamp(dt)] = ordered.to_dict(orient="records")

    half_cost = cfg.round_trip_cost_pct / 2.0
    cash = float(cfg.initial_capital_jpy)
    positions: dict[str, Position] = {}
    last_known_close: dict[str, float] = {}
    pending_orders: list[dict] = []

    trades: list[dict] = []
    equity_rows: list[dict] = []
    peak_equity = cash

    for idx, dt_raw in enumerate(all_dates):
        today = pd.Timestamp(dt_raw)
        today_bars = daily_market.get(today, {})

        # ------------------------------------------------------------------
        # 0) Execute pending next-open sell orders (close_to_next_open / SBI S-kabu mode)
        #    Queued after PREVIOUS trading day's close -> filled at TODAY'S OPEN - half_cost.
        # ------------------------------------------------------------------
        if cfg.exit_execution_mode == "close_to_next_open":
            for code, pos in list(positions.items()):
                if pos.pending_exit_reason is None:
                    continue
                bar = today_bars.get(code)
                if bar is None:
                    continue
                open_px = float(bar["open"])
                if not np.isfinite(open_px) or open_px <= 0:
                    continue
                positions.pop(code)
                exec_sell_px = open_px * (1.0 - half_cost)
                gross_entry = pos.shares * pos.entry_price
                net_exit = pos.shares * exec_sell_px
                pnl_jpy = net_exit - gross_entry
                pnl_pct = (exec_sell_px / pos.entry_price) - 1.0
                cash += net_exit
                trades.append(
                    {
                        "code": pos.code,
                        "signal_date": pos.signal_date,
                        "entry_date": pos.entry_date,
                        "exit_date": today,
                        "signal_score": pos.signal_score,
                        "shares": pos.shares,
                        "raw_entry_open": pos.raw_entry_open,
                        "entry_price": pos.entry_price,
                        "exit_price": exec_sell_px,
                        "stop_price": pos.stop_price,
                        "take_profit_price": pos.take_profit_price,
                        "gross_entry_value": gross_entry,
                        "net_exit_value": net_exit,
                        "pnl_jpy": pnl_jpy,
                        "pnl_pct": pnl_pct,
                        "holding_days": pos.holding_days,
                        "exit_reason": pos.pending_exit_reason,
                    }
                )

        # ------------------------------------------------------------------
        # 1) Execute pending buy orders queued after PREVIOUS trading day's close
        #    Strictly filled at TODAY'S OPEN + adverse half-cost.
        # ------------------------------------------------------------------
        if pending_orders and len(positions) < cfg.max_positions:
            # Estimate total equity at today's open for 30-33% position cap
            est_holdings = 0.0
            for p_code, pos in positions.items():
                bar = today_bars.get(p_code)
                ref_px = float(bar["open"]) if bar is not None else last_known_close.get(p_code, pos.entry_price)
                est_holdings += pos.shares * ref_px
            total_equity_open = cash + est_holdings

            for order in pending_orders:
                if len(positions) >= cfg.max_positions:
                    break
                code = str(order["code"])
                if code in positions:
                    continue
                bar = today_bars.get(code)
                if bar is None:
                    continue
                order_sector = str(order.get("sector33") or bar.get("sector33") or "").strip()
                if (
                    cfg.max_positions_per_sector is not None
                    and cfg.max_positions_per_sector > 0
                    and order_sector
                ):
                    same_sec_cnt = sum(
                        1 for p in positions.values() if p.sector33 and p.sector33 == order_sector
                    )
                    if same_sec_cnt >= int(cfg.max_positions_per_sector):
                        continue
                open_px = float(bar["open"])
                if not np.isfinite(open_px) or open_px <= 0:
                    continue

                exec_buy_px = open_px * (1.0 + half_cost)
                stop_px, tp_px = _compute_stop_and_target(
                    entry_price=exec_buy_px,
                    atr_14=order.get("atr_14"),
                    cfg=cfg,
                )
                shares = compute_position_shares(
                    equity_jpy=total_equity_open,
                    cash_jpy=cash,
                    exec_buy_px=exec_buy_px,
                    stop_px=stop_px,
                    cfg=cfg,
                )
                if shares < cfg.lot_size:
                    continue

                cost_jpy = shares * exec_buy_px
                cash -= cost_jpy
                positions[code] = Position(
                    code=code,
                    signal_date=pd.Timestamp(order["signal_date"]),
                    entry_date=today,
                    signal_score=float(order["score"]),
                    shares=shares,
                    raw_entry_open=open_px,
                    entry_price=exec_buy_px,
                    stop_price=stop_px,
                    take_profit_price=tp_px,
                    peak_price=open_px,
                    trailing_active=False,
                    entry_atr=order.get("atr_14"),
                    holding_days=0,
                    sector33=order_sector,
                )

        # Clear yesterday's order queue (unfilled orders expire)
        pending_orders = []

        # ------------------------------------------------------------------
        # 2) Intraday & Close exit checks for all open positions
        # ------------------------------------------------------------------
        to_close: list[tuple[str, float, str]] = []
        is_last_day = idx == len(all_dates) - 1

        for code, pos in list(positions.items()):
            bar = today_bars.get(code)
            if bar is None:
                # Trading halt / missing bar: increment holding day, carry last close
                pos.holding_days += 1
                continue

            open_px = float(bar["open"])
            high_px = float(bar["high"])
            low_px = float(bar["low"])
            close_px = float(bar["close"])
            last_known_close[code] = close_px

            pos.holding_days += 1
            is_entry_day = pos.entry_date == today

            exit_raw_px: float | None = None
            exit_reason: str | None = None

            stop_tag = "trailing_stop" if pos.trailing_active else "stop_loss"

            if cfg.exit_execution_mode == "close_to_next_open":
                # SBI S-kabu realistic mode: stop/trailing/time-stop checked at CLOSE,
                # then queued for market-on-open execution on the NEXT trading day.
                if is_last_day:
                    exit_raw_px = close_px
                    exit_reason = "end_of_test"
                elif close_px <= pos.stop_price:
                    pos.pending_exit_reason = f"{stop_tag}_next_open"
                elif pos.take_profit_price is not None and close_px >= pos.take_profit_price:
                    pos.pending_exit_reason = "take_profit_next_open"
                elif pos.holding_days >= cfg.max_holding_days:
                    pos.pending_exit_reason = "time_stop_next_open"
            else:
                # Standard intraday stop-loss / trailing-stop check (uses stop_price active BEFORE today's bar)
                if (not is_entry_day) and (open_px <= pos.stop_price):
                    # Gap-down through stop-loss fills at open
                    exit_raw_px = open_px
                    exit_reason = f"{stop_tag}_gap"
                elif low_px <= pos.stop_price:
                    exit_raw_px = pos.stop_price
                    exit_reason = stop_tag

                # (B) Take-profit check (only if stop-loss was not triggered)
                elif pos.take_profit_price is not None:
                    if (not is_entry_day) and (open_px >= pos.take_profit_price):
                        exit_raw_px = open_px
                        exit_reason = "take_profit_gap"
                    elif high_px >= pos.take_profit_price:
                        exit_raw_px = pos.take_profit_price
                        exit_reason = "take_profit"

                # (C) Time-stop exit at market close
                if exit_raw_px is None and pos.holding_days >= cfg.max_holding_days:
                    exit_raw_px = close_px
                    exit_reason = "time_stop"

                # (D) End of simulation force close for clean accounting
                if exit_raw_px is None and is_last_day:
                    exit_raw_px = close_px
                    exit_reason = "end_of_test"

            if exit_raw_px is not None and exit_reason is not None:
                to_close.append((code, exit_raw_px, exit_reason))
            elif pos.pending_exit_reason is None and cfg.enable_trailing_stop:
                # Strictly causal end-of-day trailing stop update for NEXT trading day
                pos.peak_price = max(pos.peak_price, high_px)
                gain_from_entry = (pos.peak_price / pos.entry_price) - 1.0
                if gain_from_entry >= cfg.trailing_activation_pct:
                    pos.trailing_active = True
                    breakeven_floor = pos.entry_price * (1.0 + half_cost)
                    cur_atr = bar.get("atr_14")
                    if (
                        cfg.trailing_atr_mult is not None
                        and cur_atr is not None
                        and np.isfinite(cur_atr)
                        and cur_atr > 0
                    ):
                        trail_candidate = pos.peak_price - cfg.trailing_atr_mult * float(cur_atr)
                    else:
                        trail_candidate = pos.peak_price * (1.0 - cfg.trailing_stop_pct)
                    pos.stop_price = max(pos.stop_price, breakeven_floor, trail_candidate)

        for code, raw_exit_px, reason in to_close:
            pos = positions.pop(code)
            exec_sell_px = raw_exit_px * (1.0 - half_cost)
            gross_entry = pos.shares * pos.entry_price
            net_exit = pos.shares * exec_sell_px
            pnl_jpy = net_exit - gross_entry
            pnl_pct = (exec_sell_px / pos.entry_price) - 1.0
            cash += net_exit

            trades.append(
                {
                    "code": pos.code,
                    "signal_date": pos.signal_date,
                    "entry_date": pos.entry_date,
                    "exit_date": today,
                    "signal_score": pos.signal_score,
                    "shares": pos.shares,
                    "raw_entry_open": pos.raw_entry_open,
                    "entry_price": pos.entry_price,
                    "exit_price": exec_sell_px,
                    "stop_price": pos.stop_price,
                    "take_profit_price": pos.take_profit_price,
                    "gross_entry_value": gross_entry,
                    "net_exit_value": net_exit,
                    "pnl_jpy": pnl_jpy,
                    "pnl_pct": pnl_pct,
                    "holding_days": pos.holding_days,
                    "exit_reason": reason,
                }
            )

        # ------------------------------------------------------------------
        # 3) Mark-to-market at today's close
        # ------------------------------------------------------------------
        holdings_value = 0.0
        for code, pos in positions.items():
            bar = today_bars.get(code)
            px = float(bar["close"]) if bar is not None else last_known_close.get(code, pos.entry_price)
            if bar is not None:
                last_known_close[code] = px
            holdings_value += pos.shares * px

        equity = cash + holdings_value
        peak_equity = max(peak_equity, equity)
        drawdown = (equity / peak_equity) - 1.0 if peak_equity > 0 else 0.0

        equity_rows.append(
            {
                "date": today,
                "cash": cash,
                "holdings_value": holdings_value,
                "equity": equity,
                "n_positions": len(positions),
                "drawdown": drawdown,
            }
        )

        # ------------------------------------------------------------------
        # 4) After today's close: select top-K buy candidates for NEXT open
        #    Strictly respecting PIT universe & earnings/volatility blackout.
        # ------------------------------------------------------------------
        if not is_last_day:
            day_sigs = daily_signals.get(today, [])
            selected: list[dict] = []
            for sig in day_sigs:
                code = str(sig["code"])
                score = float(sig["score"])
                if not np.isfinite(score) or score < cfg.min_score_threshold:
                    continue
                bar = today_bars.get(code)
                if bar is None:
                    continue
                if "in_universe" in bar and not bool(bar["in_universe"]):
                    continue
                if "entry_allowed_by_event" in bar and not bool(bar["entry_allowed_by_event"]):
                    continue
                selected.append(
                    {
                        "code": code,
                        "signal_date": today,
                        "score": score,
                        "atr_14": bar.get("atr_14"),
                        "sector33": bar.get("sector33", ""),
                    }
                )
                if len(selected) >= cfg.top_k_candidates_per_day:
                    break
            pending_orders = selected

    equity_df = pd.DataFrame(equity_rows)
    trades_df = pd.DataFrame(trades)
    final_equity = float(equity_df["equity"].iloc[-1]) if not equity_df.empty else float(cfg.initial_capital_jpy)

    return SimulationResult(
        equity_curve=equity_df,
        trades=trades_df,
        final_equity_jpy=final_equity,
        initial_capital_jpy=float(cfg.initial_capital_jpy),
    )
